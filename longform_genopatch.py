"""Long-form, five-layer Genopatch mode (up to 60 seconds).

The 240-gene genome is five independently controlled 48-gene synth voices.
Long references are summarized over short windows. Optional supervised examples
can be placed in training_audio/ with matching 240-gene JSON sidecars.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import advanced_genopatch  # installs the ensemble optimizer
import genopatch as engine

MAX_AUDIO_SECONDS = 60.0
VOICE_COUNT = 5
VOICE_GENES = 48
TRAINING_DIR = Path(__file__).resolve().parent / "training_audio"


def _safe_adsr(n: int, sr: int, attack: float, decay: float, sustain: float, release: float) -> np.ndarray:
    """Build an ADSR whose stages always fit the requested render length."""
    n = max(int(n), 0)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    raw = np.maximum(np.asarray([attack, decay, release], dtype=np.float64) * sr, 1.0)
    if raw.sum() > n:
        exact = raw * (n / raw.sum())
        lengths = np.floor(exact).astype(int)
        remainder = n - int(lengths.sum())
        if remainder:
            order = np.argsort(-(exact - lengths))
            lengths[order[:remainder]] += 1
    else:
        lengths = np.maximum(raw.astype(int), 1)
    a = min(int(lengths[0]), n)
    d = min(int(lengths[1]), n - a)
    r = min(int(lengths[2]), n - a - d)
    hold = max(n - a - d - r, 0)
    env = np.empty(n, dtype=np.float64)
    idx = 0
    if a:
        env[idx:idx + a] = np.linspace(0.0, 1.0, a, endpoint=False)
        idx += a
    if d:
        env[idx:idx + d] = np.linspace(1.0, sustain, d, endpoint=False)
        idx += d
    if hold:
        env[idx:idx + hold] = sustain
        idx += hold
    if r:
        env[idx:idx + r] = np.linspace(sustain, 0.0, r, endpoint=True)
    return env


# The original render method resolves this helper from genopatch's globals.
engine._adsr = _safe_adsr

_base_render = engine.SynthEngine.render
_base_extract = engine.FeatureExtractor.extract
_base_make_training_set = engine.make_training_set
_base_run_pipeline = engine.run_pipeline
_original_layout = list(engine.GENE_LAYOUT)


def _expanded_layout():
    return [
        {
            **gene,
            "name": f"layer{layer + 1}_{gene['name']}",
            "group": f"layer{layer + 1}_{gene['group']}",
        }
        for layer in range(VOICE_COUNT)
        for gene in _original_layout
    ]


engine.N_GENES = VOICE_COUNT * VOICE_GENES
engine.GENE_LAYOUT = _expanded_layout()
# New filename ensures no old 144-output model is confused with the 240-output net.
engine.NET_CACHE = Path(__file__).resolve().parent / "out" / "patchnet_240.npz"


def _layered_render(self, genes, sr=engine.SR_RENDER, duration=engine.DURATION_S, stereo=False, quality="full"):
    genome = np.asarray(genes, dtype=np.float64).reshape(engine.N_GENES)
    layers = []
    for layer in range(VOICE_COUNT):
        # IMPORTANT: the original decoder reshapes using engine.N_GENES (240).
        # Pass a full-size genome with this voice in its first 48 slots; passing
        # only 48 values causes the reshape error that made Evolve fail.
        voice_genes = np.zeros(engine.N_GENES, dtype=np.float64)
        start = layer * VOICE_GENES
        voice_genes[:VOICE_GENES] = genome[start:start + VOICE_GENES]
        layers.append(
            _base_render(self, voice_genes, sr=sr, duration=duration, stereo=stereo, quality=quality)
        )
    return (np.sum(layers, axis=0) / np.sqrt(VOICE_COUNT)).astype(np.float64)


engine.SynthEngine.render = _layered_render


def _long_extract(self, audio, sr=None):
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    source_sr = int(sr or self.sr)
    seconds = x.size / max(source_sr, 1)
    if seconds > MAX_AUDIO_SECONDS + 1e-6:
        raise ValueError(f"Audio is {seconds:.1f}s; maximum supported length is {MAX_AUDIO_SECONDS:.0f}s.")
    window = max(int(engine.FIT_DURATION_S * source_sr), 1)
    if x.size <= window:
        return _base_extract(self, x, sr=source_sr)
    count = min(24, max(2, int(np.ceil(x.size / window))))
    starts = np.linspace(0, max(0, x.size - window), count, dtype=int)
    vectors = [_base_extract(self, x[start:start + window], sr=source_sr) for start in starts]
    return np.mean(vectors, axis=0)


engine.FeatureExtractor.extract = _long_extract


def _read_audio_untruncated(path: Path):
    if path.suffix.lower() in {".aif", ".aiff"}:
        sr, data = engine._read_aiff(path)
    else:
        sr, data = wavfile.read(str(path))
        if np.issubdtype(data.dtype, np.integer):
            info = np.iinfo(data.dtype)
            data = data.astype(np.float64) / max(abs(info.min), info.max)
        else:
            data = data.astype(np.float64)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    seconds = data.size / int(sr)
    if seconds > MAX_AUDIO_SECONDS + 1e-6:
        raise ValueError(f"{path.name} is {seconds:.1f}s; maximum supported length is 60 seconds.")
    peak = float(np.max(np.abs(data)))
    if peak > 0:
        data = data / peak
    return int(sr), np.asarray(data, dtype=np.float64)


engine.load_audio = _read_audio_untruncated


def _read_gene_sidecar(audio_path: Path):
    candidates = [audio_path.with_suffix(".json"), audio_path.with_name(audio_path.stem + ".genes.json")]
    for sidecar in candidates:
        if not sidecar.exists():
            continue
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        genes = payload.get("genes") if isinstance(payload, dict) else payload
        arr = np.asarray(genes, dtype=np.float64).reshape(-1)
        if arr.size != engine.N_GENES:
            raise ValueError(f"{sidecar.name} must contain exactly {engine.N_GENES} normalized gene values.")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0) or np.any(arr > 1):
            raise ValueError(f"{sidecar.name} gene values must be finite numbers in [0, 1].")
        return arr
    return None


def _make_training_set(synth, feats, n, seed, on_progress=None):
    x, y = _base_make_training_set(synth, feats, n=n, seed=seed, on_progress=on_progress)
    if not TRAINING_DIR.exists():
        return x, y
    examples_x, examples_y = [], []
    paths = sorted(p for p in TRAINING_DIR.iterdir() if p.suffix.lower() in {".wav", ".aif", ".aiff"})
    for path in paths:
        try:
            genes = _read_gene_sidecar(path)
            if genes is None:
                print(f"  skipping {path.name}: add a matching .json with its 240 labeled genes", flush=True)
                continue
            sr, audio = _read_audio_untruncated(path)
            examples_x.append(feats.extract(audio, sr=sr))
            examples_y.append(genes)
        except Exception as exc:
            print(f"  skipping training file {path.name}: {exc}", flush=True)
    if examples_x:
        print(f"  added {len(examples_x)} labeled example(s) from {TRAINING_DIR}", flush=True)
        x = np.concatenate([x, np.stack(examples_x)], axis=0)
        y = np.concatenate([y, np.stack(examples_y)], axis=0)
    return x, y


engine.make_training_set = _make_training_set


def _larger_patchnet_init(self, in_dim, hidden=(384, 384, 256, 192), seed=0):
    """Initialize a wider/deeper CPU MLP with 240 gene outputs."""
    rng = np.random.default_rng(seed)
    sizes = (in_dim,) + tuple(hidden) + (engine.N_GENES,)
    self.w = []
    self.b = []
    for a, c in zip(sizes[:-1], sizes[1:]):
        self.w.append(rng.normal(0.0, np.sqrt(2.0 / a), size=(a, c)))
        self.b.append(np.zeros(c, dtype=np.float64))
    self._m = [np.zeros_like(p) for p in self.w + self.b]
    self._v = [np.zeros_like(p) for p in self.w + self.b]
    self._t = 0


engine.PatchNet.__init__ = _larger_patchnet_init
advanced_genopatch.EnsembleGeneticOptimizer.synthetic_examples = 320
advanced_genopatch.EnsembleGeneticOptimizer.neural_epochs = 20


_ACTIVE_RENDER_SECONDS = None


def _long_run_pipeline(*args, **kwargs):
    global _ACTIVE_RENDER_SECONDS
    target = kwargs.get("target_audio")
    sr = kwargs.get("target_sr")
    if target is None and args:
        target = args[0]
    if sr is None and len(args) > 1:
        sr = args[1]
    if target is None or not sr:
        raise ValueError("Could not determine target audio duration.")
    _ACTIVE_RENDER_SECONDS = min(float(np.asarray(target).shape[0]) / int(sr), MAX_AUDIO_SECONDS)
    try:
        return _base_run_pipeline(*args, **kwargs)
    finally:
        _ACTIVE_RENDER_SECONDS = None


engine.run_pipeline = _long_run_pipeline


def _duration_render(self, genes, sr=engine.SR_RENDER, duration=engine.DURATION_S, stereo=False, quality="full"):
    actual_duration = _ACTIVE_RENDER_SECONDS if _ACTIVE_RENDER_SECONDS is not None and duration == engine.DURATION_S else duration
    return _layered_render(self, genes, sr=sr, duration=actual_duration, stereo=stereo, quality=quality)


engine.SynthEngine.render = _duration_render

if __name__ == "__main__":
    raise SystemExit(engine.main())
