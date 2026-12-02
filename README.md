# Genopatch Engine

A local, single-file recreation of the **Genopatch** idea: analyze a short audio sample, map it onto a hardcoded 48-gene synthesizer, then refine the patch with a tiny neural guess plus island-model genetic search.

Everything runs on CPU. There are no cloud APIs and no external wavetables.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Usage

Double-click `Run-Genopatch.bat`, or:

```bash
python genopatch.py
```

That opens a pygame window: load a short WAV (or Demo), click **Evolve**, watch genes and fitness update, then **Play Match**.

Terminal-only:

```bash
python genopatch.py --cli path\to\target.wav
python genopatch.py --cli --self-test
```

AIFF is also accepted. Clips should be under about 2 seconds.

Useful flags:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--out-dir` | `./out` | Where the JSON patch and rendered WAV are written |
| `--generations` | `12` | Genetic generations per branch |
| `--branches` | `6` | Independent phenotypic islands |
| `--population` | `10` | Candidates per island |
| `--train-size` | `256` | Synthetic pairs used to fit the numpy MLP |
| `--seed` | `7` | Reproducibility |
| `--self-test` | off | Invent a target patch, then try to recover it |

Example:

```bash
python genopatch.py --self-test --generations 8 --branches 4 --population 8
```

Outputs:

- `out/best_patch.json` — the 48 genes, named mapping, and fitness
- `out/match.wav` — 44.1 kHz stereo render of the recovered patch
- `out/branch_winners.json` — best genome from each island (diversity snapshot)

## Architecture

1. **48-parameter numpy synthesizer** — 2-operator FM, morphing waveforms, ADSR, SVF-style biquad, delay, comb reverb, pan.
2. **Acoustic fingerprint** — one STFT drives MFCCs, spectral centroid/rolloff, RMS envelope, ZCR, and an autocorrelation pitch estimate.
3. **Neural initial guess** — a small feedforward net trained on-the-fly from random gene → audio → feature pairs.
4. **Genetic islands** — each branch mutates around that guess; fitness is MSE between feature vectors.
