#!/usr/bin/env python3
"""
Genopatch-style local patch engine
==================================

Analyze a short audio clip, map it onto a hardcoded 48-gene synthesizer,
then refine the genes with a numpy MLP initial guess plus island-model
genetic search.

The synthesizer is entirely procedural (NumPy / SciPy). No external
wavetables or pre-rendered samples are used.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy import signal
from scipy.io import wavfile

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SR_RENDER = 44100
SR_FITNESS = 16000
DURATION_S = 1.25
FIT_DURATION_S = 0.85
N_GENES = 48
FEATURE_HOP = 256
FEATURE_NFFT = 512
N_MELS = 26
N_MFCC = 13
N_RMS_BINS = 16
N_CENTROID_BINS = 8
NET_CACHE = Path(__file__).resolve().parent / "out" / "patchnet.npz"
ProgressFn = Callable[..., None]

# ---------------------------------------------------------------------------
# 48-gene layout
# ---------------------------------------------------------------------------
# Every gene is stored in [0, 1] and decoded to a musical range below.
# Keeping names here (and only here) makes the JSON patch self-describing
# and keeps the fitness loop aligned with the same synthesizer.

GENE_LAYOUT: list[dict[str, str]] = [
    # Oscillators / FM (0–15)
    {"name": "osc1_wave", "group": "osc", "desc": "Sine → saw → square morph"},
    {"name": "osc1_freq", "group": "osc", "desc": "Carrier frequency (log 40–1600 Hz)"},
    {"name": "osc1_gain", "group": "osc", "desc": "Carrier amplitude"},
    {"name": "osc2_wave", "group": "osc", "desc": "Second oscillator waveform morph"},
    {"name": "osc2_ratio", "group": "osc", "desc": "Osc2 frequency ratio vs osc1"},
    {"name": "osc2_gain", "group": "osc", "desc": "Osc2 amplitude"},
    {"name": "fm_index", "group": "osc", "desc": "FM modulation index"},
    {"name": "fm_feedback", "group": "osc", "desc": "FM feedback amount"},
    {"name": "mod_ratio", "group": "osc", "desc": "Modulator / carrier ratio"},
    {"name": "mod_wave", "group": "osc", "desc": "Modulator waveform morph"},
    {"name": "detune", "group": "osc", "desc": "Osc2 cents-style detune"},
    {"name": "sub_gain", "group": "osc", "desc": "Sub oscillator (osc1 / 2)"},
    {"name": "noise_gain", "group": "osc", "desc": "White-noise mix"},
    {"name": "osc_phase", "group": "osc", "desc": "Oscillator start phase"},
    {"name": "osc_mix", "group": "osc", "desc": "Balance osc1 vs osc2"},
    {"name": "unison_detune", "group": "osc", "desc": "Unison voice spread"},
    # Amp + mod envelopes (16–27)
    {"name": "amp_attack", "group": "env", "desc": "Amplitude attack"},
    {"name": "amp_decay", "group": "env", "desc": "Amplitude decay"},
    {"name": "amp_sustain", "group": "env", "desc": "Amplitude sustain level"},
    {"name": "amp_release", "group": "env", "desc": "Amplitude release"},
    {"name": "mod_attack", "group": "env", "desc": "Mod envelope attack"},
    {"name": "mod_decay", "group": "env", "desc": "Mod envelope decay"},
    {"name": "mod_sustain", "group": "env", "desc": "Mod envelope sustain"},
    {"name": "mod_release", "group": "env", "desc": "Mod envelope release"},
    {"name": "amp_level", "group": "env", "desc": "Patch output trim"},
    {"name": "mod_to_pitch", "group": "env", "desc": "Mod env → pitch"},
    {"name": "mod_to_fm", "group": "env", "desc": "Mod env → FM index"},
    {"name": "mod_to_filter", "group": "env", "desc": "Mod env → filter cutoff"},
    # Filter (28–33)
    {"name": "cutoff", "group": "filter", "desc": "Filter cutoff (log)"},
    {"name": "resonance", "group": "filter", "desc": "Filter Q"},
    {"name": "filter_env_amount", "group": "filter", "desc": "Filter ADSR depth"},
    {"name": "filter_mode", "group": "filter", "desc": "LP / BP / HP mix"},
    {"name": "filter_drive", "group": "filter", "desc": "Pre-filter saturator"},
    {"name": "filter_key_track", "group": "filter", "desc": "Cutoff follows osc1"},
    # LFO (34–37)
    {"name": "lfo_rate", "group": "lfo", "desc": "LFO rate"},
    {"name": "lfo_to_pitch", "group": "lfo", "desc": "LFO → pitch"},
    {"name": "lfo_to_filter", "group": "lfo", "desc": "LFO → cutoff"},
    {"name": "lfo_wave", "group": "lfo", "desc": "LFO sine → triangle → square"},
    # Effects / routing (38–47)
    {"name": "delay_time", "group": "fx", "desc": "Delay time"},
    {"name": "delay_feedback", "group": "fx", "desc": "Delay feedback"},
    {"name": "delay_mix", "group": "fx", "desc": "Delay wet mix"},
    {"name": "reverb_mix", "group": "fx", "desc": "Comb-reverb wet mix"},
    {"name": "reverb_decay", "group": "fx", "desc": "Comb-reverb decay"},
    {"name": "pan", "group": "fx", "desc": "Stereo pan"},
    {"name": "chorus_mix", "group": "fx", "desc": "Detuned chorus mix"},
    {"name": "saturation", "group": "fx", "desc": "Output tanh drive"},
    {"name": "output_gain", "group": "fx", "desc": "Final gain"},
    {"name": "brightness", "group": "fx", "desc": "Spectral tilt EQ"},
]

assert len(GENE_LAYOUT) == N_GENES


def gene_names() -> list[str]:
    return [g["name"] for g in GENE_LAYOUT]


def clip01(x: np.ndarray | float) -> np.ndarray | float:
    return np.clip(x, 0.0, 1.0)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def log_map(g: float, lo: float, hi: float) -> float:
    g = float(np.clip(g, 0.0, 1.0))
    return lo * (hi / lo) ** g


# ---------------------------------------------------------------------------
# Synthesizer
# ---------------------------------------------------------------------------


def _morph_osc(phase: np.ndarray, morph: float) -> np.ndarray:
    """Interpolate sine (0) → saw (0.5) → square (1)."""
    sine = np.sin(phase)
    frac = np.mod(phase, 2.0 * np.pi) / (2.0 * np.pi)
    saw = 2.0 * frac - 1.0
    square = np.where(frac < 0.5, 1.0, -1.0)
    if morph <= 0.5:
        t = morph * 2.0
        return (1.0 - t) * sine + t * saw
    t = (morph - 0.5) * 2.0
    return (1.0 - t) * saw + t * square


def _adsr(n: int, sr: int, attack: float, decay: float, sustain: float, release: float) -> np.ndarray:
    """Piecewise-linear ADSR. Times are seconds; sustain is a level."""
    a = max(int(attack * sr), 1)
    d = max(int(decay * sr), 1)
    r = max(int(release * sr), 1)
    sustain_n = max(n - (a + d + r), 1)
    if a + d + sustain_n + r > n:
        sustain_n = max(n - (a + d + r), 1)
    env = np.empty(n, dtype=np.float64)
    idx = 0
    env[idx : idx + a] = np.linspace(0.0, 1.0, a, endpoint=False)
    idx += a
    env[idx : idx + d] = np.linspace(1.0, sustain, d, endpoint=False)
    idx += d
    hold = min(sustain_n, n - idx)
    env[idx : idx + hold] = sustain
    idx += hold
    rem = n - idx
    if rem <= 0:
        return env
    rel = np.linspace(sustain, 0.0, rem)
    env[idx:] = rel
    return env


def _rbj_coeffs(kind: str, cutoff: float, q: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    cutoff = float(np.clip(cutoff, 40.0, 0.45 * sr))
    q = float(np.clip(q, 0.3, 12.0))
    w0 = 2.0 * np.pi * cutoff / sr
    alpha = np.sin(w0) / (2.0 * q)
    cosw = np.cos(w0)
    if kind == "lp":
        b0 = (1.0 - cosw) / 2.0
        b1 = 1.0 - cosw
        b2 = b0
    elif kind == "hp":
        b0 = (1.0 + cosw) / 2.0
        b1 = -(1.0 + cosw)
        b2 = b0
    else:  # bandpass (constant skirt gain)
        b0 = alpha
        b1 = 0.0
        b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * cosw
    a2 = 1.0 - alpha
    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return b, a


def _block_filter(
    x: np.ndarray,
    cutoffs: np.ndarray,
    q: float,
    mode: float,
    sr: int,
    block: int = 128,
    fast: bool = False,
) -> np.ndarray:
    """Time-varying biquad: LP/BP/HP mix with piecewise-constant coeffs."""
    n = x.size
    y = np.zeros_like(x)
    w_hp = float(np.clip(mode, 0.0, 1.0))
    if fast:
        kind = "lp" if w_hp < 0.34 else ("hp" if w_hp > 0.66 else "bp")
        zi = np.zeros(2)
        block = max(block, 256)
        for i in range(0, n, block):
            sl = slice(i, min(i + block, n))
            b, a = _rbj_coeffs(kind, float(cutoffs[i]), q, sr)
            y[sl], zi = signal.lfilter(b, a, x[sl], zi=zi)
        return y
    zi_lp = zi_bp = zi_hp = np.zeros(2)
    w_bp = 1.0 - abs(2.0 * w_hp - 1.0)
    w_lp = 1.0 - w_hp
    mix = np.array([w_lp, w_bp, w_hp], dtype=np.float64)
    mix /= mix.sum() + 1e-8
    for i in range(0, n, block):
        sl = slice(i, min(i + block, n))
        cut = float(cutoffs[i])
        b_lp, a_lp = _rbj_coeffs("lp", cut, q, sr)
        b_bp, a_bp = _rbj_coeffs("bp", cut, q, sr)
        b_hp, a_hp = _rbj_coeffs("hp", cut, q, sr)
        lp, zi_lp = signal.lfilter(b_lp, a_lp, x[sl], zi=zi_lp)
        bp, zi_bp = signal.lfilter(b_bp, a_bp, x[sl], zi=zi_bp)
        hp, zi_hp = signal.lfilter(b_hp, a_hp, x[sl], zi=zi_hp)
        y[sl] = mix[0] * lp + mix[1] * bp + mix[2] * hp
    return y


def _comb(x: np.ndarray, delay: int, g: float) -> np.ndarray:
    delay = max(int(delay), 2)
    b = np.array([1.0], dtype=np.float64)
    a = np.zeros(delay + 1, dtype=np.float64)
    a[0] = 1.0
    a[delay] = -float(np.clip(g, 0.0, 0.92))
    return signal.lfilter(b, a, x)


def _tilt_eq(x: np.ndarray, amount: float, sr: int) -> np.ndarray:
    """Brightness gene: 0 darkens via a one-pole lowpass, 1 stays brighter."""
    # pole near 2 kHz; mix with dry signal according to the gene.
    cutoff = 2000.0 / sr
    alpha = np.clip(np.exp(-2.0 * np.pi * cutoff), 0.05, 0.98)
    b = np.array([1.0 - alpha], dtype=np.float64)
    a = np.array([1.0, -alpha], dtype=np.float64)
    dark = signal.lfilter(b, a, x)
    return (1.0 - amount) * dark + amount * x


@dataclass
class SynthEngine:
    """Deterministic 48-parameter synthesizer.

    ``render(genes, sr, duration)`` always returns the same buffer for the
    same arguments. Stereo is produced at the end from a mono core plus pan.
    """

    rng_seed: int = 1

    def decode(self, genes: np.ndarray) -> dict[str, float]:
        g = np.asarray(genes, dtype=np.float64).reshape(N_GENES)
        g = np.clip(g, 0.0, 1.0)
        p: dict[str, float] = {}
        p["osc1_freq"] = log_map(g[1], 40.0, 1600.0)
        p["osc1_wave"] = g[0]
        p["osc1_gain"] = lerp(0.15, 1.0, g[2])
        p["osc2_wave"] = g[3]
        p["osc2_ratio"] = lerp(0.25, 4.0, g[4])
        p["osc2_gain"] = lerp(0.0, 1.0, g[5])
        p["fm_index"] = lerp(0.0, 8.0, g[6] ** 1.4)
        p["fm_feedback"] = lerp(0.0, 0.85, g[7])
        p["mod_ratio"] = lerp(0.5, 8.0, g[8])
        p["mod_wave"] = g[9]
        p["detune"] = lerp(-0.03, 0.03, g[10])
        p["sub_gain"] = lerp(0.0, 0.7, g[11])
        p["noise_gain"] = lerp(0.0, 0.35, g[12] ** 1.6)
        p["osc_phase"] = g[13] * 2.0 * np.pi
        p["osc_mix"] = g[14]
        p["unison_detune"] = lerp(0.0, 0.012, g[15])
        p["amp_attack"] = log_map(g[16], 0.003, 0.45)
        p["amp_decay"] = log_map(g[17], 0.01, 0.7)
        p["amp_sustain"] = g[18]
        p["amp_release"] = log_map(g[19], 0.02, 0.8)
        p["mod_attack"] = log_map(g[20], 0.003, 0.4)
        p["mod_decay"] = log_map(g[21], 0.02, 0.6)
        p["mod_sustain"] = g[22]
        p["mod_release"] = log_map(g[23], 0.02, 0.7)
        p["amp_level"] = lerp(0.25, 1.0, g[24])
        p["mod_to_pitch"] = lerp(-0.2, 0.2, g[25])
        p["mod_to_fm"] = lerp(0.0, 6.0, g[26])
        p["mod_to_filter"] = lerp(-1.0, 1.0, g[27])
        p["cutoff"] = log_map(g[28], 80.0, 8000.0)
        p["resonance"] = lerp(0.4, 9.0, g[29])
        p["filter_env_amount"] = lerp(0.0, 1.0, g[30])
        p["filter_mode"] = g[31]
        p["filter_drive"] = lerp(0.6, 3.5, g[32])
        p["filter_key_track"] = g[33]
        p["lfo_rate"] = log_map(g[34], 0.1, 12.0)
        p["lfo_to_pitch"] = lerp(0.0, 0.08, g[35])
        p["lfo_to_filter"] = lerp(0.0, 0.7, g[36])
        p["lfo_wave"] = g[37]
        p["delay_time"] = lerp(0.05, 0.38, g[38])
        p["delay_feedback"] = lerp(0.0, 0.72, g[39])
        p["delay_mix"] = lerp(0.0, 0.45, g[40])
        p["reverb_mix"] = lerp(0.0, 0.4, g[41])
        p["reverb_decay"] = lerp(0.15, 0.85, g[42])
        p["pan"] = g[43]
        p["chorus_mix"] = lerp(0.0, 0.4, g[44])
        p["saturation"] = lerp(0.7, 3.0, g[45])
        p["output_gain"] = lerp(0.35, 1.1, g[46])
        p["brightness"] = g[47]
        return p

    def render(
        self,
        genes: np.ndarray,
        sr: int = SR_RENDER,
        duration: float = DURATION_S,
        stereo: bool = False,
        quality: str = "full",
    ) -> np.ndarray:
        fast = quality == "fast"
        p = self.decode(genes)
        n = int(round(duration * sr))
        t = np.arange(n, dtype=np.float64) / sr
        rng = np.random.default_rng(self.rng_seed)

        amp_env = _adsr(n, sr, p["amp_attack"], p["amp_decay"], p["amp_sustain"], p["amp_release"])
        mod_env = _adsr(n, sr, p["mod_attack"], p["mod_decay"], p["mod_sustain"], p["mod_release"])

        lfo_phase = 2.0 * np.pi * p["lfo_rate"] * t
        lfo = _morph_osc(lfo_phase, p["lfo_wave"])

        pitch_mod = 1.0 + p["mod_to_pitch"] * mod_env + p["lfo_to_pitch"] * lfo
        fc = p["osc1_freq"] * pitch_mod
        fm = fc * p["mod_ratio"]
        f2 = fc * p["osc2_ratio"] * (1.0 + p["detune"])

        # Vectorized 2-operator FM. Feedback is injected as a carrier-rate
        # extra modulator so the inner loop stays fully numpy.
        mod_phase = 2.0 * np.pi * np.cumsum(fm) / sr + p["osc_phase"]
        modulator = _morph_osc(mod_phase, p["mod_wave"])
        index = p["fm_index"] + p["mod_to_fm"] * mod_env
        fb = p["fm_feedback"] * np.sin(2.0 * np.pi * np.cumsum(fc) / sr)
        car_phase = 2.0 * np.pi * np.cumsum(fc) / sr + index * modulator + fb + p["osc_phase"]
        osc1 = _morph_osc(car_phase, p["osc1_wave"]) * p["osc1_gain"]

        osc2_phase = 2.0 * np.pi * np.cumsum(f2) / sr
        osc2 = _morph_osc(osc2_phase, p["osc2_wave"]) * p["osc2_gain"]

        sub_phase = 2.0 * np.pi * np.cumsum(fc * 0.5) / sr
        sub = np.sin(sub_phase) * p["sub_gain"]

        mix = p["osc_mix"]
        core = (1.0 - mix) * osc1 + mix * osc2 + sub

        if not fast and p["unison_detune"] > 1e-5:
            u_phase = 2.0 * np.pi * np.cumsum(fc * (1.0 + p["unison_detune"])) / sr
            core = 0.72 * core + 0.28 * _morph_osc(u_phase, p["osc1_wave"])

        if p["noise_gain"] > 1e-4:
            core = core + p["noise_gain"] * rng.standard_normal(n)

        core = np.tanh(core * p["filter_drive"])

        cutoff = p["cutoff"] * (1.0 + 0.8 * p["filter_key_track"] * (p["osc1_freq"] / 440.0 - 1.0))
        cutoff = cutoff * (1.0 + p["filter_env_amount"] * p["mod_to_filter"] * mod_env)
        cutoff = cutoff * (1.0 + p["lfo_to_filter"] * lfo)
        cutoff = np.clip(cutoff, 60.0, 0.42 * sr)
        y = _block_filter(core, cutoff, p["resonance"], p["filter_mode"], sr, block=256 if fast else 128, fast=fast)

        if not fast and p["chorus_mix"] > 1e-4:
            depth = 0.0025
            delayed_t = t - depth * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.8 * t))
            delayed_t = np.clip(delayed_t, 0.0, t[-1])
            chorus = np.interp(delayed_t, t, y)
            y = (1.0 - p["chorus_mix"]) * y + p["chorus_mix"] * chorus

        if not fast and p["delay_mix"] > 1e-4:
            d = max(int(p["delay_time"] * sr), 2)
            delayed = _comb(y, d, p["delay_feedback"])
            y = (1.0 - p["delay_mix"]) * y + p["delay_mix"] * delayed

        if not fast and p["reverb_mix"] > 1e-4:
            g = p["reverb_decay"]
            rev = (
                _comb(y, int(0.0297 * sr), g)
                + _comb(y, int(0.0371 * sr), g * 0.95)
                + _comb(y, int(0.0411 * sr), g * 0.9)
                + _comb(y, int(0.0437 * sr), g * 0.85)
            ) * 0.25
            y = (1.0 - p["reverb_mix"]) * y + p["reverb_mix"] * rev

        if not fast:
            y = _tilt_eq(y, p["brightness"], sr)
        y = np.tanh(y * p["saturation"]) * p["amp_level"] * p["output_gain"]
        y *= amp_env

        peak = np.max(np.abs(y)) + 1e-12
        y = y / peak * 0.89

        if not stereo:
            return y.astype(np.float64)

        pan = float(np.clip(p["pan"], 0.0, 1.0))
        left = y * math.cos(pan * math.pi / 2.0)
        right = y * math.sin(pan * math.pi / 2.0)
        return np.stack([left, right], axis=1).astype(np.float64)


# ---------------------------------------------------------------------------
# Acoustic fingerprint
# ---------------------------------------------------------------------------


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10 ** (np.asarray(mel) / 2595.0) - 1.0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    fmin, fmax = 20.0, sr / 2.0
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        if center <= left or right <= center:
            continue
        fb[i - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        fb[i - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def _dct_ii(x: np.ndarray, n_mfcc: int) -> np.ndarray:
    n = x.shape[-1]
    k = np.arange(n_mfcc)[:, None]
    n_idx = np.arange(n)[None, :]
    basis = np.cos(np.pi * k * (2 * n_idx + 1) / (2.0 * n))
    basis[0] *= 1.0 / np.sqrt(2.0)
    return np.sqrt(2.0 / n) * (x @ basis.T)


@dataclass
class FeatureExtractor:
    """Fixed-length sonic fingerprint from a mono buffer.

    One STFT is shared by MFCCs, centroid, rolloff and band energies so the
    genetic loop stays cheap.
    """

    sr: int = SR_FITNESS
    n_fft: int = FEATURE_NFFT
    hop: int = FEATURE_HOP
    n_mels: int = N_MELS
    n_mfcc: int = N_MFCC

    def __post_init__(self) -> None:
        self._mel_fb = _mel_filterbank(self.sr, self.n_fft, self.n_mels)
        self._window = np.hanning(self.n_fft)

    @property
    def dim(self) -> int:
        # mfcc mean/std/delta + rms + centroid + scalar extras + 5 band energies
        return N_MFCC * 3 + N_RMS_BINS + N_CENTROID_BINS + 8 + 5

    def _stft(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x)
        if x.size < self.n_fft:
            x = np.pad(x, (0, self.n_fft - x.size))
        n_frames = 1 + (x.size - self.n_fft) // self.hop
        if n_frames < 1:
            n_frames = 1
        frames = np.lib.stride_tricks.as_strided(
            x,
            shape=(n_frames, self.n_fft),
            strides=(x.strides[0] * self.hop, x.strides[0]),
            writeable=False,
        )
        spec = np.fft.rfft(frames * self._window, n=self.n_fft, axis=1)
        return np.abs(spec) + 1e-12

    def _resample_profile(self, profile: np.ndarray, bins: int) -> np.ndarray:
        if profile.size == 0:
            return np.zeros(bins)
        xp = np.linspace(0.0, 1.0, profile.size)
        fp = np.linspace(0.0, 1.0, bins)
        return np.interp(fp, xp, profile)

    def _pitch(self, x: np.ndarray) -> tuple[float, float]:
        """Autocorrelation F0 + harmonicity on the loudest 80 ms."""
        win = int(0.04 * self.sr)
        if x.size < win:
            return 0.0, 0.0
        rms = np.convolve(x * x, np.ones(win) / win, mode="valid")
        start = int(np.argmax(rms))
        seg = x[start : start + win]
        seg = seg - np.mean(seg)
        corr = np.correlate(seg, seg, mode="full")[win - 1 :]
        min_lag = int(self.sr / 800.0)
        max_lag = int(self.sr / 60.0)
        max_lag = min(max_lag, corr.size - 1)
        if max_lag <= min_lag:
            return 0.0, 0.0
        region = corr[min_lag:max_lag]
        lag = int(np.argmax(region)) + min_lag
        f0 = self.sr / float(lag)
        harm = float(np.clip(region.max() / (corr[0] + 1e-12), 0.0, 1.0))
        return f0, harm

    def extract(self, audio: np.ndarray, sr: int | None = None) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim > 1:
            x = x.mean(axis=1)
        src_sr = int(sr or self.sr)
        if src_sr != self.sr and x.size > 1:
            g = math.gcd(src_sr, self.sr)
            x = signal.resample_poly(x, self.sr // g, src_sr // g)
        # Match the synthesizer's analysis window.
        target_n = int(FIT_DURATION_S * self.sr)
        if x.size < target_n:
            x = np.pad(x, (0, target_n - x.size))
        else:
            x = x[:target_n]
        peak = np.max(np.abs(x)) + 1e-12
        x = x / peak

        mag = self._stft(x)
        freqs = np.fft.rfftfreq(self.n_fft, 1.0 / self.sr)
        power = mag ** 2
        mel = mag @ self._mel_fb.T
        log_mel = np.log(mel + 1e-8)
        mfcc = _dct_ii(log_mel, self.n_mfcc)
        mfcc_mean = mfcc.mean(axis=0)
        mfcc_std = mfcc.std(axis=0)
        delta = np.diff(mfcc, axis=0, prepend=mfcc[:1])
        delta_mean = delta.mean(axis=0)

        hop = self.hop
        n_fr = max(x.size // hop, 1)
        trimmed = x[: n_fr * hop].reshape(n_fr, hop)
        rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
        rms_bins = self._resample_profile(rms, N_RMS_BINS)

        centroid = (mag * freqs).sum(axis=1) / mag.sum(axis=1)
        centroid_bins = self._resample_profile(centroid / (self.sr / 2.0), N_CENTROID_BINS)

        cum = np.cumsum(power, axis=1)
        rolloff_idx = np.argmax(cum >= 0.85 * cum[:, -1][:, None], axis=1)
        rolloff = freqs[np.clip(rolloff_idx, 0, freqs.size - 1)].mean() / (self.sr / 2.0)

        zc = np.mean(np.abs(np.diff(np.sign(x)))) * 0.5
        spec_flat = np.exp(np.mean(np.log(power.mean(axis=0) + 1e-12))) / (power.mean() + 1e-12)
        band_edges = [0, 200, 500, 2000, 6000, self.sr / 2]
        band_e = []
        for lo, hi in zip(band_edges[:-1], band_edges[1:]):
            mask = (freqs >= lo) & (freqs < hi)
            band_e.append(float(power[:, mask].mean()) if mask.any() else 0.0)
        band_e = np.array(band_e)
        band_e = band_e / (band_e.sum() + 1e-12)
        f0, harm = self._pitch(x)
        f0_n = np.clip(f0 / 800.0, 0.0, 1.0)

        extras = np.array(
            [
                zc,
                float(np.clip(spec_flat, 0.0, 1.0)),
                rolloff,
                f0_n,
                harm,
                rms_bins[0],
                rms_bins.max(),
                float(rms.std()),
            ],
            dtype=np.float64,
        )
        vec = np.concatenate(
            [mfcc_mean, mfcc_std, delta_mean, rms_bins, centroid_bins, extras, band_e]
        )
        if vec.size < self.dim:
            vec = np.pad(vec, (0, self.dim - vec.size))
        return vec[: self.dim].astype(np.float64)


def feature_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Weighted MSE: temporal envelope and MFCCs dominate the match."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    w = np.ones_like(a)
    w[:N_MFCC] = 1.6
    w[N_MFCC : 2 * N_MFCC] = 1.1
    rms_start = N_MFCC * 3
    w[rms_start : rms_start + N_RMS_BINS] = 1.8
    return float(np.mean(w * (a - b) ** 2))


# ---------------------------------------------------------------------------
# Neural initial guess (numpy MLP + Adam)
# ---------------------------------------------------------------------------


class PatchNet:
    """Feature vector → 48 genes.

    Trained on synthetic pairs from the same synthesizer / extractor used at
    inference time, so the network is a cheap inverse model of this engine.
    """

    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (64, 64), seed: int = 0):
        rng = np.random.default_rng(seed)
        sizes = (in_dim,) + hidden + (N_GENES,)
        self.w: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for a, c in zip(sizes[:-1], sizes[1:]):
            self.w.append(rng.normal(0.0, np.sqrt(2.0 / a), size=(a, c)))
            self.b.append(np.zeros(c))
        self._m = [np.zeros_like(p) for p in self.w + self.b]
        self._v = [np.zeros_like(p) for p in self.w + self.b]
        self._t = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            h = h @ w + b
            if i < len(self.w) - 1:
                h = np.tanh(h)
        return 1.0 / (1.0 + np.exp(-np.clip(h, -20, 20)))

    def _forward_cache(self, x: np.ndarray):
        acts = [x]
        h = x
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            z = h @ w + b
            if i < len(self.w) - 1:
                h = np.tanh(z)
            else:
                h = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
            acts.append(h)
        return acts

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {f"w{i}": w for i, w in enumerate(self.w)}
        payload.update({f"b{i}": b for i, b in enumerate(self.b)})
        payload["n"] = np.array([len(self.w)])
        np.savez(path, **payload)

    def load(self, path: Path) -> None:
        z = np.load(path)
        n = int(z["n"][0])
        self.w = [z[f"w{i}"] for i in range(n)]
        self.b = [z[f"b{i}"] for i in range(n)]
        self._m = [np.zeros_like(p) for p in self.w + self.b]
        self._v = [np.zeros_like(p) for p in self.w + self.b]
        self._t = 0

    def train(
        self,
        x: np.ndarray,
        y: np.ndarray,
        epochs: int = 12,
        lr: float = 8e-3,
        batch: int = 32,
        on_progress: ProgressFn | None = None,
    ) -> list[float]:
        n = x.shape[0]
        losses: list[float] = []
        for ep in range(epochs):
            perm = np.random.permutation(n)
            total = 0.0
            count = 0
            for i in range(0, n, batch):
                xb = x[perm[i : i + batch]]
                yb = y[perm[i : i + batch]]
                acts = self._forward_cache(xb)
                pred = acts[-1]
                err = pred - yb
                total += float(np.mean(err ** 2))
                count += 1
                # Backprop through sigmoid then tanh hidden layers.
                grad = err * pred * (1.0 - pred) / xb.shape[0]
                grads_w = []
                grads_b = []
                for layer in range(len(self.w) - 1, -1, -1):
                    a_prev = acts[layer]
                    grads_w.append(a_prev.T @ grad)
                    grads_b.append(grad.sum(axis=0))
                    if layer == 0:
                        break
                    grad = (grad @ self.w[layer].T) * (1.0 - acts[layer] ** 2)
                grads_w.reverse()
                grads_b.reverse()
                self._adam(grads_w, grads_b, lr)
            losses.append(total / max(count, 1))
            if (ep + 1) % max(epochs // 4, 1) == 0 or ep == 0:
                print(f"  net epoch {ep + 1:3d}/{epochs}  mse={losses[-1]:.5f}", flush=True)
            if on_progress:
                on_progress(stage="net", epoch=ep + 1, epochs=epochs, loss=losses[-1])
        return losses

    def _adam(self, gw: list[np.ndarray], gb: list[np.ndarray], lr: float) -> None:
        self._t += 1
        params = self.w + self.b
        grads = gw + gb
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(params, grads)):
            self._m[i] = b1 * self._m[i] + (1 - b1) * g
            self._v[i] = b2 * self._v[i] + (1 - b2) * (g ** 2)
            mhat = self._m[i] / (1 - b1 ** self._t)
            vhat = self._v[i] / (1 - b2 ** self._t)
            p -= lr * mhat / (np.sqrt(vhat) + eps)


def make_training_set(
    synth: SynthEngine,
    feats: FeatureExtractor,
    n: int,
    seed: int,
    on_progress: ProgressFn | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    genes = rng.random((n, N_GENES))
    # Bias a few genes toward "pluck-like" envelopes so the net sees attacks.
    genes[:, 16] = genes[:, 16] ** 2
    genes[:, 19] = 0.3 + 0.7 * genes[:, 19]
    x = np.zeros((n, feats.dim))
    for i in range(n):
        audio = synth.render(
            genes[i], sr=feats.sr, duration=FIT_DURATION_S, stereo=False, quality="fast"
        )
        x[i] = feats.extract(audio, sr=feats.sr)
        if (i + 1) % max(n // 4, 1) == 0:
            print(f"  synthetic pair {i + 1}/{n}", flush=True)
        if on_progress and ((i + 1) % 8 == 0 or i + 1 == n):
            on_progress(stage="dataset", done=i + 1, total=n)
    return x, genes


# ---------------------------------------------------------------------------
# Island-model genetic optimizer
# ---------------------------------------------------------------------------


@dataclass
class GeneticConfig:
    branches: int = 20
    population: int = 600
    generations: int = 900
    elite: int = 2
    mutate_sigma: float = 0.12
    seed: int = 7


class GeneticOptimizer:
    """Independent phenotypic branches (islands) around a neural seed.

    Each island keeps its own population so structurally different matches
    can survive. Fitness is feature-space MSE against the target clip.
    """

    def __init__(self, synth: SynthEngine, feats: FeatureExtractor, cfg: GeneticConfig):
        self.synth = synth
        self.feats = feats
        self.cfg = cfg
        self._cache: dict[bytes, float] = {}

    def _fitness(self, genes: np.ndarray, target: np.ndarray) -> float:
        key = np.ascontiguousarray(np.round(genes, 5)).tobytes()
        if key in self._cache:
            return self._cache[key]
        audio = self.synth.render(
            genes, sr=self.feats.sr, duration=FIT_DURATION_S, stereo=False, quality="fast"
        )
        vec = self.feats.extract(audio, sr=self.feats.sr)
        fit = feature_distance(vec, target)
        self._cache[key] = fit
        return fit

    def _mutate(self, genes: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
        noise = rng.normal(0.0, sigma, size=N_GENES)
        # Occasional large jumps on a few genes keep islands diverse.
        mask = rng.random(N_GENES) < 0.08
        noise[mask] += rng.normal(0.0, 0.35, size=int(mask.sum()))
        child = np.clip(genes + noise, 0.0, 1.0)
        return child

    def _crossover(self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mix = rng.random(N_GENES)
        return np.clip(mix * a + (1.0 - mix) * b, 0.0, 1.0)

    def evolve(
        self,
        seed_genes: np.ndarray,
        target_features: np.ndarray,
        on_progress: ProgressFn | None = None,
    ) -> dict:
        cfg = self.cfg
        cfg.elite = min(cfg.elite, max(cfg.population - 1, 1))
        rng = np.random.default_rng(cfg.seed)
        islands: list[np.ndarray] = []
        for b in range(cfg.branches):
            sigma = cfg.mutate_sigma * (0.6 + 0.8 * b / max(cfg.branches - 1, 1))
            pop = [np.clip(seed_genes + rng.normal(0.0, sigma, N_GENES), 0.0, 1.0) for _ in range(cfg.population)]
            pop[0] = seed_genes.copy()
            islands.append(np.stack(pop))

        history: list[dict] = []
        best_genes = seed_genes.copy()
        best_fit = self._fitness(best_genes, target_features)
        t0 = time.time()

        for gen in range(cfg.generations):
            branch_best: list[float] = []
            for bi, pop in enumerate(islands):
                scores = np.array([self._fitness(ind, target_features) for ind in pop])
                order = np.argsort(scores)
                pop = pop[order]
                scores = scores[order]
                branch_best.append(float(scores[0]))
                if scores[0] < best_fit:
                    best_fit = float(scores[0])
                    best_genes = pop[0].copy()

                sigma = cfg.mutate_sigma * (0.55 + 0.9 * bi / max(cfg.branches - 1, 1))
                sigma *= 0.92 ** gen  # anneal
                elite = pop[: cfg.elite]
                children = [e.copy() for e in elite]
                while len(children) < cfg.population:
                    i, j = rng.integers(0, min(cfg.elite + 3, pop.shape[0]), size=2)
                    child = self._crossover(pop[i], pop[j], rng)
                    child = self._mutate(child, rng, sigma)
                    children.append(child)
                islands[bi] = np.stack(children[: cfg.population])

            mean_b = float(np.mean(branch_best))
            history.append({"generation": gen + 1, "best": best_fit, "branches": branch_best, "mean": mean_b})
            bar = " ".join(f"{s:.4f}" for s in branch_best)
            print(
                f"gen {gen + 1:3d}/{cfg.generations} | best {best_fit:.5f} | "
                f"mean {mean_b:.5f} | branches [{bar}]",
                flush=True,
            )
            if on_progress:
                on_progress(
                    stage="ga",
                    generation=gen + 1,
                    generations=cfg.generations,
                    best=best_fit,
                    mean=mean_b,
                    branches=branch_best,
                    genes=best_genes.copy(),
                    evals=len(self._cache),
                )

        winners = []
        for pop in islands:
            scores = np.array([self._fitness(ind, target_features) for ind in pop])
            winners.append(pop[int(np.argmin(scores))].copy())

        return {
            "best_genes": best_genes,
            "best_fitness": best_fit,
            "branch_winners": winners,
            "history": history,
            "elapsed_s": time.time() - t0,
            "evals": len(self._cache),
        }


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------


def _read_aiff(path: Path) -> tuple[int, np.ndarray]:
    import aifc

    with aifc.open(str(path), "rb") as af:
        nch = af.getnchannels()
        sw = af.getsampwidth()
        sr = af.getframerate()
        n = af.getnframes()
        raw = af.readframes(n)
    if sw == 2:
        data = np.frombuffer(raw, dtype=">i2").astype(np.float64) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=">i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported AIFF sample width: {sw}")
    if nch > 1:
        data = data.reshape(-1, nch)
    return sr, data


def load_audio(path: Path) -> tuple[int, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix in {".aif", ".aiff"}:
        sr, data = _read_aiff(path)
    else:
        sr, data = wavfile.read(str(path))
        if np.issubdtype(data.dtype, np.integer):
            info = np.iinfo(data.dtype)
            data = data.astype(np.float64) / max(abs(info.min), info.max)
        else:
            data = data.astype(np.float64)
    if data.ndim > 1:
        data = data.mean(axis=1)
    max_n = int(2.0 * sr)
    if data.size > max_n:
        print(f"warning: truncating {path.name} to 2.0 s", flush=True)
        data = data[:max_n]
    peak = np.max(np.abs(data)) + 1e-12
    return int(sr), (data / peak).astype(np.float64)


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    x = np.asarray(audio, dtype=np.float64)
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), sr, pcm)


def genes_to_named(genes: Iterable[float]) -> dict[str, float]:
    return {name: float(v) for name, v in zip(gene_names(), genes)}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    target_audio: np.ndarray,
    target_sr: int,
    out_dir: Path,
    cfg: GeneticConfig,
    train_size: int,
    train_epochs: int,
    seed: int,
    on_progress: ProgressFn | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    synth = SynthEngine(rng_seed=seed)
    feats = FeatureExtractor(sr=SR_FITNESS)

    def note(msg: str, **kw) -> None:
        print(msg, flush=True)
        if on_progress:
            on_progress(message=msg, **kw)

    note("[1/4] extracting target fingerprint", stage="features")
    target_vec = feats.extract(target_audio, sr=target_sr)
    note(f"      feature dim = {feats.dim}", stage="features")

    net = PatchNet(in_dim=feats.dim, hidden=(64, 64), seed=seed + 2)
    cache_ok = False
    if NET_CACHE.exists():
        try:
            net.load(NET_CACHE)
            if net.w[0].shape[0] == feats.dim and net.w[-1].shape[1] == N_GENES:
                cache_ok = True
                note("[2/4] loaded cached inverse model (skip retrain)", stage="net")
        except Exception:
            cache_ok = False
    if not cache_ok:
        note("[2/4] training numpy inverse model on synthetic patches", stage="dataset")
        x, y = make_training_set(synth, feats, n=train_size, seed=seed + 1, on_progress=on_progress)
        net.train(x, y, epochs=train_epochs, lr=8e-3, batch=min(32, train_size), on_progress=on_progress)
        try:
            net.save(NET_CACHE)
        except Exception:
            pass
    guess = net.forward(target_vec[None, :])[0]
    note(f"      neural seed (first 8 genes) = {np.round(guess[:8], 3).tolist()}", stage="net", genes=guess.copy())

    note("[3/4] island genetic search", stage="ga")
    opt = GeneticOptimizer(synth, feats, cfg)
    result = opt.evolve(guess, target_vec, on_progress=on_progress)

    print("\n[4/4] rendering best patch", flush=True)
    stereo = synth.render(result["best_genes"], sr=SR_RENDER, duration=DURATION_S, stereo=True)
    wav_path = out_dir / "match.wav"
    save_wav(wav_path, stereo, SR_RENDER)

    patch = {
        "n_genes": N_GENES,
        "fitness_mse": result["best_fitness"],
        "elapsed_s": result["elapsed_s"],
        "evaluations": result["evals"],
        "duration_s": DURATION_S,
        "render_sr": SR_RENDER,
        "genes": [float(v) for v in result["best_genes"]],
        "named": genes_to_named(result["best_genes"]),
        "layout": GENE_LAYOUT,
        "history": result["history"],
    }
    json_path = out_dir / "best_patch.json"
    json_path.write_text(json.dumps(patch, indent=2), encoding="utf-8")

    winners = {
        "branches": [
            {"fitness": float(opt._fitness(g, target_vec)), "genes": [float(v) for v in g], "named": genes_to_named(g)}
            for g in result["branch_winners"]
        ]
    }
    (out_dir / "branch_winners.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")

    print(f"\nbest fitness  : {result['best_fitness']:.6f}")
    print(f"synth evals   : {result['evals']}")
    print(f"elapsed       : {result['elapsed_s']:.1f}s")
    print(f"wrote         : {json_path}")
    print(f"wrote         : {wav_path}")
    return patch


def hidden_preset(kind: str = "pluck") -> np.ndarray:
    """Hand-tuned genes used by --self-test so recovery error is measurable."""
    g = np.full(N_GENES, 0.35, dtype=np.float64)
    if kind == "pluck":
        g[0] = 0.22  # mostly sine/saw
        g[1] = 0.48  # ~220-ish
        g[2] = 0.85
        g[4] = 0.55
        g[5] = 0.25
        g[6] = 0.35
        g[8] = 0.42
        g[11] = 0.4
        g[16] = 0.05
        g[17] = 0.35
        g[18] = 0.15
        g[19] = 0.45
        g[24] = 0.8
        g[28] = 0.55
        g[29] = 0.25
        g[30] = 0.7
        g[38] = 0.2
        g[40] = 0.12
        g[41] = 0.18
        g[47] = 0.55
    return np.clip(g, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Pygame GUI
# ---------------------------------------------------------------------------

BG = (10, 12, 16)
PANEL = (18, 22, 30)
LINE = (38, 48, 62)
TEXT = (220, 228, 236)
MUTED = (120, 132, 148)
ACCENT = (80, 220, 180)
WARN = (255, 176, 80)
GROUP_COLORS = {
    "osc": (80, 210, 255),
    "env": (255, 168, 80),
    "filter": (120, 220, 120),
    "lfo": (186, 140, 255),
    "fx": (255, 110, 160),
}


def _downsample_wave(audio: np.ndarray, points: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.size == 0:
        return np.zeros(points)
    idx = np.linspace(0, x.size - 1, points)
    return np.interp(idx, np.arange(x.size), x)


def _pick_wav() -> str | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Choose a short WAV / AIFF",
            filetypes=[("Audio", "*.wav *.aif *.aiff"), ("All files", "*.*")],
        )
        root.destroy()
        return path or None
    except Exception:
        return None


def _to_sound(pygame, audio: np.ndarray, sr: int):
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    if sr != 44100 and x.shape[0] > 1:
        n = int(round(x.shape[0] * 44100 / sr))
        t_old = np.linspace(0.0, 1.0, x.shape[0])
        t_new = np.linspace(0.0, 1.0, max(n, 2))
        x = np.stack([np.interp(t_new, t_old, x[:, 0]), np.interp(t_new, t_old, x[:, 1])], axis=1)
    pcm = np.clip(x, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    return pygame.sndarray.make_sound(np.ascontiguousarray(pcm))


@dataclass
class GuiState:
    target: np.ndarray | None = None
    target_sr: int = SR_RENDER
    match: np.ndarray | None = None
    match_sr: int = SR_RENDER
    genes: np.ndarray = field(default_factory=lambda: np.full(N_GENES, 0.5))
    history: list[float] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    status: str = "Load a clip or run Demo, then Evolve."
    busy: bool = False
    fitness: float | None = None
    generation: int = 0
    generations: int = 900
    source_name: str = "none"


def run_gui(initial_path: str | None = None, self_test: bool = False, args: argparse.Namespace | None = None) -> int:
    try:
        import pygame
    except ImportError:
        print("pygame is not installed. From this folder run:\n  python -m pip install pygame", file=sys.stderr)
        return 1

    args = args or parse_args([])
    pygame.init()
    pygame.display.set_caption("Genopatch Engine")
    screen = pygame.display.set_mode((1280, 720))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    small = pygame.font.SysFont("consolas", 13)
    title = pygame.font.SysFont("consolas", 22, bold=True)
    try:
        pygame.mixer.init(frequency=44100, size=-16, channels=2)
    except Exception:
        pass

    state = GuiState(generations=args.generations)
    events: queue.Queue = queue.Queue()
    synth = SynthEngine(rng_seed=args.seed)
    buttons = [
        ("Load WAV", pygame.Rect(24, 64, 140, 36)),
        ("Demo", pygame.Rect(176, 64, 100, 36)),
        ("Evolve", pygame.Rect(288, 64, 120, 36)),
        ("Play Target", pygame.Rect(420, 64, 140, 36)),
        ("Play Match", pygame.Rect(572, 64, 140, 36)),
        ("Stop", pygame.Rect(724, 64, 90, 36)),
    ]

    def log(msg: str) -> None:
        state.log.append(msg)
        state.log = state.log[-8:]
        state.status = msg

    def play(kind: str) -> None:
        buf = state.target if kind == "target" else state.match
        sr = state.target_sr if kind == "target" else state.match_sr
        if buf is None:
            log("Nothing to play yet.")
            return
        try:
            snd = _to_sound(pygame, buf, sr)
            snd.play()
        except Exception as exc:
            log(f"playback error: {exc}")

    def start_evolve() -> None:
        if state.busy:
            return
        if state.target is None:
            log("Load a WAV or click Demo first.")
            return
        state.busy = True
        state.history = []
        log("Evolving… UI stays live.")
        cfg = GeneticConfig(
            branches=args.branches,
            population=args.population,
            generations=args.generations,
            seed=args.seed,
        )
        target = state.target
        target_sr = state.target_sr
        out_dir = Path(args.out_dir)

        def on_progress(**kw) -> None:
            events.put(("progress", kw))

        def worker() -> None:
            try:
                patch = run_pipeline(
                    target_audio=target,
                    target_sr=target_sr,
                    out_dir=out_dir,
                    cfg=cfg,
                    train_size=args.train_size,
                    train_epochs=args.train_epochs,
                    seed=args.seed,
                    on_progress=on_progress,
                )
                audio = synth.render(np.array(patch["genes"]), sr=SR_RENDER, duration=DURATION_S, stereo=True, quality="full")
                events.put(("done", {"patch": patch, "audio": audio}))
            except Exception as exc:
                events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def load_path(path: str) -> None:
        p = Path(path)
        try:
            sr, audio = load_audio(p)
        except Exception as exc:
            log(f"could not load: {exc}")
            return
        state.target = audio
        state.target_sr = sr
        state.source_name = p.name
        log(f"loaded {p.name}  ({audio.size / sr:.2f}s)")

    def load_demo() -> None:
        genes = hidden_preset("pluck")
        audio = synth.render(genes, sr=SR_RENDER, duration=DURATION_S, stereo=False, quality="full")
        state.target = audio
        state.target_sr = SR_RENDER
        state.source_name = "demo pluck"
        log("demo target ready — click Evolve")

    if initial_path:
        load_path(initial_path)
    elif self_test:
        load_demo()

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.DROPFILE:
                load_path(ev.file)
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    play("match" if state.match is not None else "target")
                elif ev.key == pygame.K_e:
                    start_evolve()
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                for name, rect in buttons:
                    if rect.collidepoint(ev.pos):
                        if name == "Load WAV":
                            picked = _pick_wav()
                            if picked:
                                load_path(picked)
                        elif name == "Demo":
                            load_demo()
                        elif name == "Evolve":
                            start_evolve()
                        elif name == "Play Target":
                            play("target")
                        elif name == "Play Match":
                            play("match")
                        elif name == "Stop":
                            try:
                                pygame.mixer.stop()
                            except Exception:
                                pass

        while True:
            try:
                kind, payload = events.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                msg = payload.get("message")
                if msg:
                    log(str(msg))
                if "genes" in payload:
                    state.genes = np.clip(np.asarray(payload["genes"], dtype=np.float64), 0, 1)
                    preview = synth.render(state.genes, sr=22050, duration=0.7, stereo=False, quality="fast")
                    state.match = preview
                    state.match_sr = 22050
                if payload.get("stage") == "ga" and "best" in payload:
                    state.fitness = float(payload["best"])
                    state.generation = int(payload.get("generation", 0))
                    state.generations = int(payload.get("generations", state.generations))
                    state.history.append(state.fitness)
                    log(
                        f"gen {state.generation}/{state.generations}  fitness {state.fitness:.5f}"
                    )
                elif payload.get("stage") == "dataset":
                    log(f"training data {payload.get('done')}/{payload.get('total')}")
                elif payload.get("stage") == "net" and "epoch" in payload:
                    log(f"net epoch {payload.get('epoch')}/{payload.get('epochs')}")
            elif kind == "done":
                patch = payload["patch"]
                state.genes = np.array(patch["genes"], dtype=np.float64)
                state.match = payload["audio"]
                state.match_sr = SR_RENDER
                state.fitness = float(patch.get("fitness_mse", 0.0))
                state.busy = False
                log(f"done  fitness {state.fitness:.5f}  saved to {args.out_dir}/")
            elif kind == "error":
                state.busy = False
                log(f"error: {payload}")

        screen.fill(BG)
        pygame.draw.rect(screen, PANEL, pygame.Rect(0, 0, 1280, 52))
        screen.blit(title.render("GENOPATCH", True, ACCENT), (24, 14))
        screen.blit(small.render("drop a short .wav  ·  space plays  ·  esc quits", True, MUTED), (180, 20))
        fit_txt = "—" if state.fitness is None else f"{state.fitness:.5f}"
        screen.blit(font.render(f"fitness {fit_txt}", True, TEXT), (980, 18))

        mouse = pygame.mouse.get_pos()
        for name, rect in buttons:
            hot = rect.collidepoint(mouse)
            disabled = state.busy and name in {"Load WAV", "Demo", "Evolve"}
            fill = (40, 70, 62) if hot and not disabled else PANEL
            pygame.draw.rect(screen, fill, rect, border_radius=6)
            pygame.draw.rect(screen, ACCENT if not disabled else LINE, rect, 1, border_radius=6)
            label = small.render(name, True, MUTED if disabled else TEXT)
            screen.blit(label, (rect.x + 12, rect.y + 10))

        def draw_wave(rect: pygame.Rect, audio: np.ndarray | None, color) -> None:
            pygame.draw.rect(screen, PANEL, rect, border_radius=8)
            pygame.draw.rect(screen, LINE, rect, 1, border_radius=8)
            mid = rect.y + rect.h // 2
            pygame.draw.line(screen, LINE, (rect.x + 8, mid), (rect.right - 8, mid), 1)
            if audio is None:
                return
            wave = _downsample_wave(audio, rect.w - 16)
            pts = []
            for i, v in enumerate(wave):
                x = rect.x + 8 + i
                y = mid - int(v * (rect.h * 0.42))
                pts.append((x, y))
            if len(pts) > 1:
                pygame.draw.aalines(screen, color, False, pts)

        screen.blit(small.render(f"TARGET  {state.source_name}", True, MUTED), (24, 118))
        draw_wave(pygame.Rect(24, 138, 760, 150), state.target, ACCENT)
        screen.blit(small.render("MATCH  48-gene synth", True, MUTED), (24, 300))
        draw_wave(pygame.Rect(24, 320, 760, 150), state.match, (255, 168, 80))

        chart = pygame.Rect(800, 138, 456, 150)
        pygame.draw.rect(screen, PANEL, chart, border_radius=8)
        pygame.draw.rect(screen, LINE, chart, 1, border_radius=8)
        screen.blit(small.render("FITNESS (lower is closer)", True, MUTED), (812, 148))
        if len(state.history) >= 2:
            lo, hi = min(state.history), max(state.history)
            span = max(hi - lo, 1e-9)
            pts = []
            for i, v in enumerate(state.history):
                x = chart.x + 16 + int(i / (len(state.history) - 1) * (chart.w - 32))
                y = chart.bottom - 16 - int((v - lo) / span * (chart.h - 48))
                pts.append((x, y))
            pygame.draw.aalines(screen, WARN, False, pts)
        elif state.history:
            screen.blit(small.render(f"{state.history[-1]:.5f}", True, TEXT), (812, 200))

        gene_panel = pygame.Rect(800, 308, 456, 270)
        pygame.draw.rect(screen, PANEL, gene_panel, border_radius=8)
        pygame.draw.rect(screen, LINE, gene_panel, 1, border_radius=8)
        screen.blit(small.render("48 GENES", True, MUTED), (812, 318))
        cols, rows = 12, 4
        gw, gh = 34, 52
        ox, oy = 818, 344
        for i, spec in enumerate(GENE_LAYOUT):
            c, r = i % cols, i // cols
            x = ox + c * gw
            y = oy + r * gh
            h = int(np.clip(state.genes[i], 0, 1) * 36)
            pygame.draw.rect(screen, (28, 32, 40), (x, y, 22, 36), border_radius=3)
            pygame.draw.rect(
                screen,
                GROUP_COLORS.get(spec["group"], ACCENT),
                (x, y + 36 - h, 22, max(h, 1)),
                border_radius=3,
            )

        log_panel = pygame.Rect(24, 490, 1232, 170)
        pygame.draw.rect(screen, PANEL, log_panel, border_radius=8)
        pygame.draw.rect(screen, LINE, log_panel, 1, border_radius=8)
        busy = "  [working]" if state.busy else ""
        screen.blit(font.render(state.status + busy, True, ACCENT if state.busy else TEXT), (40, 506))
        for i, line in enumerate(state.log[-6:]):
            screen.blit(small.render(line, True, MUTED), (40, 536 + i * 18))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Map a short audio clip onto a 48-gene synthesizer (Genopatch-style).",
    )
    p.add_argument("input", nargs="?", help="Path to a short .wav / .aiff clip (< 2 s)")
    p.add_argument("--out-dir", default="out", help="Directory for JSON + rendered WAV")
    p.add_argument("--generations", type=int, default=6)
    p.add_argument("--branches", type=int, default=4)
    p.add_argument("--population", type=int, default=6)
    p.add_argument("--train-size", type=int, default=48)
    p.add_argument("--train-epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--self-test", action="store_true", help="Invent a target patch and try to recover it")
    p.add_argument("--cli", action="store_true", help="Run the terminal pipeline instead of the pygame GUI")
    p.add_argument("--gui", action="store_true", help="Open the pygame GUI (default if no --cli)")
    return p.parse_args(argv)


def _pause_before_close() -> None:
    """Keep a double-clicked Windows console open long enough to read output."""
    if sys.platform != "win32":
        return
    try:
        if sys.stdin is None or not sys.stdin.isatty():
            return
        input("\nPress Enter to close this window...")
    except EOFError:
        pass


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    use_gui = not args.cli
    if args.gui:
        use_gui = True
    if use_gui and not args.cli:
        return run_gui(initial_path=args.input, self_test=args.self_test, args=args)

    if not args.self_test and not args.input:
        print(
            "No input .wav given, so running the built-in self-test.\n"
            "Pass a clip path later, e.g.  genopatch.py my_sound.wav\n",
            flush=True,
        )
        args.self_test = True

    cfg = GeneticConfig(
        branches=args.branches,
        population=args.population,
        generations=args.generations,
        seed=args.seed,
    )
    synth = SynthEngine(rng_seed=args.seed)

    if args.self_test:
        print("self-test: rendering hidden pluck preset as the target", flush=True)
        truth = hidden_preset("pluck")
        target = synth.render(truth, sr=SR_RENDER, duration=DURATION_S, stereo=False)
        target_sr = SR_RENDER
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_wav(out_dir / "target_hidden.wav", target, SR_RENDER)
        (out_dir / "target_hidden_genes.json").write_text(
            json.dumps({"genes": truth.tolist(), "named": genes_to_named(truth)}, indent=2),
            encoding="utf-8",
        )
    else:
        path = Path(args.input)
        if not path.exists():
            print(f"error: file not found: {path}", file=sys.stderr)
            return 1
        target_sr, target = load_audio(path)
        out_dir = Path(args.out_dir)

    patch = run_pipeline(
        target_audio=target,
        target_sr=target_sr,
        out_dir=out_dir,
        cfg=cfg,
        train_size=args.train_size,
        train_epochs=args.train_epochs,
        seed=args.seed,
    )

    if args.self_test:
        rec = np.array(patch["genes"])
        truth = hidden_preset("pluck")
        mae = float(np.mean(np.abs(rec - truth)))
        print(f"self-test gene MAE vs hidden preset: {mae:.4f}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except KeyboardInterrupt:
        print("\nstopped by user", file=sys.stderr)
        code = 130
    except Exception as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        code = 1
    if "--cli" in sys.argv or "--self-test" in sys.argv:
        _pause_before_close()
    raise SystemExit(code)
