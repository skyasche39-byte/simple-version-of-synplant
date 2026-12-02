# Long-form, three-layer mode

The default launcher now starts `longform_genopatch.py`. This enhanced runner:

- accepts WAV/AIFF target audio up to 60 seconds;
- analyzes up to 24 evenly spaced short windows from a long clip;
- expands the genome from 48 to 144 values by controlling three layered 48-gene synth voices;
- uses a larger MLP and a neural ensemble, then refines candidates with genetic search; and
- reads optional supervised examples from `training_audio/` when audio has a matching JSON sidecar with all 144 normalized genes.

Run from a terminal with `python longform_genopatch.py --cli path/to/reference.wav`. Use `python longform_genopatch.py --cli --self-test` to try the built-in demo. The GUI's **Load WAV** button also accepts longer clips.

## Limitations

The synthesizer still produces one static layered patch for the duration of a render. Long clips improve whole-clip timbre matching, but this is **not** note transcription or a sequence/motif reconstruction system. Matching a song phrase needs note/onset detection and time-varying note playback. Three layers add poly-timbral complexity, not three times as many distinct musical controls of every kind.

Training from real audio needs paired labels: put `name.wav` and `name.json` in `training_audio/`; the JSON must contain a `genes` list (or be a JSON list) of exactly 144 values in [0, 1]. Audio files with no matching gene labels are skipped for model training. The app can still use them as target references. Training uses CPU and may take substantially longer with larger clips or many examples.

The previous runner remains available with `python genopatch.py` (original 48-gene, short-clip path) and `python advanced_genopatch.py` (neural ensemble, original synth).
