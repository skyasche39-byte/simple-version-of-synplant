# Training audio folder

Put training examples in this folder. For each WAV/AIFF, add a JSON sidecar with the same base filename, containing the **144 normalized gene values** that generated that clip. Example pair:

```text
my_patch.wav
my_patch.json
```

The JSON can be either an array of 144 numbers or an object with a `genes` array. Values must be in the range 0–1. You can start from `out/best_patch.json` for a patch produced in three-layer mode: copy its `genes` array into a sidecar named after the WAV.

Audio without a matching sidecar is skipped for supervised training: audio by itself does not say which gene values produced it, so inventing labels would train the net incorrectly. Unlabeled audio can still be loaded as a target/reference in the app. Use audio you have permission to use, and keep large or copyrighted datasets out of Git.

The loader accepts WAV and AIFF up to 60 seconds. Keep examples short if possible; long examples are represented by features from several evenly spaced sections.
