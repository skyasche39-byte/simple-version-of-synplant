# Fast training and adjustable search settings

The default Windows launcher now opens a settings dialog before the main GUI. Sliders configure islands, population per island, genetic generations, synthetic training examples, and neural training epochs. Larger values generally take longer.

The fast defaults use a 16-example synthetic set, 2 training epochs, and one neural proposal. The network remains wider/deeper, while genetic search still runs island branches. This conservative preset is intended to keep neural fitting short on typical desktop CPUs, but runtime depends on hardware and audio; higher slider values can exceed one minute.

Command-line mode remains available:

```bash
python run_longform.py --cli --self-test
python run_longform.py --cli path/to/reference.wav --train-size 16 --train-epochs 2 --branches 2 --population 4 --generations 6
```

The long-form runner supports up to 60-second references and five synth layers (240 genes total). Labeled training files in `training_audio/` need matching JSON sidecars with exactly 240 normalized gene values. Audio without gene labels can be used as a matching target but cannot supervise the gene predictor.
