# Enhanced neural-ensemble mode

Genopatch now includes an opt-in enhanced runner, `advanced_genopatch.py`. It leaves the original `genopatch.py` available, but uses three independently initialized neural inverse models trained on bootstrapped synthetic patches. Their strongest, distinct gene predictions become separate starting points for the island genetic search. Search evaluations are cached across starts.

The Windows double-click launcher (`Run-Genopatch.bat`) starts enhanced mode. To use it from a terminal:

```bash
python advanced_genopatch.py --cli --self-test
python advanced_genopatch.py --cli path/to/target.wav
```

The ensemble training adds startup time and uses CPU; the original lightweight runner is still available with `python genopatch.py`. The neural predictions are starting guesses, not guaranteed exact reconstructions—the genetic search still does the final matching.
