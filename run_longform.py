"""Launcher with adjustable search settings and fast training defaults.

The settings dialog is intentionally separate from the synth implementation so
headless/CLI runs do not need Tkinter. Defaults are conservative for CPU use;
raising dataset size, epochs, population, or islands increases runtime.
"""

from __future__ import annotations

import sys

import longform_genopatch as mode

engine = mode.engine

# Defaults intended to keep the built-in synthetic training short on ordinary
# desktop CPUs. Explicit CLI values are preserved.
_original_parse_args = engine.parse_args


def _parse_args(argv=None):
    args = _original_parse_args(argv)
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--train-size" not in raw:
        args.train_size = 16
    if "--train-epochs" not in raw:
        args.train_epochs = 2
    return args


engine.parse_args = _parse_args

# Keep the larger network, but use one small ensemble member in fast mode. The
# genetic optimizer still searches multiple islands from that neural proposal.
mode.advanced_genopatch.EnsembleGeneticOptimizer.ensemble_size = 1
mode.advanced_genopatch.EnsembleGeneticOptimizer.synthetic_examples = 16
mode.advanced_genopatch.EnsembleGeneticOptimizer.neural_epochs = 2


def _settings_dialog(args):
    """Show editable sliders before opening the main GUI; return args unchanged if unavailable."""
    try:
        import tkinter as tk
        from tkinter import ttk

        root = tk.Tk()
        root.title("Genopatch settings")
        root.resizable(False, False)
        values = {
            "Islands": ("branches", args.branches, 1, 8),
            "Population per island": ("population", args.population, 2, 32),
            "Genetic generations": ("generations", args.generations, 1, 60),
            "Synthetic training examples": ("train_size", args.train_size, 8, 96),
            "Training epochs": ("train_epochs", args.train_epochs, 1, 12),
        }
        variables = {}
        ttk.Label(
            root,
            text="More search/training can improve results but takes longer.",
            wraplength=390,
        ).grid(row=0, column=0, columnspan=3, padx=14, pady=(12, 8), sticky="w")
        for row, (label, (attribute, initial, low, high)) in enumerate(values.items(), start=1):
            ttk.Label(root, text=label).grid(row=row, column=0, padx=14, pady=5, sticky="w")
            variable = tk.IntVar(value=max(low, min(high, int(initial))))
            variables[attribute] = variable
            scale = ttk.Scale(root, from_=low, to=high, variable=variable, orient="horizontal", length=230)
            scale.grid(row=row, column=1, padx=8, pady=5, sticky="ew")
            value_label = ttk.Label(root, textvariable=variable, width=4)
            value_label.grid(row=row, column=2, padx=(0, 14), pady=5)

        accepted = {"value": False}

        def start():
            for attribute, variable in variables.items():
                setattr(args, attribute, int(variable.get()))
            accepted["value"] = True
            root.destroy()

        def cancel():
            root.destroy()

        buttons = ttk.Frame(root)
        buttons.grid(row=len(values) + 1, column=0, columnspan=3, padx=14, pady=12, sticky="e")
        ttk.Button(buttons, text="Use settings", command=start).pack(side="right", padx=(8, 0))
        ttk.Button(buttons, text="Cancel", command=cancel).pack(side="right")
        root.protocol("WM_DELETE_WINDOW", cancel)
        root.mainloop()
        if not accepted["value"]:
            raise SystemExit(0)
        return args
    except ImportError:
        print("Tkinter unavailable; using fast default settings.", flush=True)
        return args


def main():
    args = engine.parse_args()
    use_gui = not args.cli or args.gui
    if use_gui:
        args = _settings_dialog(args)
        return engine.run_gui(initial_path=args.input, self_test=args.self_test, args=args)
    # Let the engine's normal CLI pipeline run with the patched fast defaults.
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
