"""Ensemble-neural, multi-start evolutionary mode for Genopatch.

Run this file instead of genopatch.py to train several independent inverse
models and let the existing island genetic optimizer refine the most promising
predictions. The original implementation remains available and unchanged.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

import genopatch as engine


class EnsembleGeneticOptimizer(engine.GeneticOptimizer):
    """Use a small neural ensemble to propose several genetic-search starts."""

    ensemble_size = 3
    synthetic_examples = 160
    neural_epochs = 12

    def evolve(self, seed_genes, target_features, on_progress=None):
        cfg = self.cfg
        started = engine.time.time()
        rng = np.random.default_rng(cfg.seed + 101)

        # All models see audio/features produced by this exact synthesizer.
        x, y = engine.make_training_set(
            self.synth,
            self.feats,
            n=self.synthetic_examples,
            seed=cfg.seed + 102,
            on_progress=on_progress,
        )
        proposals = [np.asarray(seed_genes, dtype=np.float64).copy()]
        for model_index in range(self.ensemble_size):
            model = engine.PatchNet(
                in_dim=self.feats.dim,
                hidden=(96, 64),
                seed=cfg.seed + 200 + model_index,
            )
            # Bootstrap resampling gives the independently initialized models
            # slightly different views of the synthetic training set.
            sample = rng.integers(0, len(x), size=len(x))
            model.train(
                x[sample],
                y[sample],
                epochs=self.neural_epochs,
                lr=5e-3,
                batch=32,
                on_progress=on_progress,
            )
            proposals.append(model.forward(target_features[None, :])[0])

        # Keep distinct, high-quality starts so ambiguous sounds can explore
        # different synth explanations instead of averaging them into one.
        ranked = sorted(
            ((self._fitness(g, target_features), g) for g in proposals),
            key=lambda item: item[0],
        )
        starts = []
        for _, genes in ranked:
            if not any(np.mean(np.abs(genes - prior)) < 0.015 for prior in starts):
                starts.append(genes.copy())
            if len(starts) >= self.ensemble_size:
                break

        total_generations = max(int(cfg.generations), 1)
        base, remainder = divmod(total_generations, len(starts))
        results = []
        generation_offset = 0
        for index, start in enumerate(starts):
            budget = max(base + (1 if index < remainder else 0), 1)
            local_cfg = replace(cfg, generations=budget)
            optimizer = engine.GeneticOptimizer(self.synth, self.feats, local_cfg)
            # Share evaluations across starts: identical genomes are only
            # rendered and scored once.
            optimizer._cache = self._cache

            def report(**event):
                if on_progress and event.get("stage") == "ga":
                    event["generation"] = generation_offset + int(event.get("generation", 0))
                    event["generations"] = total_generations
                if on_progress:
                    on_progress(**event)

            result = optimizer.evolve(start, target_features, on_progress=report if on_progress else None)
            results.append(result)
            generation_offset += budget

        best = min(results, key=lambda result: result["best_fitness"])
        winners = [winner for result in results for winner in result["branch_winners"]]
        history = [entry for result in results for entry in result["history"]]
        return {
            "best_genes": best["best_genes"],
            "best_fitness": best["best_fitness"],
            "branch_winners": winners,
            "history": history,
            "elapsed_s": engine.time.time() - started,
            "evals": len(self._cache),
        }


# run_pipeline resolves this global when it creates the optimizer.
engine.GeneticOptimizer = EnsembleGeneticOptimizer

if __name__ == "__main__":
    raise SystemExit(engine.main())
