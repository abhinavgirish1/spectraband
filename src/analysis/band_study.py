import itertools
import json
import time
from pathlib import Path

import numpy as np
import yaml

from src.analysis.band_selection import (mutual_information_ranking,
                                          redundancy_penalized_ranking,
                                          uniform_band_indices)
from src.evaluate import evaluate_run
from src.train import build_datasets, train_one_run

N_BANDS = 200


def run_band_study(config, output_dir):
    output_dir = Path(output_dir)
    k_values = config["band_study"]["k_values"]
    methods = config["band_study"]["methods"]
    seeds = config["seed_list"]

    summary = []
    for seed in seeds:
        # compute each ranking once per seed and reuse it for every k
        train_ds, _, _, _, _ = build_datasets(config, seed, band_indices=None)
        mi_order, _ = mutual_information_ranking(train_ds.spectra, train_ds.labels, seed=seed)
        mrmr_order = redundancy_penalized_ranking(train_ds.spectra, train_ds.labels, seed=seed)

        for method, k in itertools.product(methods, k_values):
            if method == "uniform":
                band_idx = uniform_band_indices(N_BANDS, k)
            elif method == "mutual_information":
                band_idx = np.sort(mi_order[:k])
            elif method == "mrmr":
                band_idx = np.sort(mrmr_order[:k])
            else:
                raise ValueError(f"unknown band selection method: {method}")

            run_id = f"band_{method}_k{k:03d}_seed{seed}"
            run_dir = output_dir / run_id

            # skip training if this run was already done in an earlier pass (e.g.
            # adding a method later shouldn't mean retraining MI and uniform too).
            # evaluation is cheap (one forward pass) so it always reruns fresh.
            t0 = time.time()
            if (run_dir / "metrics.json").exists() and (run_dir / "model.pt").exists():
                with open(run_dir / "metrics.json") as f:
                    metrics = json.load(f)
            else:
                metrics = train_one_run(config, seed, run_dir, band_indices=band_idx, verbose=False)
            eval_results = evaluate_run(run_dir)
            elapsed = time.time() - t0

            record = {
                "run_id": run_id, "method": method, "k": k, "seed": seed,
                "oa": eval_results["oa"], "aa": eval_results["aa"], "kappa": eval_results["kappa"],
                "best_epoch": metrics["best_epoch"], "best_val_acc": metrics["best_val_acc"],
                "elapsed_sec": elapsed,
            }
            summary.append(record)
            print(f"[{run_id}] OA={record['oa']:.4f} AA={record['aa']:.4f} "
                  f"kappa={record['kappa']:.4f} ({elapsed:.1f}s)", flush=True)

            with open(output_dir / "band_study_summary.json", "w") as f:
                json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    output_dir = Path(config["paths"]["runs_dir"])
    n_runs = len(config["seed_list"]) * len(config["band_study"]["methods"]) * len(config["band_study"]["k_values"])
    print(f"starting band study: {n_runs} runs", flush=True)
    run_band_study(config, output_dir)
    print("band study complete", flush=True)
