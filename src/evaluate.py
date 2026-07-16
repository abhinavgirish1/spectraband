import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader

from src.data.dataset import SpectraDataset
from src.data.load import load_from_config
from src.data.preprocess import apply_normalisation, fit_band_stats
from src.data.split import disjoint_split, exclude_classes
from src.models.cnn1d import CNN1D
from src.train import get_device

CLASS_NAMES = {
    1: "Alfalfa", 2: "Corn-notill", 3: "Corn-mintill", 4: "Corn",
    5: "Grass-pasture", 6: "Grass-trees", 7: "Grass-pasture-mowed",
    8: "Hay-windrowed", 9: "Oats", 10: "Soybean-notill", 11: "Soybean-mintill",
    12: "Soybean-clean", 13: "Wheat", 14: "Woods",
    15: "Buildings-Grass-Trees-Drives", 16: "Stone-Steel-Towers",
}


def rebuild_split_from_run(run_dir):
    run_dir = Path(run_dir)
    with open(run_dir / "metrics.json") as f:
        metrics = json.load(f)
    with open(run_dir / "config_snapshot.yaml") as f:
        config = yaml.safe_load(f)
    d = config["data"]

    cube, gt = load_from_config("config.yaml")
    band_indices = metrics.get("band_indices")
    if band_indices is not None:
        cube = cube[:, :, band_indices]
    gt_used = exclude_classes(gt, metrics["excluded_classes"])
    train_mask, val_mask, test_mask = disjoint_split(
        gt_used,
        tile_size=d["split_tile_size"],
        train_frac=d["split_train_frac"],
        val_frac=d["split_val_frac"],
        test_frac=d["split_test_frac"],
        buffer=d["split_buffer"],
        seed=metrics["split_seed_used"],
    )
    return config, metrics, cube, gt_used, train_mask, test_mask


def evaluate_run(run_dir):
    config, metrics, cube, gt_used, train_mask, test_mask = rebuild_split_from_run(run_dir)

    mean, std = fit_band_stats(cube, train_mask)
    normed = apply_normalisation(cube, mean, std)
    class_ids = metrics["class_ids"]
    test_ds = SpectraDataset(normed, gt_used, test_mask, class_ids)
    test_loader = DataLoader(test_ds, batch_size=config["train"]["batch_size"], shuffle=False)

    device = get_device()
    model = CNN1D(n_classes=len(class_ids), in_channels=config["model"]["in_channels"]).to(device)
    model.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            preds = model(x).argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(y.numpy())
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    oa = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_ids))))
    per_class_acc = {}
    per_class_support = {}
    for i, c in enumerate(class_ids):
        support = int(cm[i].sum())
        correct = int(cm[i, i])
        per_class_acc[c] = (correct / support) if support > 0 else float("nan")
        per_class_support[c] = support
    aa = float(np.nanmean(list(per_class_acc.values())))

    return {
        "oa": float(oa),
        "aa": aa,
        "kappa": float(kappa),
        "per_class_accuracy": per_class_acc,
        "per_class_support": per_class_support,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_dir = Path(sys.argv[1])
    else:
        run_dir = sorted(Path("experiments/runs").iterdir())[-1]

    results = evaluate_run(run_dir)

    print(run_dir)
    print("OA", results["oa"])
    print("AA", results["aa"])  # OA looks better than AA because of class imbalance
    print("kappa", results["kappa"])

    for c in results["per_class_accuracy"]:
        name = CLASS_NAMES.get(c, "?")
        print(c, name, results["per_class_support"][c], results["per_class_accuracy"][c])

    with open(Path(run_dir) / "evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
