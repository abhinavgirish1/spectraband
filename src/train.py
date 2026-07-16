import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import SpectraDataset, get_class_ids
from src.data.load import load_from_config
from src.data.preprocess import apply_normalisation, fit_band_stats
from src.data.split import (exclude_classes, find_single_tile_classes,
                             find_valid_split)
from src.models.cnn1d import CNN1D


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_datasets(config, split_seed, band_indices=None):
    d = config["data"]
    cube, gt = load_from_config("config.yaml")
    excluded = find_single_tile_classes(gt, d["split_tile_size"])
    gt_used = exclude_classes(gt, excluded)
    train_mask, val_mask, test_mask, seed_used, n_tries = find_valid_split(
        gt_used,
        tile_size=d["split_tile_size"],
        train_frac=d["split_train_frac"],
        val_frac=d["split_val_frac"],
        test_frac=d["split_test_frac"],
        buffer=d["split_buffer"],
        seed_start=split_seed,
    )
    if band_indices is not None:
        cube = cube[:, :, band_indices]
    mean, std = fit_band_stats(cube, train_mask)
    normed = apply_normalisation(cube, mean, std)
    class_ids = get_class_ids(gt_used)
    train_ds = SpectraDataset(normed, gt_used, train_mask, class_ids)
    val_ds = SpectraDataset(normed, gt_used, val_mask, class_ids)
    test_ds = SpectraDataset(normed, gt_used, test_mask, class_ids)
    split_info = {"excluded_classes": excluded, "split_seed_used": seed_used, "split_attempts": n_tries}
    return train_ds, val_ds, test_ds, class_ids, split_info


def compute_accuracy(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


def train_one_run(config, seed, run_dir, band_indices=None, verbose=True):
    set_seed(seed)
    device = get_device()

    train_ds, val_ds, test_ds, class_ids, split_info = build_datasets(config, seed, band_indices)

    t = config["train"]
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True)
    eval_train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=t["batch_size"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=t["batch_size"], shuffle=False)

    model = CNN1D(n_classes=len(class_ids), in_channels=config["model"]["in_channels"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_epoch = -1
    best_state = None

    # test_acc gets logged every epoch just to plot the overfitting curve later,
    # it never decides the checkpoint -- val_acc does that
    history = []
    for epoch in range(t["epochs"]):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
        train_loss = running_loss / len(train_ds)
        train_acc = compute_accuracy(model, eval_train_loader, device)
        val_acc = compute_accuracy(model, val_loader, device)
        test_acc = compute_accuracy(model, test_loader, device)
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "train_acc": train_acc, "val_acc": val_acc, "test_acc": test_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if verbose and (epoch % 10 == 0 or epoch == t["epochs"] - 1):
            print(f"epoch {epoch + 1}/{t['epochs']}  loss {train_loss:.4f}  "
                  f"train_acc {train_acc:.4f}  val_acc {val_acc:.4f}  test_acc {test_acc:.4f}")

    model.load_state_dict(best_state)
    final_test_acc = compute_accuracy(model, test_loader, device)

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "model.pt")
    with open(run_dir / "config_snapshot.yaml", "w") as f:
        yaml.safe_dump(config, f)

    metrics = {
        "seed": seed,
        "n_classes": len(class_ids),
        "class_ids": class_ids,
        "n_bands": len(band_indices) if band_indices is not None else 200,
        "band_indices": None if band_indices is None else list(map(int, band_indices)),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
        **split_info,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "final_test_acc": final_test_acc,
        "history": history,
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    seed = config["seed_list"][0]
    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(config["paths"]["runs_dir"]) / run_id

    metrics = train_one_run(config, seed, run_dir)
    print(f"best epoch: {metrics['best_epoch'] + 1} (val_acc {metrics['best_val_acc']:.4f})")
    print(f"final test acc (best-val checkpoint): {metrics['final_test_acc']:.4f}")
    print(f"run saved to {run_dir}")
