import numpy as np
import torch
from torch.utils.data import Dataset


def get_class_ids(gt):
    # sorted class ids present, used to remap labels to 0..n_classes-1 for
    # cross entropy -- same class_ids list has to be passed to train/val/test
    # so they agree on the mapping
    return sorted(int(c) for c in np.unique(gt) if c > 0)


class SpectraDataset(Dataset):
    def __init__(self, cube, gt, mask, class_ids):
        ys, xs = np.where(mask)
        self.spectra = cube[ys, xs].astype(np.float32)
        label_map = {c: i for i, c in enumerate(class_ids)}
        self.labels = np.array([label_map[int(c)] for c in gt[ys, xs]], dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        spectrum = torch.from_numpy(self.spectra[idx]).unsqueeze(0)  # (1, bands)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return spectrum, label


if __name__ == "__main__":
    import yaml

    from src.data.load import load_from_config
    from src.data.preprocess import apply_normalisation, fit_band_stats
    from src.data.split import (exclude_classes, find_single_tile_classes,
                                 find_valid_split)

    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    d = config["data"]

    cube, gt = load_from_config("config.yaml")
    excluded = find_single_tile_classes(gt, d["split_tile_size"])
    gt_used = exclude_classes(gt, excluded)
    train_mask, val_mask, test_mask, seed_used, _ = find_valid_split(
        gt_used,
        tile_size=d["split_tile_size"],
        train_frac=d["split_train_frac"],
        val_frac=d["split_val_frac"],
        test_frac=d["split_test_frac"],
        buffer=d["split_buffer"],
        seed_start=config["seed_list"][0],
    )

    mean, std = fit_band_stats(cube, train_mask)
    normed = apply_normalisation(cube, mean, std)

    class_ids = get_class_ids(gt_used)
    train_ds = SpectraDataset(normed, gt_used, train_mask, class_ids)
    val_ds = SpectraDataset(normed, gt_used, val_mask, class_ids)
    test_ds = SpectraDataset(normed, gt_used, test_mask, class_ids)

    print(len(class_ids), "classes:", class_ids)
    print("train", len(train_ds), "val", len(val_ds), "test", len(test_ds))
    spectrum, label = train_ds[0]
    print(spectrum.shape, label.item())
