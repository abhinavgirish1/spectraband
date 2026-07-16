import numpy as np


def fit_band_stats(cube, train_mask):
    # only fit on train pixels, never val/test
    train_pixels = cube[train_mask]
    mean = train_pixels.mean(axis=0)
    std = train_pixels.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def apply_normalisation(cube, mean, std):
    return (cube - mean) / std


if __name__ == "__main__":
    import yaml

    from src.data.load import load_from_config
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

    # train should be ~0 mean / ~1 std, val and test will drift a bit since
    # the stats were only fit on train
    print("train", normed[train_mask].mean(), normed[train_mask].std())
    print("val", normed[val_mask].mean(), normed[val_mask].std())
    print("test", normed[test_mask].mean(), normed[test_mask].std())
