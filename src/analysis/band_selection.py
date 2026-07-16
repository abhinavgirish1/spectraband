import numpy as np
from sklearn.feature_selection import mutual_info_classif


def uniform_band_indices(n_bands, k):
    # k evenly spaced indices, not literally "every nth" since n_bands/k isn't
    # always an integer -- linspace still covers the full range for any k
    if k >= n_bands:
        return np.arange(n_bands)
    idx = np.unique(np.round(np.linspace(0, n_bands - 1, k)).astype(int))
    assert len(idx) == k
    return idx


def mutual_information_ranking(spectra, labels, seed=0):
    mi = mutual_info_classif(spectra, labels, discrete_features=False, random_state=seed)
    order = np.argsort(mi)[::-1]
    return order, mi


def mi_band_indices(spectra, labels, k, seed=0):
    order, _ = mutual_information_ranking(spectra, labels, seed=seed)
    return np.sort(order[:k])


def redundancy_penalized_ranking(spectra, labels, seed=0, redundancy_weight=1.0):
    # cheap mRMR: greedily pick the band with the best MI minus its mean
    # |correlation| with whatever's already selected, instead of plain MI rank.
    # uses correlation as the redundancy proxy instead of pairwise MI since
    # 200x200 MI estimates would be too slow to be worth it here.
    n_bands = spectra.shape[1]
    mi = mutual_info_classif(spectra, labels, discrete_features=False, random_state=seed)
    corr = np.corrcoef(spectra, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    abs_corr = np.abs(corr)

    selected = [int(np.argmax(mi))]
    remaining_mask = np.ones(n_bands, dtype=bool)
    remaining_mask[selected[0]] = False

    for _ in range(n_bands - 1):
        redundancy = abs_corr[:, selected].mean(axis=1)
        score = mi - redundancy_weight * redundancy
        score[~remaining_mask] = -np.inf
        next_band = int(np.argmax(score))
        selected.append(next_band)
        remaining_mask[next_band] = False

    return np.array(selected)


def mrmr_band_indices(spectra, labels, k, seed=0, redundancy_weight=1.0):
    order = redundancy_penalized_ranking(spectra, labels, seed=seed, redundancy_weight=redundancy_weight)
    return np.sort(order[:k])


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
    train_spectra = normed[train_mask]
    train_labels = gt_used[train_mask]

    n_bands = cube.shape[2]
    order, mi = mutual_information_ranking(train_spectra, train_labels, seed=config["seed_list"][0])

    print("top 10 bands:", order[:10].tolist())

    for k in [50, 20, 10]:
        mi_idx = set(mi_band_indices(train_spectra, train_labels, k, seed=config["seed_list"][0]).tolist())
        uni_idx = set(uniform_band_indices(n_bands, k).tolist())
        print(f"k={k} overlap: {len(mi_idx & uni_idx)}/{k}")
