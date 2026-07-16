import numpy as np
import yaml
from scipy.ndimage import binary_dilation

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)

TRAIN, VAL, TEST = 0, 1, 2


def _tile_ids(shape, tile_size):
    h, w = shape
    y_tile = np.arange(h)[:, None] // tile_size
    x_tile = np.arange(w)[None, :] // tile_size
    return np.broadcast_to(y_tile * 10_000 + x_tile, shape)


def _tile_category_map(shape, tile_size, train_frac, val_frac, seed):
    h, w = shape
    n_tiles_h = int(np.ceil(h / tile_size))
    n_tiles_w = int(np.ceil(w / tile_size))
    rng = np.random.RandomState(seed)
    r = rng.random((n_tiles_h, n_tiles_w))
    tile_codes = np.where(r < train_frac, TRAIN, np.where(r < train_frac + val_frac, VAL, TEST))
    code_map = np.repeat(np.repeat(tile_codes, tile_size, axis=0), tile_size, axis=1)
    return code_map[:h, :w]


def find_single_tile_classes(gt, tile_size):
    # classes whose pixels all fall in one tile can never get split coverage,
    # no matter how the tiles get assigned to train/val/test
    tile_id = _tile_ids(gt.shape, tile_size)
    single_tile = []
    for c in range(1, int(gt.max()) + 1):
        tiles = np.unique(tile_id[gt == c])
        if len(tiles) <= 1 and (gt == c).any():
            single_tile.append(c)
    return single_tile


def exclude_classes(gt, class_ids):
    gt_filtered = gt.copy()
    for c in class_ids:
        gt_filtered[gt_filtered == c] = 0
    return gt_filtered


def disjoint_split(gt, tile_size=15, train_frac=0.6, val_frac=0.1, test_frac=0.3, buffer=1, seed=0):
    # assign whole tiles to train/val/test, then erode: val loses pixels near
    # test, train loses pixels near val or test. test itself is never eroded.
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-9
    labelled = gt > 0
    codes = _tile_category_map(gt.shape, tile_size, train_frac, val_frac, seed)

    test_mask = labelled & (codes == TEST)
    val_raw = labelled & (codes == VAL)
    train_raw = labelled & (codes == TRAIN)

    dilated_test = binary_dilation(test_mask, structure=EIGHT_CONNECTED, iterations=buffer)
    val_mask = val_raw & ~dilated_test

    protected = binary_dilation(val_mask | test_mask, structure=EIGHT_CONNECTED, iterations=buffer)
    train_mask = train_raw & ~protected

    return train_mask, val_mask, test_mask


def verify_disjoint(mask_a, mask_b):
    dilated_a = binary_dilation(mask_a, structure=EIGHT_CONNECTED, iterations=1)
    violations = dilated_a & mask_b
    return not violations.any(), int(violations.sum())


def verify_three_way_disjoint(train_mask, val_mask, test_mask):
    results = {}
    for name, (a, b) in {
        "train-val": (train_mask, val_mask),
        "train-test": (train_mask, test_mask),
        "val-test": (val_mask, test_mask),
    }.items():
        ok, n = verify_disjoint(a, b)
        results[name] = (ok, n)
    return all(ok for ok, _ in results.values()), results


def per_class_counts(gt, mask):
    return {c: int((gt[mask] == c).sum()) for c in range(1, int(gt.max()) + 1)}


def find_valid_split(gt, tile_size=15, train_frac=0.6, val_frac=0.1, test_frac=0.3,
                      buffer=1, seed_start=0, max_tries=500, min_val_pixels=300):
    # keep redrawing the tile assignment (same tile_size/buffer) until every
    # class has both train and test pixels. val just needs enough pixels total,
    # it doesn't need per-class coverage since it's only used for checkpointing
    classes = [c for c in range(1, int(gt.max()) + 1) if (gt == c).any()]

    for attempt in range(max_tries):
        seed = seed_start + attempt
        train_mask, val_mask, test_mask = disjoint_split(
            gt, tile_size, train_frac, val_frac, test_frac, buffer, seed
        )
        ok, _ = verify_three_way_disjoint(train_mask, val_mask, test_mask)
        if not ok:
            continue
        if val_mask.sum() < min_val_pixels:
            continue
        train_counts = per_class_counts(gt, train_mask)
        test_counts = per_class_counts(gt, test_mask)
        if all(train_counts[c] > 0 and test_counts[c] > 0 for c in classes):
            return train_mask, val_mask, test_mask, seed, attempt

    raise RuntimeError(f"no valid split covering all of {classes} found in {max_tries} tries")


if __name__ == "__main__":
    from src.data.load import load_from_config

    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    d = config["data"]

    cube, gt = load_from_config("config.yaml")

    excluded = find_single_tile_classes(gt, d["split_tile_size"])
    print(f"excluded (single-tile, unsplittable) classes: {excluded}")
    gt_used = exclude_classes(gt, excluded)

    train_mask, val_mask, test_mask, seed_used, n_tries = find_valid_split(
        gt_used,
        tile_size=d["split_tile_size"],
        train_frac=d["split_train_frac"],
        val_frac=d["split_val_frac"],
        test_frac=d["split_test_frac"],
        buffer=d["split_buffer"],
        seed_start=config["seed_list"][0],
    )

    ok, results = verify_three_way_disjoint(train_mask, val_mask, test_mask)
    print("pairwise disjoint:", ok, results)
    print(f"seed used: {seed_used}, took {n_tries} tries")
    print(f"train {train_mask.sum()}, val {val_mask.sum()}, test {test_mask.sum()}")

    train_counts = per_class_counts(gt_used, train_mask)
    val_counts = per_class_counts(gt_used, val_mask)
    test_counts = per_class_counts(gt_used, test_mask)
    for c in range(1, int(gt.max()) + 1):
        if c in excluded:
            print(c, "excluded")
        else:
            print(c, train_counts[c], val_counts[c], test_counts[c])
