from pathlib import Path

import numpy as np
import scipy.io as sio
import yaml


def _load_mat_array(path: Path) -> np.ndarray:
    mat = sio.loadmat(path)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    if len(keys) != 1:
        raise ValueError(f"expected exactly one data key in {path}, found {keys}")
    return mat[keys[0]]


def load_indian_pines(raw_dir, cube_file, gt_file):
    raw_dir = Path(raw_dir)
    cube = _load_mat_array(raw_dir / cube_file).astype(np.float32)
    gt = _load_mat_array(raw_dir / gt_file).astype(np.int64)
    if cube.shape[:2] != gt.shape:
        raise ValueError(f"cube spatial shape {cube.shape[:2]} != gt shape {gt.shape}")
    return cube, gt


def load_from_config(config_path="config.yaml"):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    paths = config["paths"]
    return load_indian_pines(paths["raw_dir"], paths["cube_file"], paths["gt_file"])


if __name__ == "__main__":
    cube, gt = load_from_config()
    n_labelled = int((gt > 0).sum())
    print(f"cube shape: {cube.shape}, dtype: {cube.dtype}")
    print(f"gt shape: {gt.shape}, classes: {sorted(int(c) for c in np.unique(gt))}")
    print(f"labelled pixels: {n_labelled} / {gt.size}")
