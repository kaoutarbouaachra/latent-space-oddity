"""Step 1 - download the dataset, check it, build the splits of a configuration and plot samples.

Usage: python scripts/prepare_data.py --config configs/mednist/C.yaml
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from lso.data import build_data, load_raw  # noqa: E402
from lso.experiments.common import pixel_diagnostic  # noqa: E402
from lso.utils import experiment_dir, load_json, parse_cli, save_json  # noqa: E402
from lso.viz import plots  # noqa: E402

if __name__ == "__main__":
    cfg = parse_cli("Prepare data and splits")
    extra = dict(cfg.dataset.get("synthetic", {})) if cfg.dataset.name == "synthetic" else {}
    raw = load_raw(cfg.dataset.name, cfg.dataset.root, cfg.dataset.get("download", True), **extra)
    print("dataset report:", raw.report)
    exp = experiment_dir(cfg)
    data = build_data(cfg, exp, raw=raw)
    print(f"classes {data.class_names} | image shape {data.image_shape} | D = {data.D}")
    print(f"train {len(data.y_train)} | val {len(data.y_val)} | test {len(data.y_test)}")
    print("split report:", load_json(exp / "data_report.json")["split"])
    if not (exp / "figures" / "samples.png").exists():
        idx = np.concatenate([np.flatnonzero(data.y_train == k)[:6] for k in range(data.n_classes)])
        x = data.x_train[idx].numpy()
        plots.plot_reconstructions(x, x, data.image_shape, exp / "figures" / "samples", n=len(idx))
    print(f"splits in {exp / 'splits.json'}")
    # difficulty of the configuration, measured on the train set only (no VAE, no test image)
    if (exp / "pixel_diagnostic.json").exists():
        diag = load_json(exp / "pixel_diagnostic.json")
    else:
        diag = pixel_diagnostic(data, cfg.clustering, seed=cfg.data.split_seed)
        save_json(diag, exp / "pixel_diagnostic.json")
    print(f"pixel-space k-means on train subsets: ARI {diag['pixel_kmeans_ari_mean']:.3f} "
          f"± {diag['pixel_kmeans_ari_std']:.3f} | contingency (classes x clusters) {diag['contingency_subset0']}")
