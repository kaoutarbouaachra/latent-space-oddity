"""Load YAML configurations and manage experiment directories."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

from omegaconf import DictConfig, OmegaConf


def load_config(
    path: str | Path,
    overrides: Optional[Iterable[str]] = None,
) -> DictConfig:

    path = Path(path)
    cfg = OmegaConf.load(path)
    base = cfg.pop("_base_", None)

    if base is not None:
        bases = [base] if isinstance(base, str) else list(base)
        merged = OmegaConf.create()

        for b in bases:
            merged = OmegaConf.merge(
                merged, load_config(path.parent / b)
            )

        cfg = OmegaConf.merge(merged, cfg)

    if overrides:
        cfg = OmegaConf.merge(
            cfg, OmegaConf.from_dotlist(list(overrides))
        )

    return cfg


def parse_cli(description: str) -> DictConfig:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", required=True, help="YAML experiment config"
    )
    parser.add_argument(
        "overrides", nargs="*", help="Configuration overrides"
    )

    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    cfg.config_path = str(args.config)

    return cfg


def experiment_dir(cfg: DictConfig) -> Path:
    return Path(cfg.output_root) / cfg.dataset.name / cfg.name


def run_dir(cfg: DictConfig) -> Path:
    return experiment_dir(cfg) / f"d{cfg.model.latent_dim}_seed{cfg.seed}"


def to_dict(cfg: DictConfig) -> dict:
    return OmegaConf.to_container(cfg, resolve=True)