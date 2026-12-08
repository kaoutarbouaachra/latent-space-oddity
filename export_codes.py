"""Export latent codes and class labels for MedNIST configurations A and C."""

import numpy as np
import torch

from lso.utils import load_config
from lso.experiments.common import setup, load_models, embeddings, batched


for name in ["A", "C"]:
    path = f"configs/mednist/{name}.yaml"
    cfg = load_config(path)
    cfg.config_path = path

    ctx = setup(cfg, "export_codes")
    vae, _ = load_models(ctx)

    Z = embeddings(ctx, vae)
    labels = {
        s: ctx.data.split(s)[1]
        for s in ("train", "val", "test")
    }

    x_test = torch.as_tensor(ctx.data.split("test")[0])
    mu = torch.as_tensor(
        batched(
            vae.decode,
            torch.as_tensor(np.asarray(Z["test"])),
            ctx.device,
        )
    )

    mse = float(((x_test - mu) ** 2).mean())

    out = ctx.res("codes.npz")

    np.savez(
        out,
        z_train=np.asarray(Z["train"]),
        z_val=np.asarray(Z["val"]),
        z_test=np.asarray(Z["test"]),
        y_train=np.asarray(labels["train"]),
        y_val=np.asarray(labels["val"]),
        y_test=np.asarray(labels["test"]),
        classes=np.array(ctx.data.class_names),
    )

    print(name, "->", out, "| test MSE =", round(mse, 6))