import numpy as np
import torch
from omegaconf import OmegaConf

from lso.models import MLPVariance, RBFVariance, build_vae, rbf_centers_and_bandwidths
from lso.training import fit_variance, train_vae


def test_rbf_bandwidth_formula():
    rng = np.random.default_rng(0)
    z = np.concatenate([rng.normal(-3, 0.5, (100, 2)), rng.normal(3, 0.2, (100, 2))]).astype(np.float32)
    c, lam, assign = rbf_centers_and_bandwidths(z, 2, a=2.0, seed=0)
    for k in range(2):
        m = np.linalg.norm(z[assign == k] - c[k], axis=1).mean()
        assert np.isclose(lam[k], 0.5 * (2.0 * m) ** -2, rtol=1e-5)


def test_rbf_variance_grows_to_one_over_zeta_far_from_data():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(300, 2)).astype(np.float32)
    net = RBFVariance.from_embeddings(z, out_dim=5, n_centers=8, a=2.0, zeta=1e-3)
    near = net.variance(torch.zeros(1, 2))
    far = net.variance(torch.full((1, 2), 50.0))
    assert torch.all(near < far)
    assert torch.allclose(far, torch.full_like(far, 1e3), rtol=1e-4)
    assert torch.all(net.precision(torch.randn(10, 2)) > 0)


def test_projected_rbf_weights_stay_nonnegative():
    z = np.random.default_rng(0).normal(size=(100, 2)).astype(np.float32)
    net = RBFVariance.from_embeddings(z, 3, 4, parametrization="projected")
    with torch.no_grad():
        net.w.sub_(10.0)
    net.project_()
    assert (net.W >= 0).all()


def _cfg():
    return OmegaConf.create({
        "model": {"arch": "mlp", "latent_dim": 2, "encoder_hidden": [16, 8], "decoder_hidden": [8, 16],
                  "activation": "tanh", "min_encoder_std": 1e-4, "conv": {"channels": [8, 8], "hidden": 32}},
        "vae": {"epochs": 3, "batch_size": 32, "lr": 1e-3, "weight_decay": 0.0, "decoder_variance": 0.01,
                "learn_decoder_variance": False, "recon_reduction": "sum", "kl_warmup_epochs": 0,
                "early_stopping_patience": 0, "n_eval_samples": 1},
        "variance": {"latent": "mean", "loss": "nll", "min_var": 1e-6,
                     "mlp": {"hidden": [8, 16], "epochs": 3, "lr": 1e-3, "batch_size": 32, "patience": 0},
                     "rbf": {"epochs": 3, "lr": 1e-2, "batch_size": 32, "patience": 0}},
    })


def test_vae_and_variance_training_run():
    cfg = _cfg()
    x = torch.rand(96, 36)
    vae = build_vae(cfg.model, cfg.vae, (1, 6, 6))
    hist = train_vae(vae, x[:64], x[64:], cfg.vae, "cpu")
    assert len(hist) == 3 and np.isfinite(hist[-1]["val_loss"])
    z = vae.encode(x)[0].detach().numpy()
    for net in (MLPVariance(2, 36, (8, 16)), RBFVariance.from_embeddings(z, 36, 4)):
        h = fit_variance(net, vae, x[:64], x[64:], cfg.variance.rbf if isinstance(net, RBFVariance)
                         else cfg.variance.mlp, cfg.variance, "cpu")
        assert np.isfinite(h[-1]["val_nll_per_pixel"])


def test_conv_vae_shapes():
    cfg = _cfg()
    cfg.model.arch = "conv"
    vae = build_vae(cfg.model, cfg.vae, (3, 8, 8))
    x = torch.rand(4, 3 * 64)
    out = vae.loss(x)
    assert torch.isfinite(out["loss"])
    assert vae.decode(torch.randn(4, 2)).shape == (4, 192)
