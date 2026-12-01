"""Decoder ensembles (Syrota et al., 2024) and the statistics of M6."""
import numpy as np
import torch
from omegaconf import OmegaConf

from lso.experiments.common import ensemble_mc_lengths, stability_pairs
from lso.experiments.m6_stability import coefficient_of_variation, holm, seed_bootstrap, spearman_matrix
from lso.geometry import LatentManifold, build_manifolds, resample_polyline
from lso.models import EnsembleDecoder, build_vae
from lso.training import train_vae

from test_models import _cfg


def _ensemble(S=3, D=12, seed=0):
    torch.manual_seed(seed)
    members = [torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, D)) for _ in range(S)]
    return EnsembleDecoder(members)


def test_ensemble_metric_is_the_mean_of_the_member_metrics():
    ens = _ensemble()
    z = torch.randn(7, 2)
    G = LatentManifold("ensemble", 2, ens.stacked).metric_tensor(z)
    Gs = torch.stack([LatentManifold("m", 2, m).metric_tensor(z) for m in ens.members]).mean(0)
    assert torch.allclose(G, Gs, atol=1e-5)
    # E[J^T J] = J_mean^T J_mean + covariance of the Jacobians  >=  the metric of the mean decoder
    M = LatentManifold("pullback", 2, ens).metric_tensor(z)
    assert torch.linalg.eigvalsh(G - M).min() > -1e-6
    assert torch.allclose(ens(z), torch.stack([m(z) for m in ens.members]).mean(0))


def test_ensemble_vae_trains_one_decoder_per_batch_and_builds_the_metric():
    cfg = _cfg()
    cfg.model.n_decoders = 3
    vae = build_vae(cfg.model, cfg.vae, (1, 6, 6))
    assert isinstance(vae.decoder_mean, EnsembleDecoder) and vae.decoder_mean.size == 3
    x = torch.rand(40, 36)
    vae.train()
    vae.zero_grad(set_to_none=True)
    vae.loss(x)["loss"].backward()
    touched = [any(p.grad is not None for p in m.parameters()) for m in vae.decoder_mean.members]
    assert sum(touched) == 1                      # one member per mini-batch
    vae.decoder_sampling = "split"                # public code: the batch is shared out between decoders
    vae.zero_grad(set_to_none=True)
    vae.loss(x)["loss"].backward()
    assert all(any(p.grad is not None for p in m.parameters()) for m in vae.decoder_mean.members)
    vae.decoder_sampling = "one"
    hist = train_vae(vae, x[:32], x[32:], cfg.vae, "cpu")
    assert np.isfinite(hist[-1]["val_loss"])
    mans = build_manifolds(vae, {}, 2, names=["pullback", "ensemble"])
    z = torch.randn(5, 2)
    assert mans["ensemble"].embed(z).shape == (5, 3 * 36)
    assert torch.allclose(vae.decode(z), vae.decoder_mean(z))


def test_code_length_estimator_counts_the_disagreement_of_the_decoders():
    poly = [np.array([[-1.0, 0.0], [1.0, 0.5]])]
    same = EnsembleDecoder([_ensemble(1).members[0]] * 3)          # identical members: a true length
    true = LatentManifold("p", 2, same.members[0]).curve_length(
        torch.as_tensor(resample_polyline(poly[0], 4000), dtype=torch.float32)[None]).item()
    for n in (64, 1024):
        assert abs(ensemble_mc_lengths(same, poly, n, 0, "cpu")[0] - true) / true < 0.01
    ens = _ensemble(4)                                              # different members: grows with n
    L = [ensemble_mc_lengths(ens, poly, n, 0, "cpu")[0] for n in (64, 256, 1024)]
    assert L[0] < L[1] < L[2] and L[2] / L[0] > 8


def test_stability_pairs_are_fixed_balanced_and_distinct():
    y = np.repeat(np.arange(3), 40)
    p = stability_pairs(y, 50, seed=1)
    assert len(p) == 50 and np.all(p[:, 0] < p[:, 1]) and len({tuple(r) for r in p}) == 50
    assert (y[p[:, 0]] == y[p[:, 1]]).sum() == 25
    assert np.array_equal(p, stability_pairs(y, 50, seed=1))
    assert not np.array_equal(p, stability_pairs(y, 50, seed=2))


def test_m6_statistics():
    rng = np.random.default_rng(0)
    base = rng.uniform(1, 2, size=200)
    D_stable = base * (1 + 0.01 * rng.standard_normal((10, 200)))
    D_noisy = base * (1 + 0.20 * rng.standard_normal((10, 200)))
    assert abs(coefficient_of_variation(D_stable).mean() - 0.01) < 0.004
    assert abs(coefficient_of_variation(D_noisy).mean() - 0.20) < 0.04
    # a global change of scale of one seed only affects the raw CV
    D_scaled = D_stable.copy()
    D_scaled[0] *= 2
    assert coefficient_of_variation(D_scaled).mean() > 0.2
    assert coefficient_of_variation(D_scaled, normalise=True).mean() < 0.02
    diffs = seed_bootstrap(D_noisy, D_stable, paired=False, n_boot=300)
    assert np.percentile(diffs, 97.5) < 0                        # stable is more stable than noisy
    R = spearman_matrix(D_stable)
    assert R.shape == (10, 10) and R[~np.eye(10, dtype=bool)].min() > 0.9
    adj = holm([0.01, 0.04, np.nan, 0.03])
    assert np.allclose(adj[[0, 1, 3]], [0.03, 0.06, 0.06]) and np.isnan(adj[2])


def test_m6_runs_on_synthetic_seed_results(tmp_path):
    """End-to-end aggregation on fake M2 outputs of two configurations sharing their pairs."""
    from lso.experiments import run_m6

    y = np.repeat(np.arange(3), 30)
    pairs = stability_pairs(y, 40)
    same = y[pairs[:, 0]] == y[pairs[:, 1]]
    rng = np.random.default_rng(0)
    base = rng.uniform(1, 3, size=len(pairs))
    paths = []
    for name, metrics in (("std", {"euclidean": 0.3, "pullback": 0.05, "rbf": 0.3}),
                          ("ens", {"pullback": 0.05, "rbf": 0.3, "ensemble": 0.02, "ensemble_mc32": 0.01,
                                   "ensemble_mc256": 0.01})):
        cfg = OmegaConf.create({"name": name, "output_root": str(tmp_path), "dataset": {"name": "fake"},
                                "model": {"latent_dim": 2}})
        p = tmp_path / f"{name}.yaml"
        OmegaConf.save(cfg, p)
        paths.append(str(p))
        for seed in range(4):
            res = tmp_path / "fake" / name / f"d2_seed{seed}" / "results"
            res.mkdir(parents=True)
            out = {"pairs": pairs, "same_class": same, "subsets": np.arange(30)[None]}
            for m, s in metrics.items():
                scale = {"ensemble_mc32": 10.0, "ensemble_mc256": 80.0}.get(m, 1.0)
                out[f"dist_{m}"] = scale * base * (1 + s * rng.standard_normal(len(pairs)))
                if not m.startswith("ensemble_mc"):
                    out[f"labels_{m}"] = rng.integers(3, size=(1, 30))
            np.savez(res / "m2_pair_distances.npz", **out)
    summ = run_m6(paths, out_dir=tmp_path / "m6", n_boot=50)
    assert set(summ.geometry) >= {"std:rbf", "ens:ensemble", "ens:ensemble_mc256"}
    planned = __import__("pandas").read_csv(tmp_path / "m6" / "m6_planned.csv")
    first = planned.iloc[0]
    assert first.a == "std:rbf" and first.b == "ens:ensemble" and first.raw_mean_cv_b < first.raw_mean_cv_a
    diag = __import__("pandas").read_csv(tmp_path / "m6" / "m6_ensemble_diagnostics.csv")
    growth = diag[diag.quantity == "code estimator, 256 points / 32 points"]["median"].iloc[0]
    assert abs(growth - 8.0) < 0.5
    assert (tmp_path / "m6" / "m6_cv_boxes.png").exists()
