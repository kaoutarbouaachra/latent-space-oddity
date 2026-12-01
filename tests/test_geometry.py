import numpy as np
import torch

from lso.geometry import (GeodesicGraph, LatentManifold, jacobian, optimize_geodesics, resample_polyline,
                          straight_line, upsample_curves)

torch.manual_seed(0)


def linear_manifold(A):
    A = torch.as_tensor(A, dtype=torch.float32)
    return LatentManifold("linear", A.shape[1], mean_fn=lambda z: z @ A.T)


def test_jacobian_matches_linear_map():
    A = torch.randn(7, 2)
    z = torch.randn(5, 2)
    J = jacobian(lambda t: t @ A.T, z)
    assert J.shape == (5, 7, 2)
    assert torch.allclose(J, A.expand(5, -1, -1), atol=1e-6)


def test_metric_tensor_of_linear_decoder():
    A = torch.randn(10, 2)
    M = linear_manifold(A).metric_tensor(torch.randn(4, 2))
    assert torch.allclose(M, (A.T @ A).expand(4, -1, -1), atol=1e-4)


def test_metric_equals_sum_of_mean_and_std_terms():
    """Expected metric (Eq. 9): M = J_mu^T J_mu + J_sigma^T J_sigma."""
    W1, W2 = torch.randn(6, 2), torch.randn(6, 2)
    mean_fn = lambda z: torch.tanh(z @ W1.T)  # noqa: E731
    std_fn = lambda z: torch.nn.functional.softplus(z @ W2.T)  # noqa: E731
    man = LatentManifold("s", 2, mean_fn, std_fn)
    z = torch.randn(3, 2)
    Jm, Js = jacobian(mean_fn, z), jacobian(std_fn, z)
    M_ref = Jm.transpose(1, 2) @ Jm + Js.transpose(1, 2) @ Js
    assert torch.allclose(man.metric_tensor(z), M_ref, atol=1e-5)


def test_constant_shift_of_sigma_leaves_metric_unchanged():
    """The metric only sees variations of sigma: sigma + c gives the same geometry."""
    W1, W2 = torch.randn(6, 2), torch.randn(6, 2)
    mean_fn = lambda z: torch.tanh(z @ W1.T)  # noqa: E731
    std_fn = lambda z: torch.nn.functional.softplus(z @ W2.T)  # noqa: E731
    m1 = LatentManifold("a", 2, mean_fn, std_fn)
    m2 = LatentManifold("b", 2, mean_fn, lambda z: std_fn(z) + 3.0)
    z = torch.randn(8, 2)
    assert torch.allclose(m1.metric_tensor(z), m2.metric_tensor(z), atol=1e-5)
    c = straight_line(torch.randn(4, 2), torch.randn(4, 2), 15)
    assert torch.allclose(m1.curve_length(c), m2.curve_length(c), atol=1e-4)


def test_discrete_length_converges_to_metric_length():
    W = torch.randn(5, 2)
    man = LatentManifold("t", 2, lambda z: torch.sin(z @ W.T))
    z0, z1 = torch.tensor([[0.0, 0.0]]), torch.tensor([[1.0, 0.5]])
    fine = straight_line(z0, z1, 2001)
    L_disc = man.curve_length(fine).item()
    mid = 0.5 * (fine[0, 1:] + fine[0, :-1])
    M = man.metric_tensor(mid)
    v = (z1 - z0)[0]
    L_metric = (torch.sqrt(torch.einsum("i,bij,j->b", v, M, v)).mean() * 1.0).item()
    assert abs(L_disc - L_metric) / L_metric < 1e-3


def test_euclidean_geodesics_are_straight():
    man = LatentManifold("euclidean", 2)
    z0, z1 = torch.randn(3, 2), torch.randn(3, 2)
    res = optimize_geodesics(man, straight_line(z0, z1, 10))
    assert torch.allclose(res.lengths, (z1 - z0).norm(dim=1), atol=1e-5)


def test_optimizer_recovers_straight_line_for_linear_decoder():
    torch.manual_seed(0)
    A = torch.randn(8, 2)
    man = linear_manifold(A)
    z0, z1 = torch.tensor([[-1.0, 0.0]]), torch.tensor([[1.0, 0.5]])
    init = straight_line(z0, z1, 12)
    init[:, 1:-1] += 0.3 * torch.randn_like(init[:, 1:-1])
    res = optimize_geodesics(man, init, max_iter=2000, lr=5e-2, tol=1e-7, patience=100)
    true = (A @ (z1 - z0).T).norm().item()
    assert abs(res.lengths.item() - true) / true < 1e-2


def barrier_manifold():
    """Metric with a high-cost disc at the origin: geodesics must go around it."""
    def std_fn(z):
        return 30.0 * torch.exp(-((z ** 2).sum(-1, keepdim=True)) / 0.1).expand(-1, 4)
    return LatentManifold("barrier", 2, mean_fn=lambda z: z, std_fn=std_fn)


def test_graph_init_plus_optimisation_avoids_barrier():
    man = barrier_manifold()
    g = GeodesicGraph.grid(man, (-2, -2), (2, 2), resolution=41, connectivity=16)
    Z0, Z1 = np.array([[-1.5, 0.0]], np.float32), np.array([[1.5, 0.0]], np.float32)
    init, glen = g.initial_curves(Z0, Z1, 20)
    res = optimize_geodesics(man, init, max_iter=500, lr=1e-2)
    straight = man.curve_length(straight_line(torch.as_tensor(Z0), torch.as_tensor(Z1), 200)).item()
    assert res.lengths.item() < 0.5 * straight
    assert res.lengths.item() <= glen[0] * 1.01
    assert np.abs(res.curves[0, :, 1].numpy()).max() > 0.2      # leaves the x-axis


def test_grid_graph_approximates_euclidean_distance():
    man = LatentManifold("euclidean", 2)
    g = GeodesicGraph.grid(man, (-1, -1), (1, 1), resolution=65, connectivity=16)
    Z = np.random.default_rng(0).uniform(-0.8, 0.8, size=(30, 2)).astype(np.float32)
    D = g.point_distances(Z)
    E = np.linalg.norm(Z[:, None] - Z[None], axis=-1)
    iu = np.triu_indices(30, 1)
    ratio = D[iu] / E[iu]
    assert ratio.min() > 0.99 and np.median(ratio) < 1.03


def test_knn_graph_is_connected_and_consistent():
    man = LatentManifold("euclidean", 3)
    pts = np.random.default_rng(1).normal(size=(200, 3)).astype(np.float32)
    g = GeodesicGraph.knn(man, pts, k=5)
    D = g.point_distances(pts[:20])
    assert np.isfinite(D).all() and np.allclose(D, D.T)
    E = np.linalg.norm(pts[:20, None] - pts[None, :20], axis=-1)
    assert (D >= E - 1e-4).all()                                  # graph paths are never shorter


def test_upsampled_energy_does_not_tunnel_through_thin_walls():
    def std_fn(z):
        return 50.0 * torch.exp(-(z[:, :1] ** 2) / 1e-3).expand(-1, 3)
    man = LatentManifold("wall", 2, mean_fn=lambda z: z, std_fn=std_fn)
    coarse = straight_line(torch.tensor([[-1.0, 0.0]]), torch.tensor([[1.0, 0.0]]), 3)   # vertices skip x = 0.05
    coarse[:, 1, 0] = 0.3
    assert man.curve_length(coarse).item() < 2.1                                         # tunnels
    assert man.curve_length(upsample_curves(coarse, 64)).item() > 50.0                   # sees the wall


def test_resample_polyline_uniform():
    poly = np.array([[0, 0], [1, 0], [1, 3]], float)
    r = resample_polyline(poly, 5)
    steps = np.linalg.norm(np.diff(r, axis=0), axis=1)
    assert np.allclose(steps, 1.0)


def test_lbfgs_recovers_straight_line_and_reports_convergence():
    torch.manual_seed(0)
    A = torch.randn(8, 2)
    man = linear_manifold(A)
    z0, z1 = torch.tensor([[-1.0, 0.0]]), torch.tensor([[1.0, 0.5]])
    init = straight_line(z0, z1, 12)
    init[:, 1:-1] += 0.3 * torch.randn_like(init[:, 1:-1])
    res = optimize_geodesics(man, init, max_iter=500, optimizer="lbfgs", tol=1e-5, upsample=1)
    true = (A @ (z1 - z0).T).norm().item()
    assert abs(res.lengths.item() - true) / true < 1e-3
    assert bool(res.converged.all())


def test_unconverged_curves_are_reported():
    man = barrier_manifold()
    init = straight_line(torch.tensor([[-1.5, 0.0]]), torch.tensor([[1.5, 0.0]]), 20)
    init[:, 1:-1, 1] += 0.01                             # start almost on the straight line
    res = optimize_geodesics(man, init, max_iter=3, lr=1e-2, patience=20)
    assert not bool(res.converged.any())                 # 3 iterations cannot satisfy the criterion


def test_frechet_mean_refinement_constant_metric():
    """For a constant metric A^T A the Fréchet mean is the arithmetic mean."""
    from lso.geometry import refine_frechet_mean
    torch.manual_seed(1)
    man = linear_manifold(torch.randn(6, 2))
    members = torch.randn(15, 2)
    c, _ = refine_frechet_mean(man, torch.tensor([2.0, -2.0]), members, n_points=6, n_steps=300, lr=0.05,
                               geodesic_kwargs={"max_iter": 30, "upsample": 2})
    assert torch.allclose(c, members.mean(0), atol=0.03)


def test_long_graph_edges_are_subdivided():
    """A long k-NN / MST edge must not jump over a thin wall between two clusters."""
    def std_fn(z):
        return 50.0 * torch.exp(-(z[:, :1] ** 2) / 1e-3).expand(-1, 3)
    man = LatentManifold("wall", 2, mean_fn=lambda z: z, std_fn=std_fn)
    rng = np.random.default_rng(0)
    left = rng.normal([-1.0, 0.0], 0.05, size=(30, 2))
    right = rng.normal([1.0, 0.0], 0.05, size=(30, 2))
    g = GeodesicGraph.knn(man, np.concatenate([left, right]).astype(np.float32), k=5)
    D = g.point_distances(np.stack([left[0], right[0]]).astype(np.float32))
    assert D[0, 1] > 50.0                                # the wall (height ~50 in sigma) is paid
