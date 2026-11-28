import numpy as np
import pytest

from lso.clustering import euclidean_kmeans, graph_kmeans, kmedoids
from lso.data import RawImages, make_splits, make_synthetic, stratified_subsets
from lso.evaluation import clustering_accuracy, clustering_scores, f_measure, separation_stats
from lso.geometry import GeodesicGraph, LatentManifold


def test_splits_are_disjoint_balanced_and_deduplicated():
    raw = make_synthetic(n_per_class=120, size=8, seed=0)
    raw.images[5] = raw.images[6]                       # inject an exact duplicate
    splits, rep = make_splits(raw, ["hbar", "blob"], 50, 10, 40, seed=0)
    for a, b in [(splits.train, splits.val), (splits.train, splits.test), (splits.val, splits.test)]:
        assert not set(a) & set(b)
    assert len(splits.train) == 100 and len(splits.val) == 20 and len(splits.test) == 80
    assert not ({5, 6} <= set(np.concatenate([splits.train, splits.val, splits.test])))


def test_official_test_pool_is_respected():
    imgs = np.random.default_rng(0).integers(0, 255, size=(400, 1, 4, 4), dtype=np.uint8)
    labels = np.repeat([0, 1], 200)
    pool = np.array((["train"] * 150 + ["test"] * 50) * 2)
    raw = RawImages(imgs, labels, ["a", "b"], pool)
    s, _ = make_splits(raw, ["a", "b"], 100, 20, 40, seed=1)
    assert (raw.pool[s.test] == "test").all() and (raw.pool[s.train] == "train").all()
    assert (raw.pool[s.val] == "train").all()


def test_stratified_subsets():
    y = np.repeat([0, 1, 2], 1000)
    subs = stratified_subsets(y, 10, 100, seed=0)
    assert len(subs) == 10
    assert len(set(np.concatenate(subs))) == 3000
    for s in subs:
        assert np.all(np.bincount(y[s]) == 100)
    with pytest.raises(ValueError):
        stratified_subsets(y, 11, 100)


def test_scores_on_known_partitions():
    y = np.array([0, 0, 0, 1, 1, 1])
    perm = np.array([1, 1, 1, 0, 0, 0])
    s = clustering_scores(y, perm)
    assert all(np.isclose(v, 1.0) for v in s.values())
    bad = np.array([0, 1, 0, 1, 0, 1])
    assert clustering_accuracy(y, bad) < 1 and f_measure(y, bad) < 1


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]])
    Z = np.concatenate([c + 0.3 * rng.normal(size=(40, 2)) for c in centers]).astype(np.float32)
    return Z, np.repeat([0, 1, 2], 40)


def test_kmeans_variants_recover_blobs():
    Z, y = _blobs()
    assert clustering_scores(y, euclidean_kmeans(Z, 3).labels)["ari"] > 0.95
    D = np.linalg.norm(Z[:, None] - Z[None], axis=-1)
    assert clustering_scores(y, kmedoids(D, 3).labels)["ari"] > 0.95
    g = GeodesicGraph.grid(LatentManifold("euclidean", 2), Z.min(0) - 0.5, Z.max(0) + 0.5, 60)
    Dpp, Dpn = g.point_distances(Z, return_node_distances=True)
    res = graph_kmeans(Dpn, Dpp, g.nearest_node(Z), g.nodes, 3)
    assert clustering_scores(y, res.labels)["ari"] > 0.95


def test_separation_ratio():
    Z, y = _blobs()
    D = np.linalg.norm(Z[:, None] - Z[None], axis=-1)
    s = separation_stats(D, y)
    assert s["ratio_inter_intra"] > 3 and s["auc_inter_gt_intra"] > 0.99
