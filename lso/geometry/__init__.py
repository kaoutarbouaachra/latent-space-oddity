"""Latent metrics, geodesic optimization and graph-based distances."""

from .geodesics import (
    GeodesicResult,
    optimize_geodesics,
    refine_frechet_mean,
    resample_by_lengths,
    resample_polyline,
    straight_line,
    upsample_curves,
)
from .graph import GeodesicGraph, build_graph, latent_bounds
from .manifold import LatentManifold, build_manifolds, jacobian

__all__ = [
    "LatentManifold",
    "build_manifolds",
    "jacobian",
    "GeodesicResult",
    "optimize_geodesics",
    "refine_frechet_mean",
    "straight_line",
    "resample_polyline",
    "resample_by_lengths",
    "upsample_curves",
    "GeodesicGraph",
    "build_graph",
    "latent_bounds",
]