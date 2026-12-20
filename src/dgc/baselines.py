"""Optional classical backends and the random contraction control."""

from __future__ import annotations

from threading import Lock
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Data

from ._models.gumbel import GreedyForestProjection, STE
from .api import Coarsening, _adjacency, _model_ratio, _result, _target

CONTRACTION_METHODS = (
    "heavy_edge", "algebraic_JC", "affinity_GS", "variation_edges",
    "variation_neighborhoods",
)
BASELINES = ("random", *CONTRACTION_METHODS, "kron")
_UPSTREAM_LOCK = Lock()


class _LegacyAPI:
    """Provide removed aliases to the legacy dependency, not to other modules."""

    def __init__(self, module, **aliases):
        self.module = module
        self.aliases = aliases

    def __getattr__(self, name):
        return self.aliases[name] if name in self.aliases else getattr(self.module, name)


def _zero_sparse_diagonal(matrix):
    result = matrix.tocsr(copy=True)
    result.setdiag(0)
    result.eliminate_zeros()
    return result


def coarsen_baseline(
    graph: Data, *, method: str, ratio: float, seed: int = 0, k: int = 10,
) -> Coarsening:
    """Coarsen a prepared graph and report requested and achieved sizes.

    Random ranks edges with independent uniform scores. Five contraction
    methods call Loukas's implementation. Kron calls PyGSP on a uniformly
    sampled set of retained vertices and does not return an assignment.
    """
    if method not in BASELINES or k < 1:
        raise ValueError(f"Expected one of {BASELINES} and a positive k.")
    n = graph.num_nodes
    target = _target(n, ratio)
    adjacency = _adjacency(graph, torch.device("cpu"))
    if method == "random":
        edges = STE.unique_undirected_edge_index(graph.edge_index.cpu(), n)
        rng = torch.Generator().manual_seed(seed)
        scores = torch.rand(edges.shape[1], generator=rng)
        assignment, _ = GreedyForestProjection.apply(
            scores, _model_ratio(n, ratio, target), edges, torch.zeros(n, dtype=torch.long)
        )
        return _result(adjacency, assignment, target)

    try:
        import pygsp
        import scipy
        from pygsp.reduction import kron_reduction
    except ImportError as exc:
        raise ImportError('Install the classical extra: pip install ".[baselines]"') from exc

    fine = pygsp.graphs.Graph(scipy.sparse.csr_matrix(adjacency.numpy().astype(np.float64)))
    if method == "kron":
        kept = np.sort(np.random.default_rng(seed).choice(n, target, replace=False))
        coarse_laplacian = fine.L if target == n else kron_reduction(fine.L, kept)
        return Coarsening(
            torch.from_numpy(coarse_laplacian.toarray()), target,
            retained_nodes=torch.from_numpy(kept),
        )
    if n == target:
        return _result(adjacency, torch.eye(n), target)

    try:
        from graph_coarsening import coarsening_utils, graph_utils
    except ImportError as exc:
        raise ImportError('Install Loukas with: pip install ".[baselines]"') from exc

    # Use the fine Laplacian eigenvectors for the local variation methods.
    # Each backend call receives its own arrays: the reference code mutates lk.
    evals, evecs = np.linalg.eigh(fine.L.toarray())
    subspace = min(k, n - 1)
    requested = np.nextafter(1 - target / n, 1.0)
    np_compat = _LegacyAPI(np, int=int, float=float, bool=bool, Inf=np.inf)
    with _UPSTREAM_LOCK:
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            with patch.object(coarsening_utils, "np", np_compat), patch.object(
                graph_utils, "zero_diag", _zero_sparse_diagonal,
            ):
                matrix, _, _, _ = coarsening_utils.coarsen(
                    fine, K=subspace, r=requested, max_levels=500,
                    method=method, algorithm="greedy",
                    Uk=evecs[:, :subspace], lk=evals[:subspace],
                )
        finally:
            np.random.set_state(state)

    assignment = torch.from_numpy((matrix.T.toarray() != 0).astype(np.float32))
    if not torch.all(assignment.sum(1) == 1) or torch.any(assignment.sum(0) == 0):
        raise ValueError(f"{method} returned an invalid partition.")
    return _result(adjacency, assignment, target)
