"""Small single-graph API around the batched benchmark models."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import networkx as nx
import torch
from torch import Tensor, nn
from torch_geometric.data import Batch, Data

from . import losses
from ._models import forest_mask, gumbel
from .preprocess import nx_to_torch_data


@dataclass(frozen=True)
class Coarsening:
    """Coarse Laplacian and fine-to-coarse mapping, on CPU.

    For contractions, assignment is binary with shape (n, n_coarse). For
    Kron reduction, assignment is None and retained_nodes gives original
    integer node indices in the order of the coarse Laplacian.
    """

    laplacian: Tensor
    target_nodes: int
    assignment: Tensor | None = None
    retained_nodes: Tensor | None = None

    @property
    def achieved_nodes(self) -> int:
        return self.laplacian.shape[0]


def prepare_graph(graph: nx.Graph, *, pe_dim: int = 10) -> Data:
    """Build LDP and Laplacian PE for a simple connected NetworkX graph.

    Treat edges as unweighted and ignore user attributes. The output node
    order is list(graph.nodes()), including for noninteger labels.
    """
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Expected a simple undirected graph.")
    clean = nx.Graph()
    clean.add_nodes_from(graph)
    clean.add_edges_from((u, v) for u, v in graph.edges if u != v)
    if clean.number_of_nodes() < 2 or not nx.is_connected(clean):
        raise ValueError("Expected a connected graph with at least two nodes.")
    return nx_to_torch_data(clean, k_eigvecs=pe_dim)


def build_model(*, pe_dim: int = 10, use_forest_mask: bool = False, **overrides) -> nn.Module:
    """Create the benchmark architecture, without pretrained weights.

    Override benchmark constructor arguments for smaller demos or new graphs.
    Use the same pe_dim in prepare_graph and build_model.
    """
    model_type = forest_mask.STE if use_forest_mask else gumbel.STE
    config = dict(
        use_positional_encoding=pe_dim > 0, pos_enc_dim=pe_dim,
        pre_hidden_dims=(16, 64, 128), pre_use_layernorm=True,
        gat_hidden=64, gat_out=64, gat_layers=5, gat_heads=4,
        edge_aggr="symmetric", edge_mlp_hidden=(64, 32, 16), edge_use_layernorm=True,
    )
    if use_forest_mask:
        config["gumbel_noise_scale"] = 1.0
    else:
        config.update(edge_score_norm="zscore", projection_tau=10.0)
    return model_type(**(config | overrides))


def _target(n: int, ratio: float) -> int:
    if not 0 <= ratio < 1:
        raise ValueError("ratio must lie in [0, 1).")
    merges = math.ceil(n * ratio - 4 * math.ulp(n * ratio))
    return max(1, n - merges)


def _model_ratio(n: int, ratio: float, target: int) -> float:
    # The benchmark uses a float32 ratio internally. Avoid a rounding error
    # at integer boundaries without changing the selected number of merges.
    r32 = float(torch.tensor(ratio, dtype=torch.float32))
    actual = max(1, n - math.ceil(n * r32))
    return ratio if actual == target else (n - target - 0.5) / n


def _adjacency(data: Data, device: torch.device) -> Tensor:
    edges = data.edge_index.to(device)
    adjacency = torch.zeros((data.num_nodes, data.num_nodes), device=device)
    adjacency[edges[0], edges[1]] = 1
    adjacency[edges[1], edges[0]] = 1
    adjacency.fill_diagonal_(0)
    return adjacency


def _result(adjacency: Tensor, assignment: Tensor, target: int) -> Coarsening:
    laplacian = torch.diag(adjacency.sum(dim=1)) - adjacency
    return Coarsening(
        (assignment.T @ laplacian @ assignment).cpu(), target, assignment.cpu()
    )


def fit(
    model: nn.Module, graphs: Sequence[Data], *, ratio: float, epochs: int = 10,
    k: int = 10, lr: float = 1e-4,
) -> list[float]:
    """Train in place using the unnormalized quadratic loss, one graph per step.

    Returns mean training loss per epoch. This is a standalone training loop,
    not the benchmark's split, validation, or checkpoint selection pipeline.
    """
    if not graphs or epochs < 1 or k < 1:
        raise ValueError("Expected nonempty graphs, positive epochs and positive k.")
    device = next(model.parameters()).device
    batches = [Batch.from_data_list([data]).to(device) for data in graphs]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    history = []
    for epoch in range(epochs):
        values = []
        if epoch > 0 and epoch % 5 == 0 and isinstance(model, gumbel.STE):
            model.set_projection_tau(0.95 * model.get_projection_tau())
        for batch in batches:
            n = batch.num_nodes
            optimizer.zero_grad(set_to_none=True)
            assignment, _ = model(batch, ratio=_model_ratio(n, ratio, _target(n, ratio)))
            loss = losses.quadratic_loss("Lun", assignment, _adjacency(batch, device), k)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            values.append(loss.detach().item())
        history.append(sum(values) / len(values))
    return history


@torch.no_grad()
def coarsen(
    model: nn.Module, graph: Data, *, ratio: float, candidates: int = 0,
    epsilon: float = 1.0, k: int = 10,
    objective: str | Callable[[Tensor, Tensor], Tensor] = "eigenerror",
    seed: int | None = None,
) -> Coarsening:
    """Return the deterministic forest or select from it plus K perturbed forests.

    K=0 never evaluates the objective. Otherwise, minimize eigenerror,
    quadratic loss, or a callable taking (assignment, fine_adjacency).
    """
    if candidates < 0 or not math.isfinite(epsilon) or epsilon < 0 or k < 1:
        raise ValueError("Expected nonnegative candidates and epsilon and positive k.")
    device = next(model.parameters()).device
    batch = Batch.from_data_list([graph]).to(device)
    n = batch.num_nodes
    target = _target(n, ratio)
    if candidates and objective == "eigenerror" and target <= k:
        raise ValueError("Eigenerror at k requires more than k coarse nodes.")
    if not callable(objective) and objective not in {"eigenerror", "quadratic"}:
        raise ValueError("Unknown selection objective.")
    if model.training:
        raise ValueError("Call model.eval() before inference.")

    adjacency = _adjacency(batch, device)
    actual_ratio = _model_ratio(n, ratio, target)
    if candidates == 0:
        assignment, _ = model(batch, ratio=actual_ratio)
        return _result(adjacency, assignment, target)

    # Use the same score path as deterministic inference, once for all draws.
    x = model.gat(model.node_pre(model._augment_node_features(batch)), batch.edge_index)
    edges = model.unique_undirected_edge_index(batch.edge_index, n)
    embeddings = model.node_to_edge_symmetric(x, edges)
    edge_batch = model._edge_batch_from_nodes(edges, batch.batch)
    scores = model._normalize_edge_scores(model.edge_mlp(embeddings).squeeze(-1), edge_batch)
    projection = forest_mask.GreedyForestProjection if isinstance(model, forest_mask.STE) else gumbel.GreedyForestProjection
    loss_fn = losses.eigen_loss if objective == "eigenerror" else losses.quadratic_loss
    rng = None if seed is None else torch.Generator().manual_seed(seed)

    result = None
    best = math.inf
    for i in range(candidates + 1):
        candidate_scores = scores
        if i:
            uniform = torch.rand(scores.shape, generator=rng).to(scores).clamp_(1e-10, 1 - 1e-7)
            candidate_scores = scores - epsilon * (-uniform.log()).log()
        assignment, _ = projection.apply(candidate_scores, actual_ratio, edges, batch.batch, edge_batch)
        value = objective(assignment, adjacency) if callable(objective) else loss_fn("Lun", assignment, adjacency, k)
        error = float(value)
        if math.isfinite(error) and error < best:
            best, result = error, assignment
    if result is None:
        raise ValueError("No finite candidate objective.")
    return _result(adjacency, result, target)
