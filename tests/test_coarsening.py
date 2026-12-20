import importlib.util

import networkx as nx
import pytest
import torch

from dgc import BASELINES, build_model, coarsen, coarsen_baseline, fit, prepare_graph
from dgc.api import _adjacency
from dgc.losses import eigen_loss


@pytest.fixture
def graph():
    torch.set_num_threads(1)
    return prepare_graph(nx.barabasi_albert_graph(30, 2, seed=10), pe_dim=3)


@pytest.mark.parametrize("mask", [False, True])
def test_training_and_inference(graph, mask):
    torch.manual_seed(3)
    model = build_model(
        pe_dim=3, use_forest_mask=mask, gat_hidden=4, gat_out=8,
        gat_layers=2, gat_heads=2, edge_mlp_hidden=(8,),
    )
    initial = [p.detach().clone() for p in model.parameters()]
    assert torch.isfinite(torch.tensor(fit(model, [graph], ratio=0.3, k=3, epochs=2))).all()
    assert any(not torch.equal(old, new) for old, new in zip(initial, model.parameters()))
    model.eval()
    det = coarsen(model, graph, ratio=0.3)
    sampled = coarsen(model, graph, ratio=0.3, candidates=3, k=3, seed=2)
    assert det.achieved_nodes == sampled.achieved_nodes == 21
    fine = nx.Graph(graph.edge_index.T.tolist())
    for result in (det, sampled):
        p = result.assignment
        assert torch.all((p == 0) | (p == 1))
        assert torch.all(p.sum(dim=1) == 1)
        assert torch.all(p.sum(dim=0) > 0)
        for cluster in p.T:
            assert nx.is_connected(fine.subgraph(cluster.nonzero().flatten().tolist()))
    adjacency = _adjacency(graph, torch.device("cpu"))
    assert eigen_loss("Lun", sampled.assignment, adjacency, 3) <= eigen_loss(
        "Lun", det.assignment, adjacency, 3
    )


@pytest.mark.parametrize("method", BASELINES)
def test_baselines(graph, method):
    if method != "random" and importlib.util.find_spec("graph_coarsening") is None:
        pytest.skip("Install .[baselines] to exercise the optional dependency")
    result = coarsen_baseline(graph, method=method, ratio=0.5, k=4)
    assert 0 < result.achieved_nodes < graph.num_nodes
    assert result.target_nodes == 15
    assert torch.isfinite(result.laplacian).all()
    torch.testing.assert_close(result.laplacian, result.laplacian.T)
    if method == "kron":
        assert result.assignment is None
        assert result.retained_nodes.unique().numel() == result.achieved_nodes == 15
        fine_adj = _adjacency(graph, torch.device("cpu")).double()
        laplacian = torch.diag(fine_adj.sum(1)) - fine_adj
        retained = result.retained_nodes
        eliminated = torch.arange(graph.num_nodes)[~torch.isin(torch.arange(graph.num_nodes), retained)]
        lr = laplacian[retained][:, eliminated]
        schur = laplacian[retained][:, retained] - lr @ torch.linalg.solve(
            laplacian[eliminated][:, eliminated], lr.T,
        )
        torch.testing.assert_close(result.laplacian, schur)
    else:
        assert result.assignment.shape == (graph.num_nodes, result.achieved_nodes)
        assert torch.all(result.assignment.sum(1) == 1)
        if method == "random":
            assert result.achieved_nodes == result.target_nodes


def test_rejects_disconnected_graph():
    with pytest.raises(ValueError, match="connected"):
        prepare_graph(nx.empty_graph(4))
