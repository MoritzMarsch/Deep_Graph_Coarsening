import networkx as nx
import torch
from torch_geometric.utils import from_networkx

from . import losses as loss_functions


def _compute_ldp_features(
    graph: nx.Graph,
    nodes: list,
) -> torch.Tensor:
    deg = dict(graph.degree())
    x_list = []

    for n in nodes:
        dn = float(deg[n])
        neigh = list(graph.neighbors(n))

        if len(neigh) == 0:
            dmin = dmax = dmean = dstd = 0.0
        else:
            neigh_deg = torch.tensor([float(deg[u]) for u in neigh], dtype=torch.float)
            dmin = float(neigh_deg.min().item())
            dmax = float(neigh_deg.max().item())
            dmean = float(neigh_deg.mean().item())
            dstd = float(neigh_deg.std(unbiased=False).item())

        x_list.append([dn, dmin, dmax, dmean, dstd])

    return torch.tensor(x_list, dtype=torch.float)


def _fix_eigenvector_signs(evecs: torch.Tensor) -> torch.Tensor:
    if evecs.numel() == 0:
        return evecs

    max_idx = evecs.abs().argmax(dim=0)
    col_idx = torch.arange(evecs.size(1), device=evecs.device)
    signs = evecs[max_idx, col_idx].sign()
    signs[signs == 0] = 1.0
    return evecs * signs.unsqueeze(0)


def compute_laplacian_positional_encodings(
    graph: nx.Graph,
    k_eigvecs: int,
    laplacian_type: str = "Lun",
) -> torch.Tensor:
    nodes = list(graph.nodes())
    num_nodes = len(nodes)
    k = int(k_eigvecs)
    if k < 0:
        raise ValueError("k_eigvecs must be >= 0.")

    pos_enc = torch.zeros((num_nodes, k), dtype=torch.float)
    if num_nodes == 0 or k == 0:
        return pos_enc

    adjacency = torch.tensor(
        nx.to_numpy_array(graph, nodelist=nodes, dtype=float),
        dtype=torch.float64,
    )
    adjacency.fill_diagonal_(0.0)
    adjacency = 0.5 * (adjacency + adjacency.t())

    Lun, deg = loss_functions._build_lun_and_degree(adjacency, dtype=torch.float64)
    laplacian_type = loss_functions._canonical_laplacian_type(laplacian_type)
    if laplacian_type == "Lun":
        laplacian = Lun
    elif laplacian_type == "Ln":
        laplacian = loss_functions._build_ln_from_lun(Lun, deg)
    else:
        raise NotImplementedError(f"Unsupported laplacian_type: {laplacian_type}")

    _, evecs = torch.linalg.eigh(laplacian)
    k_eff = min(k, max(num_nodes - 1, 0))
    if k_eff <= 0:
        return pos_enc

    selected = _fix_eigenvector_signs(evecs[:, 1:1 + k_eff]).to(dtype=torch.float)
    pos_enc[:, :k_eff] = selected
    return pos_enc


def nx_to_torch_data(
    graph: nx.Graph,
    k_eigvecs: int = 0,
    laplacian_type: str = "Lun",
    pos_enc_attr: str = "pos_enc",
):
    graph = graph.copy()
    graph.remove_edges_from(nx.selfloop_edges(graph))
    nodes = list(graph.nodes())

    ldp_features = _compute_ldp_features(graph, nodes)
    pos_enc = compute_laplacian_positional_encodings(
        graph,
        k_eigvecs=k_eigvecs,
        laplacian_type=laplacian_type,
    )

    for u, v in graph.edges():
        graph.edges[u, v]["edge_attr"] = [1.0]

    data = from_networkx(graph)
    data.x = ldp_features
    setattr(data, pos_enc_attr, pos_enc)

    if hasattr(data, "edge_attr") and data.edge_attr is not None:
        data.edge_attr = data.edge_attr.to(torch.float)

    return data
