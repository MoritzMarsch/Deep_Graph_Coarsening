import hashlib
from collections import OrderedDict
from typing import Any, Sequence

import torch
from torch_geometric.utils import subgraph


_SPECTRAL_CACHE: OrderedDict[tuple[str, str, str, str], tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
_SPECTRAL_CACHE_MAX_ITEMS: int | None = None


def clear_spectral_cache() -> None:
    _SPECTRAL_CACHE.clear()


def spectral_cache_size() -> int:
    return len(_SPECTRAL_CACHE)


def set_spectral_cache_max_items(max_items: int | None) -> None:
    global _SPECTRAL_CACHE_MAX_ITEMS
    if max_items is None:
        _SPECTRAL_CACHE_MAX_ITEMS = None
    else:
        _SPECTRAL_CACHE_MAX_ITEMS = max(int(max_items), 1)


def _normalize_graph_id(graph_id: Any) -> str:
    if isinstance(graph_id, torch.Tensor):
        if graph_id.numel() == 1:
            graph_id = graph_id.detach().cpu().item()
        else:
            graph_id = tuple(graph_id.detach().cpu().view(-1).tolist())
    elif isinstance(graph_id, (list, tuple)):
        graph_id = tuple(graph_id)
    return repr(graph_id)


def _make_spectral_cache_key(
    graph_id: Any | None,
    laplacian_type: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[str, str, str, str] | None:
    if graph_id is None:
        return None
    return (
        _normalize_graph_id(graph_id),
        laplacian_type,
        str(device),
        str(dtype),
    )


def _put_spectral_cache(
    cache_key: tuple[str, str, str, str],
    evals: torch.Tensor,
    evecs: torch.Tensor,
) -> None:
    _SPECTRAL_CACHE[cache_key] = (evals.detach(), evecs.detach())
    _SPECTRAL_CACHE.move_to_end(cache_key)
    if _SPECTRAL_CACHE_MAX_ITEMS is not None:
        while len(_SPECTRAL_CACHE) > _SPECTRAL_CACHE_MAX_ITEMS:
            _SPECTRAL_CACHE.popitem(last=False)


def _get_or_compute_eigensystem(
    L: torch.Tensor,
    cache_key: tuple[str, str, str, str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cache_key is not None and cache_key in _SPECTRAL_CACHE:
        cached_evals, cached_evecs = _SPECTRAL_CACHE[cache_key]
        if (
            cached_evals.numel() == L.size(0)
            and cached_evecs.size(0) == L.size(0)
            and cached_evecs.size(1) == L.size(1)
        ):
            _SPECTRAL_CACHE.move_to_end(cache_key)
            return cached_evals, cached_evecs

    evals, evecs = torch.linalg.eigh(L)
    if cache_key is not None:
        _put_spectral_cache(cache_key, evals, evecs)
    return evals, evecs


def _resolve_batch_graph_ids(
    batch,
    num_graphs: int,
    graph_ids: Sequence[Any] | torch.Tensor | None = None,
) -> list[Any | None]:
    if graph_ids is not None:
        if isinstance(graph_ids, torch.Tensor):
            flat = graph_ids.detach().cpu().view(-1).tolist()
        else:
            flat = list(graph_ids)
        if len(flat) != num_graphs:
            raise ValueError(
                f"graph_ids must have length {num_graphs}, got {len(flat)}."
            )
        return flat

    candidate_fields = ("graph_id", "idx", "id", "sample_id", "graph_idx")
    for field in candidate_fields:
        if not hasattr(batch, field):
            continue
        value = getattr(batch, field)
        if isinstance(value, torch.Tensor):
            flat = value.detach().cpu().view(-1).tolist()
        elif isinstance(value, (list, tuple)):
            flat = list(value)
        else:
            continue
        if len(flat) == num_graphs:
            return flat

    return [None] * num_graphs


def _graph_signature_from_subgraph(
    n_nodes: int,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor | None = None,
) -> str:
    if edge_index.numel() == 0:
        return f"sig:n={n_nodes}:e=0"

    u = edge_index[0].to(torch.int64)
    v = edge_index[1].to(torch.int64)
    a = torch.minimum(u, v)
    b = torch.maximum(u, v)
    valid = a != b
    a = a[valid]
    b = b[valid]

    if a.numel() == 0:
        return f"sig:n={n_nodes}:e=0"

    if edge_weight is None:
        w = torch.ones(a.numel(), device=a.device, dtype=torch.float64)
    else:
        w = edge_weight[valid].to(dtype=torch.float64)

    key = a * int(n_nodes) + b
    perm = torch.argsort(key)
    key = key[perm]
    w = w[perm]

    uniq_key, inv = torch.unique_consecutive(key, return_inverse=True)
    uniq_w = torch.zeros(uniq_key.numel(), device=w.device, dtype=torch.float64)
    uniq_w.index_add_(0, inv, w)

    h = hashlib.sha1()
    h.update(int(n_nodes).to_bytes(8, byteorder="little", signed=False))
    h.update(uniq_key.detach().cpu().numpy().tobytes())
    h.update(uniq_w.detach().cpu().numpy().tobytes())
    return f"sig:{h.hexdigest()}"


def warmup_spectral_cache(
    graph_ids: Sequence[Any],
    adjacencies: Sequence[torch.Tensor],
    laplacian_types: Sequence[str],
    dtype: torch.dtype = torch.float64,
) -> None:
    if len(graph_ids) != len(adjacencies):
        raise ValueError(
            f"graph_ids and adjacencies must have same length, got {len(graph_ids)} and {len(adjacencies)}."
        )

    unique_laplacian_types = []
    seen = set()
    for lt in laplacian_types:
        c = _canonical_laplacian_type(lt)
        if c not in seen:
            unique_laplacian_types.append(c)
            seen.add(c)

    for graph_id, A in zip(graph_ids, adjacencies):
        A = A.to(dtype=dtype)
        Lun, deg = _build_lun_and_degree(A, dtype=dtype)
        for lt in unique_laplacian_types:
            L = Lun if lt == "Lun" else _build_ln_from_lun(Lun, deg)
            cache_key = _make_spectral_cache_key(graph_id, lt, A.device, dtype)
            _get_or_compute_eigensystem(L, cache_key=cache_key)


def build_Lun(
    A: torch.Tensor,
    dtype=torch.float64,
) -> torch.Tensor:
    """
    Dense unnormalized Laplacian L = D - A for ONE graph with local node ids 0..num_nodes-1.
    edge_index: [2, E_g]
    edge_weight: [E_g] or None (=> 1)
    """
    deg = A.sum(dim=1)
    L = torch.diag(deg) - A
    return L


def _canonical_laplacian_type(laplacian_type: str) -> str:
    lt = str(laplacian_type).strip().lower()
    if lt in {"lun", "l_un", "unnormalized"}:
        return "Lun"
    if lt in {"ln", "l_n", "normalized"}:
        return "Ln"
    raise NotImplementedError(f"Unsupported laplacian_type: {laplacian_type}")


def _safe_inv_sqrt(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x.clamp_min(eps).rsqrt()


def _build_lun_and_degree(
    A: torch.Tensor,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      Lun: unnormalized combinatorial Laplacian
      deg: degree vector of original graph
    """
    A = A.to(dtype=dtype)
    deg = A.sum(dim=1)
    Lun = torch.diag(deg) - A
    return Lun, deg


def _build_ln_from_lun(
    Lun: torch.Tensor,
    deg: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    inv_sqrt_deg = _safe_inv_sqrt(deg, eps)
    return inv_sqrt_deg.unsqueeze(1) * Lun * inv_sqrt_deg.unsqueeze(0)


def _normalize_combinatorial_laplacian(
    Lc: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Normalize a combinatorial coarse Laplacian: Lc_norm = D_c^{-1/2} Lc D_c^{-1/2}.
    """
    deg_c = Lc.diagonal().clamp_min(0.0)
    inv_sqrt_deg_c = _safe_inv_sqrt(deg_c, eps)
    Lc_norm = inv_sqrt_deg_c.unsqueeze(1) * Lc * inv_sqrt_deg_c.unsqueeze(0)
    return Lc_norm, deg_c, inv_sqrt_deg_c


def _pinv_of_onehot_projection(Pg: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """
    Pg: [n_g, K_g] one-hot assignment
    returns: Pplus = (Pg^T Pg)^(-1) Pg^T   of shape [K_g, n_g]
    """
    sizes = Pg.sum(dim=0)                 # [K_g]
    inv_sizes = 1.0 / (sizes + eps)       # [K_g]
    return inv_sizes.unsqueeze(1) * Pg.t()  # [K_g, n_g]


def simple_loss(
    A: torch.Tensor,
    Pg: torch.Tensor,
    loss_type: str,
    laplacian_type: str,
    k: int,
    eps_pinv: float = 0.0,
    graph_id: Any | None = None,
) -> torch.Tensor:
    """
    Same as batch_loss but for a single graph with local node ids 0..num_nodes-1.
    If graph_id is provided, eigensystems of the original graph Laplacian are cached and reused.
    """

    if loss_type == "quadratic":
        return quadratic_loss(laplacian_type, Pg, A, k, eps_pinv, graph_id=graph_id)
    elif loss_type == "eigen":
        return eigen_loss(laplacian_type, Pg, A, k, graph_id=graph_id)
    elif loss_type == "real_eigen":
        return real_eigen_loss(laplacian_type, Pg, A, k, graph_id=graph_id)
    elif loss_type == "rayleigh":
        return rayleigh_loss(
            laplacian_type,
            Pg,
            A,
            k,
            max(float(eps_pinv), 1e-12),
            graph_id=graph_id,
        )
    else:
        raise NotImplementedError(f"Unsupported loss_type: {loss_type}")



def batch_loss(
    loss_type: str,
    laplacian_type: str,
    P: torch.Tensor,
    col_ptr: torch.Tensor,
    batch,
    k: int,
    edge_weight: torch.Tensor | None = None,
    eps_pinv: float = 0.0,
    graph_ids: Sequence[Any] | torch.Tensor | None = None,
    log_skipped_graphs: bool = True,
) -> torch.Tensor:
    """
    Per graph g:
      Lc = Pg^T L Pg
      z_i = Pg^+ f_i
      loss = mean_i | f_i^T L f_i - z_i^T Lc z_i |
    Skip first eigenvector (index 0).
    Uses subgraph(..., relabel_nodes=True) to build L on local ids.
    If graph_ids are provided (or found on batch), cached eigensystems are reused per graph.
    """
    device = P.device
    dtype = torch.float64

    edge_index = batch.edge_index
    node_batch = batch.batch
    N = int(node_batch.numel())
    if N == 0:
        return torch.zeros((0,), device=device, dtype=torch.float32), []

    # edge weights
    if edge_weight is None and hasattr(batch, "edge_attr") and batch.edge_attr is not None:
        ew = batch.edge_attr
        if ew.dim() == 2 and ew.size(1) == 1:
            ew = ew[:, 0]
        edge_weight = ew
    if edge_weight is not None:
        edge_weight = edge_weight.to(device=device)

    B = int(node_batch.max().item()) + 1
    resolved_graph_ids = _resolve_batch_graph_ids(batch, B, graph_ids=graph_ids)
    losses = []
    valid_idx = []

    for g in range(B):
        node_ids = torch.nonzero(node_batch == g, as_tuple=True)[0]
        n_g = int(node_ids.numel())
        if n_g <= 1:
            continue

        k_eff = min(k, n_g - 1)  # because we skip the first eigenvector
        if k_eff <= 0:
            continue

        # slice Pg from block-diagonal P
        c0 = int(col_ptr[g].item())
        c1 = int(col_ptr[g + 1].item())
        Pg = P[node_ids, c0:c1].to(dtype=dtype)  # [n_g, K_g]
        if Pg.numel() == 0 or Pg.shape[1] < 3:
            if log_skipped_graphs:
                print(
                    f"[Info] Skipping graph."
                    f"coarse graph too small (orig={Pg.shape[0]}, coarse={Pg.shape[1]})."
                )
            continue

        # relabeled subgraph
        edge_index_g, edge_weight_g = subgraph(
            subset=node_ids,
            edge_index=edge_index,
            edge_attr=edge_weight,
            relabel_nodes=True,
            num_nodes=N,
        )
        if edge_index_g.numel() == 0:
            losses.append(torch.zeros((), device=device, dtype=torch.float32))
            valid_idx.append(g)
            continue

        graph_id_g = resolved_graph_ids[g]
        if graph_id_g is None:
            graph_id_g = _graph_signature_from_subgraph(
                n_nodes=n_g,
                edge_index=edge_index_g,
                edge_weight=edge_weight_g,
            )

        # build dense unnormalized Laplacian L = D - A
        # (same helper as before; inline here for clarity)
        E = edge_index_g.size(1)
        w = torch.ones(E, device=device, dtype=dtype) if edge_weight_g is None else edge_weight_g.to(dtype=dtype)

        u = edge_index_g[0]
        v = edge_index_g[1]
        A = torch.zeros((n_g, n_g), device=device, dtype=dtype)
        A.index_put_((u, v), w, accumulate=True)
        A.fill_diagonal_(0.0)
        A = 0.5 * (A + A.t())
        
        if loss_type == "quadratic":
            loss = quadratic_loss(
                laplacian_type,
                Pg,
                A,
                k_eff,
                eps_pinv,
                graph_id=graph_id_g,
            )
        elif loss_type == "eigen":
            loss = eigen_loss(laplacian_type, Pg, A, k, graph_id=graph_id_g)
        elif loss_type == "real_eigen":
            loss = real_eigen_loss(laplacian_type, Pg, A, k, graph_id=graph_id_g)
        elif loss_type == "rayleigh":
            loss = rayleigh_loss(
                laplacian_type,
                Pg,
                A,
                k_eff,
                max(float(eps_pinv), 1e-12),
                graph_id=graph_id_g,
            )
        else:
            raise NotImplementedError(f"Unsupported loss_type: {loss_type}")

        if not torch.isfinite(loss):
            print(
                f"[NaN Monitor][Target] Skipping graph {g}: non-finite coarsening target "
                f"(loss_type={loss_type}, laplacian_type={laplacian_type})."
            )
            continue

        losses.append(loss)
        valid_idx.append(g)

    if len(losses) == 0:
        return torch.zeros((0,), device=device, dtype=torch.float32), []

    return torch.stack(losses), valid_idx




def quadratic_loss(
    laplacian_type: str,
    Pg: torch.Tensor,
    A: torch.Tensor,
    k: int,
    eps_pinv: float = 0.0,
    graph_id: Any | None = None,
) -> torch.Tensor:
    """
    Paper-aligned quadratic-form loss:
      mean_i | f_i^T L f_i - z_i^T Lc z_i |

    - Lun: L=Lun, z_i=P f_i, Lc=P^+T L P^+
    - Ln : L=Ln,  z_i=Dc^{1/2} P D^{-1/2} f_i, Lc=bar(Lc)
    """
    dtype = torch.float64
    eps = 1e-12
    laplacian_type = _canonical_laplacian_type(laplacian_type)
    Pg = Pg.to(dtype=dtype)
    A = A.to(dtype=dtype, device=Pg.device)

    Lun, deg = _build_lun_and_degree(A, dtype=dtype)
    P = _pinv_of_onehot_projection(Pg, eps=eps_pinv)

    if laplacian_type == "Lun":
        L = Lun
        Lc = Pg.t().mm(Lun).mm(Pg)
        P_proj = P
    elif laplacian_type == "Ln":
        Ln = _build_ln_from_lun(Lun, deg, eps=eps)
        L = Ln
        Lc_un = Pg.t().mm(Lun).mm(Pg)
        Lc, deg_c, _ = _normalize_combinatorial_laplacian(Lc_un, eps=eps)
        inv_sqrt_deg = _safe_inv_sqrt(deg, eps)
        sqrt_deg_c = deg_c.sqrt()
        P_proj = sqrt_deg_c.unsqueeze(1) * P * inv_sqrt_deg.unsqueeze(0)
    else:
        raise NotImplementedError(f"Unsupported laplacian_type: {laplacian_type}")

    cache_key = _make_spectral_cache_key(graph_id, laplacian_type, Pg.device, dtype)
    evals, evecs = _get_or_compute_eigensystem(L, cache_key=cache_key)
    k_eff = min(int(k), evecs.size(1) - 1)
    if k_eff <= 0:
        return torch.zeros((), device=Pg.device, dtype=torch.float32)
    Fk = evecs[:, 1:1 + k_eff]
    a = evals[1:1 + k_eff]

    Z = P_proj.mm(Fk)
    b = (Z * (Lc.mm(Z))).sum(dim=0)

    return (a - b).abs().mean().to(dtype=torch.float32)


def eigen_loss(
    laplacian_type: str,
    Pg: torch.Tensor,
    A: torch.Tensor,
    k: int,
    eps: float = 1e-8,
    graph_id: Any | None = None,
) -> torch.Tensor:
    """
    Relative eigenvalue error:
      mean_i |lambda_i - lambda_i^c| / max(|lambda_i|, eps)
    Skips the first eigenvalue (DC component).
    """
    dtype = torch.float64
    eps_lap = 1e-12
    laplacian_type = _canonical_laplacian_type(laplacian_type)
    Pg = Pg.to(dtype=dtype)
    A = A.to(dtype=dtype, device=Pg.device)

    Lun, deg = _build_lun_and_degree(A, dtype=dtype)

    if laplacian_type == "Lun":
        L = Lun
        Lc = Pg.t().mm(Lun).mm(Pg)
    elif laplacian_type == "Ln":
        Ln = _build_ln_from_lun(Lun, deg, eps=eps_lap)
        L = Ln
        Lc_un = Pg.t().mm(Lun).mm(Pg)
        Lc, _, _ = _normalize_combinatorial_laplacian(Lc_un, eps=eps_lap)
    else:
        raise NotImplementedError(f"Unsupported laplacian_type: {laplacian_type}")

    evals_c = torch.linalg.eigvalsh(Lc)
    cache_key = _make_spectral_cache_key(graph_id, laplacian_type, Pg.device, dtype)
    evals, _ = _get_or_compute_eigensystem(L, cache_key=cache_key)

    k_eff = min(k, evals_c.numel() - 1, evals.numel() - 1)
    if k_eff <= 0:
        return torch.zeros((), device=Pg.device, dtype=torch.float32)

    evals_k = evals[1:1 + k_eff]
    evals_c_k = evals_c[1:1 + k_eff]

    denom = evals_k.abs().clamp_min(eps)
    rel_err = (evals_k - evals_c_k).abs() / denom
    return rel_err.mean().to(dtype=torch.float32)


def _build_binary_coarse_adjacency(
    A: torch.Tensor,
    Pg: torch.Tensor,
) -> torch.Tensor:
    """
    Build the "real" coarse adjacency from assignments:
      A_c = Pg^T A Pg
      remove self-loops
      binarize edge weights to 1 for any present edge
    """
    A_c_weighted = Pg.t().mm(A).mm(Pg)
    A_c_weighted = 0.5 * (A_c_weighted + A_c_weighted.t())
    A_c_binary = (A_c_weighted > 0).to(dtype=A.dtype)
    A_c_binary.fill_diagonal_(0.0)
    return A_c_binary


def real_eigen_loss(
    laplacian_type: str,
    Pg: torch.Tensor,
    A: torch.Tensor,
    k: int,
    eps: float = 1e-8,
    graph_id: Any | None = None,
) -> torch.Tensor:
    """
    Relative eigenvalue error with a "real" coarse graph:
      1) build coarse adjacency A_c = Pg^T A Pg
      2) remove self-loops and set all present edge weights to 1
      3) build coarse Laplacian from A_c
      4) compare eigenvalues (skip index 0)
    """
    dtype = torch.float64
    eps_lap = 1e-12
    laplacian_type = _canonical_laplacian_type(laplacian_type)
    Pg = Pg.to(dtype=dtype)
    A = A.to(dtype=dtype, device=Pg.device)

    Lun, deg = _build_lun_and_degree(A, dtype=dtype)
    A_c = _build_binary_coarse_adjacency(A, Pg)
    Lun_c, deg_c = _build_lun_and_degree(A_c, dtype=dtype)

    if laplacian_type == "Lun":
        L = Lun
        Lc = Lun_c
    elif laplacian_type == "Ln":
        L = _build_ln_from_lun(Lun, deg, eps=eps_lap)
        Lc = _build_ln_from_lun(Lun_c, deg_c, eps=eps_lap)
    else:
        raise NotImplementedError(f"Unsupported laplacian_type: {laplacian_type}")

    evals_c = torch.linalg.eigvalsh(Lc)
    cache_key = _make_spectral_cache_key(graph_id, laplacian_type, Pg.device, dtype)
    evals, _ = _get_or_compute_eigensystem(L, cache_key=cache_key)

    k_eff = min(k, evals_c.numel() - 1, evals.numel() - 1)
    if k_eff <= 0:
        return torch.zeros((), device=Pg.device, dtype=torch.float32)

    evals_k = evals[1:1 + k_eff]
    evals_c_k = evals_c[1:1 + k_eff]

    denom = evals_k.abs().clamp_min(eps)
    rel_err = (evals_k - evals_c_k).abs() / denom
    return rel_err.mean().to(dtype=torch.float32)


def rayleigh_loss(
    laplacian_type: str,
    Pg: torch.Tensor,
    A: torch.Tensor,
    k: int,
    eps_gamma: float = 1e-12,
    graph_id: Any | None = None,
) -> torch.Tensor:
    """
    Paper-aligned Rayleigh quotient loss with double-weighted Laplacian:
      L_hat = Gamma^{-1/2} (P^+)^T L P^+ Gamma^{-1/2}
      P_hat = Gamma^{-1/2} (P^+)^T
      loss  = mean_i | R_L(f_i) - R_{L_hat}(P_hat f_i) |
    """
    dtype = torch.float64
    laplacian_type = _canonical_laplacian_type(laplacian_type)
    if laplacian_type != "Lun":
        raise NotImplementedError(
            "rayleigh loss is defined here for combinatorial Laplacian ('Lun') only."
        )

    Pg = Pg.to(dtype=dtype)
    A = A.to(dtype=dtype, device=Pg.device)

    Lun, _ = _build_lun_and_degree(A, dtype=dtype)
    cache_key = _make_spectral_cache_key(graph_id, laplacian_type, Pg.device, dtype)
    evals, evecs = _get_or_compute_eigensystem(Lun, cache_key=cache_key)

    k_eff = min(int(k), evecs.size(1) - 1)
    if k_eff <= 0:
        return torch.zeros((), device=Pg.device, dtype=torch.float32)
    Fk = evecs[:, 1:1 + k_eff]

    Lc = Pg.t().mm(Lun).mm(Pg)
    gamma = Pg.sum(dim=0).clamp_min(eps_gamma)
    inv_sqrt_gamma = gamma.rsqrt()

    L_hat = inv_sqrt_gamma.unsqueeze(1) * Lc * inv_sqrt_gamma.unsqueeze(0)
    P_hat = inv_sqrt_gamma.unsqueeze(1) * Pg.t()

    Z = P_hat.mm(Fk)
    b_num = (Z * (L_hat.mm(Z))).sum(dim=0)
    b_den = (Z * Z).sum(dim=0).clamp_min(eps_gamma)
    b = b_num / b_den

    a = evals[1:1 + k_eff]
    return (a - b).abs().mean().to(dtype=torch.float32)
