"""Edge scorer and Gumbel-Softmax straight-through forest projection."""

import torch
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
import math

SOFT_TOPK_TAU = 1.0

def _sample_gumbel_like(tensor: th.Tensor, eps: float = 1e-10) -> th.Tensor:
    if tensor.numel() == 0:
        return tensor.new_zeros(tensor.shape)

    uniform = th.rand_like(tensor).clamp_(eps, 1.0 - eps)
    return -th.log(-th.log(uniform))

# -------------------------
# Node-wise MLP (Pre / Post)
# -------------------------
class MLP(nn.Module):
    """
    Simple MLP with ReLU. Can be used for node-preprocessing or edge post-processing.
    """
    def __init__(
        self,
        d_in: int,
        d_out: int,
        hidden_dims=(64, 64),
        use_layernorm: bool = False,
        dropout: float = 0.0,
        act_last: bool = False,
    ):
        super().__init__()
        dims = [d_in] + list(hidden_dims) + [d_out]
        layers = []

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            is_last = (i == len(dims) - 2)

            if (not is_last) or act_last:
                if use_layernorm:
                    layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.ReLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -------------------------
# GAT backbone (x, edge_index) -> node embeddings
# -------------------------
class GATNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,   # per head
        out_dim: int,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        act_last: bool = False,
    ):
        super().__init__()
        assert num_layers >= 1

        self.dropout = dropout
        self.act_last = act_last
        self.convs = nn.ModuleList()

        if num_layers == 1:
            self.convs.append(
                GATConv(in_dim, out_dim, heads=1, concat=False,
                        dropout=dropout, add_self_loops=add_self_loops)
            )
        else:
            hidden_concat_dim = hidden_dim * heads
            self.convs.append(
                GATConv(in_dim, hidden_dim, heads=heads, concat=True,
                        dropout=dropout, add_self_loops=add_self_loops)
            )
            for _ in range(num_layers - 2):
                self.convs.append(
                    GATConv(hidden_concat_dim, hidden_dim, heads=heads, concat=True,
                            dropout=dropout, add_self_loops=add_self_loops)
                )
            self.convs.append(
                GATConv(hidden_concat_dim, out_dim, heads=1, concat=False,
                        dropout=dropout, add_self_loops=add_self_loops)
            )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)

            is_last = (i == len(self.convs) - 1)
            if (not is_last) or self.act_last:
                x = F.relu(x)
        return x

class _UnionFind:
    __slots__ = ("parent", "rank")

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


class GreedyForestProjection(th.autograd.Function):
    """
    Forward:
      - greedy, cycle-free edge selection (maximum spanning forest style)
      - merge ratio r := 1 - n_hat/n  (we ensure at least r via ceil)
      - returns:
          P      : [N, K_total] one-hot block-diagonal projection
          col_ptr: [B+1] column offsets so you can slice Pg deterministically

    Backward (STE):
      - propagate gradients only through the soft top-k relaxation of the
        hard edge scores.
    """

    _last_forward_tracking: dict[str, th.Tensor] | None = None

    @staticmethod
    def _soft_topk_mask(scores: th.Tensor, k: int, tau: float) -> th.Tensor:
        if scores.numel() == 0 or k <= 0:
            return scores.new_zeros(scores.shape)

        k_eff = min(int(k), int(scores.numel()))
        logits = scores / tau
        soft_mask = scores.new_zeros(scores.shape)

        for _ in range(k_eff):
            a_j = th.softmax(logits, dim=0)
            soft_mask = soft_mask + a_j
            logits = logits + th.log((1.0 - a_j).clamp_min(1e-12))

        return soft_mask

    @staticmethod
    def forward(
        ctx,
        scores: th.Tensor,
        ratio,
        edge_index: th.Tensor,
        batch: th.Tensor,
        edge_batch: th.Tensor | None = None,
    ):
        device = scores.device
        E = scores.numel()
        N = batch.numel()

        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")
        if edge_index.size(1) != E:
            raise ValueError(
                f"scores and edge_index are misaligned: got {E} scores for {edge_index.size(1)} edges."
            )
        # Expect canonical undirected edges: each edge once, ordered as i < j.
        if E > 0:
            if th.any(edge_index[0] >= edge_index[1]):
                raise ValueError(
                    "GreedyForestProjection expects unique undirected edges with i < j."
                )
            edge_keys = edge_index[0].to(th.int64) * int(N) + edge_index[1].to(th.int64)
            if th.unique(edge_keys).numel() != E:
                raise ValueError("Duplicate undirected edges detected in edge_index.")

        if edge_batch is None:
            edge_batch = batch[edge_index[0]]
        elif edge_batch.numel() != E:
            raise ValueError(
                f"edge_batch must match number of scored edges ({E}), got {edge_batch.numel()}."
            )

        B = int(batch.max().item()) + 1 if N > 0 else 0

        # -------------------------------------------------
        # ratio -> r_g per graph (shape [B])
        # supports:
        #   float / scalar tensor -> same ratio for all graphs
        #   tensor [B]            -> per-graph ratios
        # -------------------------------------------------
        if not isinstance(ratio, th.Tensor):
            r_g = th.full((B,), float(ratio), device=device, dtype=th.float32)
        else:
            ratio_t = ratio.detach().to(device=device)
            if ratio_t.numel() == 1:
                r_g = th.full((B,), float(ratio_t.item()), device=device, dtype=th.float32)
            elif ratio_t.numel() == B:
                r_g = ratio_t.to(dtype=th.float32)
            else:
                raise ValueError(f"ratio must be scalar or shape [B]={B}, got shape {tuple(ratio_t.shape)}")

        r_g = r_g.clamp_(0.0, 1.0)

        # node ids per graph (global indices)
        node_ids_per_g = [th.nonzero(batch == g, as_tuple=True)[0] for g in range(B)]

        # detached scores for hard decisions
        scores_det = scores.detach()

        P_blocks: list[th.Tensor] = []
        K_list: list[int] = []

        eligible_mask = th.zeros(E, device=device, dtype=th.bool)
        cycle_skipped_mask = th.zeros(E, device=device, dtype=th.bool)
        merges_per_graph = th.zeros(B, device=device, dtype=th.long)

        for g in range(B):
            node_ids = node_ids_per_g[g]
            n_g = int(node_ids.numel())

            if n_g == 0:
                P_blocks.append(th.zeros((0, 0), device=device, dtype=th.float32))
                K_list.append(0)
                continue

            r = float(r_g[g].item())

            # merges: ensure at least r via ceil; max n_g-1 (forest)
            target_merges = max(0, min(n_g - 1, math.ceil(n_g * r)))

            if target_merges == 0:
                P_g = th.eye(n_g, device=device, dtype=th.float32)
                P_blocks.append(P_g)
                K_list.append(n_g)
                continue

            # global -> local mapping for this graph (simple + correct)
            global_to_local = th.full((N,), -1, device=device, dtype=th.long)
            global_to_local[node_ids] = th.arange(n_g, device=device)

            # edges of this graph
            e_ids = th.nonzero(edge_batch == g, as_tuple=True)[0]
            if e_ids.numel() == 0:
                P_g = th.eye(n_g, device=device, dtype=th.float32)
                P_blocks.append(P_g)
                K_list.append(n_g)
                continue

            # local endpoints
            u_glob = edge_index[0, e_ids]
            v_glob = edge_index[1, e_ids]
            u_loc = global_to_local[u_glob]
            v_loc = global_to_local[v_glob]

            # filter invalid/self edges
            valid = (u_loc >= 0) & (v_loc >= 0) & (u_loc != v_loc)
            e_ids = e_ids[valid]
            u_loc = u_loc[valid]
            v_loc = v_loc[valid]
            if e_ids.numel() == 0:
                P_g = th.eye(n_g, device=device, dtype=th.float32)
                P_blocks.append(P_g)
                K_list.append(n_g)
                continue

            # sort edges by score descending
            s = scores_det[e_ids]
            order = th.argsort(s, descending=True)
            order_cpu = order.detach().cpu().tolist()
            u_loc_cpu = u_loc.detach().cpu().tolist()
            v_loc_cpu = v_loc.detach().cpu().tolist()
            e_ids_cpu = e_ids.detach().cpu().tolist()

            skipped_ids = []
            uf = _UnionFind(n_g)
            merges = 0
            for idx in order_cpu:
                if merges >= target_merges:
                    break

                a = int(u_loc_cpu[idx])
                b = int(v_loc_cpu[idx])
                edge_id = int(e_ids_cpu[idx])

                if uf.union(a, b):  # cycle-free add
                    merges += 1
                else:
                    skipped_ids.append(edge_id)

            # Write once instead of launching one GPU operation per skipped edge.
            if skipped_ids:
                cycle_skipped_mask[th.tensor(skipped_ids, device=device)] = True
            eligible_mask[e_ids] = True
            merges_per_graph[g] = int(target_merges)

            # component roots -> contiguous cluster ids
            roots = [uf.find(i) for i in range(n_g)]
            root_to_cid: dict[int, int] = {}
            cids = []
            for r0 in roots:
                if r0 not in root_to_cid:
                    root_to_cid[r0] = len(root_to_cid)
                cids.append(root_to_cid[r0])

            cids = th.tensor(cids, device=device, dtype=th.long)
            K_g = int(cids.max().item()) + 1

            P_g = th.zeros((n_g, K_g), device=device, dtype=th.float32)
            P_g[th.arange(n_g, device=device), cids] = 1.0
            P_blocks.append(P_g)
            K_list.append(K_g)

        # assemble block-diagonal P and col_ptr
        K_total = int(sum(K_list))
        P = th.zeros((N, K_total), device=device, dtype=th.float32)

        col_ptr = th.empty((B + 1,), device=device, dtype=th.long)
        col_ptr[0] = 0

        col_off = 0
        for g in range(B):
            node_ids = node_ids_per_g[g]
            P_g = P_blocks[g]
            k_g = int(K_list[g])

            col_ptr[g + 1] = col_off + k_g

            if P_g.numel() > 0:
                P[node_ids, col_off:col_off + k_g] = P_g

            col_off += k_g

        # Save for backward
        ctx.save_for_backward(
            edge_index,
            edge_batch,
            eligible_mask,
            merges_per_graph,
            scores_det,
        )
        GreedyForestProjection._last_forward_tracking = {
            "cycle_skipped_mask": cycle_skipped_mask.detach().clone(),
        }

        return P, col_ptr

    @staticmethod
    def backward(ctx, grad_P: th.Tensor, grad_col_ptr=None):
        (
            edge_index,
            edge_batch,
            eligible_mask,
            merges_per_graph,
            scores_det,
        ) = ctx.saved_tensors

        # proxy node magnitude from upstream gradients on P
        # grad_P: [N, K_total]
        node_mag = grad_P.pow(2).sum(dim=1).sqrt()  # [N] L2 proxy

        u = edge_index[0]
        v = edge_index[1]
        edge_proxy = node_mag[u] + node_mag[v]  # [E]

        # Normalize per graph so large graphs do not dominate smaller ones.
        if edge_proxy.numel() > 0:
            num_graphs = int(merges_per_graph.numel())
            graph_sums = edge_proxy.new_zeros((num_graphs,))
            graph_counts = edge_proxy.new_zeros((num_graphs,))
            graph_sums.index_add_(0, edge_batch, edge_proxy)
            graph_counts.index_add_(0, edge_batch, th.ones_like(edge_proxy))
            graph_means = graph_sums / graph_counts.clamp_min(1.0)
            edge_proxy = edge_proxy / graph_means[edge_batch].clamp_min(1e-12)

        if scores_det.numel() == 0:
            grad_scores = scores_det.new_zeros(scores_det.shape)
        else:
            with th.enable_grad():
                scores_leaf = scores_det.detach().requires_grad_(True)
                soft_recomp = th.zeros_like(scores_leaf)
                num_graphs = int(merges_per_graph.numel())
                for g in range(num_graphs):
                    k_g = int(merges_per_graph[g].item())
                    if k_g <= 0:
                        continue

                    e_ids = th.nonzero((edge_batch == g) & eligible_mask, as_tuple=True)[0]
                    if e_ids.numel() == 0:
                        continue

                    soft_g = GreedyForestProjection._soft_topk_mask(
                        scores=scores_leaf[e_ids],
                        k=k_g,
                        tau=SOFT_TOPK_TAU,
                    )
                    soft_recomp = soft_recomp.index_copy(0, e_ids, soft_g)

                grad_scores = th.autograd.grad(
                    outputs=soft_recomp,
                    inputs=scores_leaf,
                    grad_outputs=edge_proxy.to(dtype=soft_recomp.dtype),
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=False,
                )[0]

        # return grads for inputs of forward:
        # (scores, ratio, edge_index, batch, edge_batch)
        return grad_scores, None, None, None, None

# -------------------------
# STE-style module: node embeddings -> edge embeddings -> edge scores
# -------------------------
class STE(nn.Module):
    def __init__(
        self,
        # --- node pre-processing (LDP -> node emb) ---
        ldp_in: int = 5,
        use_positional_encoding: bool = False,
        pos_enc_dim: int = 0,
        pos_enc_attr: str = "pos_enc",
        pre_out: int = 64,
        pre_hidden_dims=(64, 64),
        pre_use_layernorm: bool = False,
        pre_dropout: float = 0.0,
        pre_act_last: bool = False,

        # --- GAT (node emb -> refined node emb) ---
        gat_hidden: int = 16,   # per head
        gat_out: int = 64,
        gat_layers: int = 3,
        gat_heads: int = 4,
        gat_dropout: float = 0.0,
        gat_add_self_loops: bool = True,
        gat_act_last: bool = False,

        # --- edge post-processing (edge emb -> edge score) ---
        edge_aggr: str = "sum",        # "sum" is kept as alias, internally uses symmetric edge features
        edge_mlp_hidden=(64, 64),
        edge_use_layernorm: bool = False,
        edge_dropout: float = 0.0,
        edge_score_norm: str = "center",      # one of {"none", "center", "zscore"}
        edge_score_norm_eps: float = 1e-6,
        projection_tau: float = 3.0,
    ):
        super().__init__()
        if edge_aggr not in {"sum", "symmetric"}:
            raise ValueError("edge_aggr must be one of {'sum', 'symmetric'}.")
        # Keep backward compatibility with older configs that pass "sum".
        self.edge_aggr = "symmetric" if edge_aggr == "sum" else edge_aggr
        if edge_score_norm not in {"none", "center", "zscore"}:
            raise ValueError("edge_score_norm must be one of {'none', 'center', 'zscore'}.")
        projection_tau = float(projection_tau)
        if projection_tau <= 0.0:
            raise ValueError("projection_tau must be > 0.")
        self.edge_score_norm = edge_score_norm
        self.edge_score_norm_eps = float(edge_score_norm_eps)
        self.register_buffer("projection_tau", th.tensor(projection_tau, dtype=th.float32))
        self.use_positional_encoding = bool(use_positional_encoding)
        self.pos_enc_dim = int(pos_enc_dim)
        if self.pos_enc_dim < 0:
            raise ValueError("pos_enc_dim must be >= 0.")
        self.pos_enc_attr = str(pos_enc_attr)
        self.last_edge_score_stats: dict[str, float] = {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "abs_mean": float("nan"),
            "num_edges": 0.0,
        }
        self._last_tracking_payload: dict[str, th.Tensor] | None = None
        node_pre_in = int(ldp_in)
        if self.use_positional_encoding:
            if self.pos_enc_dim <= 0:
                raise ValueError("pos_enc_dim must be > 0 when use_positional_encoding=True.")
            node_pre_in += self.pos_enc_dim

        self.node_pre = MLP(
            d_in=node_pre_in,
            d_out=pre_out,
            hidden_dims=pre_hidden_dims,
            use_layernorm=pre_use_layernorm,
            dropout=pre_dropout,
            act_last=pre_act_last,
        )

        self.gat = GATNet(
            in_dim=pre_out,
            hidden_dim=gat_hidden,
            out_dim=gat_out,
            num_layers=gat_layers,
            heads=gat_heads,
            dropout=gat_dropout,
            add_self_loops=gat_add_self_loops,
            act_last=gat_act_last,
        )

        # Edge MLP: produces a scalar edge score
        self.edge_mlp = MLP(
            d_in=2 * gat_out,       # symmetric edge features: [x_u + x_v, |x_u-x_v|]
            d_out=1,                # scalar score per edge
            hidden_dims=edge_mlp_hidden,
            use_layernorm=edge_use_layernorm,
            dropout=edge_dropout,
            act_last=False,
        )

    def _update_edge_score_stats(self, edge_scores: th.Tensor) -> None:
        with th.no_grad():
            if edge_scores.numel() == 0:
                self.last_edge_score_stats = {
                    "mean": float("nan"),
                    "std": float("nan"),
                    "min": float("nan"),
                    "max": float("nan"),
                    "abs_mean": float("nan"),
                    "num_edges": 0.0,
                }
                return

            s = edge_scores.detach()
            self.last_edge_score_stats = {
                "mean": float(s.mean().item()),
                "std": float(s.std(unbiased=False).item()),
                "min": float(s.min().item()),
                "max": float(s.max().item()),
                "abs_mean": float(s.abs().mean().item()),
                "num_edges": float(s.numel()),
            }

    def get_last_edge_score_stats(self) -> dict[str, float]:
        # Return a copy so callers cannot accidentally mutate internal state.
        return dict(self.last_edge_score_stats)

    def get_projection_tau(self) -> float:
        return float(self.projection_tau.detach().item())

    def set_projection_tau(self, tau: float) -> None:
        tau = float(tau)
        if tau <= 0.0:
            raise ValueError("projection_tau must be > 0.")
        self.projection_tau.fill_(tau)

    def get_last_tracking_payload(self) -> dict[str, th.Tensor] | None:
        if self._last_tracking_payload is None:
            return None
        return {
            key: value.detach().clone()
            for key, value in self._last_tracking_payload.items()
        }

    @staticmethod
    def _edge_batch_from_nodes(edge_index_u: th.Tensor, batch_idx: th.Tensor) -> th.Tensor:
        if edge_index_u.numel() == 0:
            return batch_idx.new_zeros((0,), dtype=th.long)
        return batch_idx[edge_index_u[0]]

    def _normalize_edge_scores(self, edge_scores: th.Tensor, edge_batch: th.Tensor) -> th.Tensor:
        if self.edge_score_norm == "none" or edge_scores.numel() == 0:
            return edge_scores

        scores_norm = edge_scores.clone()
        B = int(edge_batch.max().item()) + 1 if edge_batch.numel() > 0 else 0

        for g in range(B):
            mask = edge_batch == g
            if not bool(mask.any()):
                continue

            s_g = edge_scores[mask]
            m_g = s_g.mean()
            if self.edge_score_norm == "center":
                scores_norm[mask] = s_g - m_g
            elif self.edge_score_norm == "zscore":  # zscore
                std_g = s_g.std(unbiased=False).clamp_min(self.edge_score_norm_eps)
                scores_norm[mask] = (s_g - m_g) / std_g
            else:
                raise ValueError(f"Invalid edge_score_norm: {self.edge_score_norm}")

        return scores_norm

    def _augment_node_features(self, batch) -> torch.Tensor:
        x = batch.x
        if not self.use_positional_encoding:
            return x

        if not hasattr(batch, self.pos_enc_attr):
            raise ValueError(
                f"Batch is missing positional encodings in attribute '{self.pos_enc_attr}'."
            )

        pos_enc = getattr(batch, self.pos_enc_attr)
        if pos_enc.dim() == 1:
            pos_enc = pos_enc.unsqueeze(-1)

        if pos_enc.size(0) != x.size(0):
            raise ValueError(
                "Positional encodings must align with batch.x in the node dimension: "
                f"got {pos_enc.size(0)} and {x.size(0)}."
            )
        if pos_enc.size(-1) != self.pos_enc_dim:
            raise ValueError(
                f"Expected positional encodings with dim {self.pos_enc_dim}, got {pos_enc.size(-1)}."
            )

        pos_enc = pos_enc.to(device=x.device, dtype=x.dtype)
        return th.cat([x, pos_enc], dim=-1)

    @staticmethod
    def node_to_edge_sum(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Edge embedding e_{u,v} = x_u + x_v
        x: [N, d]
        edge_index: [2, E_u]
        returns: [E_u, d]
        """
        u, v = edge_index[0], edge_index[1]
        return x[u] + x[v]

    @staticmethod
    def node_to_edge_symmetric(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Symmetric edge embedding for undirected edges:
          e_{u,v} = [x_u + x_v, |x_u - x_v|]
        x: [N, d]
        edge_index: [2, E_u]
        returns: [E_u, 2d]
        """
        u, v = edge_index[0], edge_index[1]
        x_u = x[u]
        x_v = x[v]
        return th.cat([x_u + x_v, th.abs(x_u - x_v)], dim=-1)
        #return th.cat([x_u + x_v, th.abs(x_u - x_v), x_u * x_v], dim=-1)

    @staticmethod
    def unique_undirected_edge_index(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """
        Build canonical undirected edges (i < j), remove duplicates, deterministic order.
        """
        if edge_index.numel() == 0:
            return edge_index.new_zeros((2, 0), dtype=torch.long)

        u = th.minimum(edge_index[0], edge_index[1])
        v = th.maximum(edge_index[0], edge_index[1])
        valid = u < v  # drop self-loops

        if int(valid.sum().item()) == 0:
            return edge_index.new_zeros((2, 0), dtype=torch.long)

        u = u[valid]
        v = v[valid]

        keys = u.to(th.int64) * int(num_nodes) + v.to(th.int64)
        perm = th.argsort(keys)
        u = u[perm]
        v = v[perm]
        keys = keys[perm]

        keep = th.ones_like(keys, dtype=th.bool)
        if keys.numel() > 1:
            keep[1:] = keys[1:] != keys[:-1]

        return th.stack([u[keep], v[keep]], dim=0)

    def forward(self, batch, ratio=None, return_edge_emb: bool = False):
        """
        batch: torch_geometric.data.Data or Batch
        returns:
          node_emb: [N, gat_out]
          edge_scores: [E_u] (one score per undirected edge)
          optionally edge_emb: [E_u, 2 * gat_out]
        """
        x = self._augment_node_features(batch)
        edge_index = batch.edge_index

        # 1) node pre-processing
        x = self.node_pre(x)                 # [N, pre_out]

        # 2) message passing (GAT)
        x = self.gat(x, edge_index)          # [N, gat_out]

        # 3) canonical undirected edges (unique, i < j)
        edge_index_u = self.unique_undirected_edge_index(edge_index, num_nodes=x.size(0))

        # 4) node -> edge embeddings (symmetric), each undirected edge exactly once
        if self.edge_aggr == "symmetric":
            edge_emb = self.node_to_edge_symmetric(x, edge_index_u)  # [E_u, 2 * gat_out]
        else:
            edge_emb = self.node_to_edge_sum(x, edge_index_u)         # [E_u, gat_out] (legacy)

        # 5) post-processing MLP -> edge scores
        edge_scores_raw = self.edge_mlp(edge_emb).squeeze(-1) # [E_u]
        self._update_edge_score_stats(edge_scores_raw)
        edge_batch = self._edge_batch_from_nodes(edge_index_u, batch.batch)
        edge_scores = self._normalize_edge_scores(edge_scores_raw, edge_batch)

        if self.training:
            edge_scores = (edge_scores + _sample_gumbel_like(edge_scores)) / self.get_projection_tau()

        # 6) Greedy projection to get P
        if ratio is not None:
            P, col_ptr = GreedyForestProjection.apply(
                edge_scores,
                ratio,
                edge_index_u,
                batch.batch,
                edge_batch,
            )
        else:
            raise ValueError("ratio is None but P is requested")

        projection_tracking = GreedyForestProjection._last_forward_tracking or {}
        cycle_skipped_mask = projection_tracking.get("cycle_skipped_mask")
        if cycle_skipped_mask is None:
            cycle_skipped_mask = edge_scores.new_zeros(edge_scores.shape, dtype=th.bool)
        self._last_tracking_payload = {
            "edge_index_u": edge_index_u.detach().clone(),
            "edge_batch": edge_batch.detach().clone(),
            "edge_scores": edge_scores.detach().clone(),
            "cycle_skipped_mask": cycle_skipped_mask.detach().clone(),
        }

        return P, col_ptr
