"""Run a small CPU example without downloading data or writing results."""

from __future__ import annotations

import argparse

import networkx as nx
import torch

from . import BASELINES, build_model, coarsen, coarsen_baseline, fit, prepare_graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", action="store_true", help="Run all classical methods.")
    parser.add_argument("--forest-mask", action="store_true", help="Train with the optional forest mask.")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    ratio, pe_dim, k = 0.5, 4, 4
    graphs = [prepare_graph(nx.barabasi_albert_graph(32, 2, seed=i), pe_dim=pe_dim) for i in range(6)]
    model = build_model(
        pe_dim=pe_dim, use_forest_mask=args.forest_mask,
        pre_out=16, pre_hidden_dims=(16,), gat_hidden=8, gat_out=16,
        gat_layers=2, gat_heads=2, edge_mlp_hidden=(16, 8),
    )
    losses = fit(model, graphs[:-1], ratio=ratio, epochs=args.epochs, k=k)
    for i, loss in enumerate(losses, start=1):
        print(f"Epoch {i}: mean quadratic training loss {loss:.4f}")

    model.eval()
    test = graphs[-1]
    for count in (0, 8):
        result = coarsen(model, test, ratio=ratio, candidates=count, k=k, seed=42)
        print(f"Learned K={count}: {result.achieved_nodes}/{result.target_nodes} coarse nodes")
    for method in (BASELINES if args.baselines else ("random",)):
        result = coarsen_baseline(test, method=method, ratio=ratio, k=k, seed=42)
        print(f"{method}: {result.achieved_nodes}/{result.target_nodes} coarse nodes")


if __name__ == "__main__":
    main()
