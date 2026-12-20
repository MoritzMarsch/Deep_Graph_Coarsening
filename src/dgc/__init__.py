"""Train and use Deep Graph Coarsening on connected undirected graphs."""

from .api import Coarsening, build_model, coarsen, fit, prepare_graph
from .baselines import BASELINES, coarsen_baseline

__all__ = [
    "BASELINES", "Coarsening", "build_model", "coarsen", "coarsen_baseline",
    "fit", "prepare_graph",
]
