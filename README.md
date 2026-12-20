# Deep Graph Coarsening

Reference implementation of **Deep Graph Coarsening: Learning to Contract
Edges**, by Moritz Marsch, Andreas Bergmeister, and Stefanie Jegelka.

The model scores the edges of a connected graph and contracts a maximum weight
forest of the requested size. This package provides the Gumbel-Softmax
straight-through estimator and the optional forest mask.

## Install and run

Use Python 3.10--3.12 and Git for the optional classical dependencies.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[baselines,dev]'
python -m dgc.demo --baselines
python -m pytest
~~~

The demo trains on five small synthetic graphs and coarsens a sixth graph.
It runs deterministic inference, then evaluates eight perturbed forests plus
the deterministic one, and runs the classical methods and random contraction on
the same graph. No datasets are downloaded and no results are written. Without
the baseline extra, use `python -m pip install .` and `python -m dgc.demo`.
The flag `--forest-mask` switches the training rule.

## Use on your graphs

~~~python
import networkx as nx
from dgc import build_model, coarsen, coarsen_baseline, fit, prepare_graph

train = [prepare_graph(nx.barabasi_albert_graph(40, 2, seed=i)) for i in range(5)]
test = prepare_graph(nx.barabasi_albert_graph(40, 2, seed=123))
model = build_model()
history = fit(model, train, ratio=0.5, epochs=3, k=5)
model.eval()

deterministic = coarsen(model, test, ratio=0.5)
sampled = coarsen(model, test, ratio=0.5, candidates=8, epsilon=1.0, k=5, seed=42)
random = coarsen_baseline(test, method="random", ratio=0.5, seed=42)
~~~

- `prepare_graph` expects a connected simple undirected NetworkX graph. Edges
  are unweighted and node attributes are ignored. It computes a local degree
  profile and Laplacian positional encodings. Pass the same `pe_dim` to
  `prepare_graph` and `build_model`.
- Result objects contain a coarse Laplacian, the requested and achieved sizes,
  and a binary assignment of shape (fine nodes, coarse nodes). This is the
  transpose of the paper's P. Rows follow the input graph's node iteration
  order. Coarse operators use the weighted Galerkin projection.
- `candidates=0` does not evaluate an objective. Otherwise the default
  eigenerror objective needs more than k coarse nodes. Set
  `objective="quadratic"` to select by the training loss or pass a callable
  taking the assignment and fine adjacency and returning a scalar loss.
- `coarsen_baseline` accepts `random`, `heavy_edge`, `algebraic_JC`, `affinity_GS`,
  `variation_edges`, `variation_neighborhoods`, and `kron`. Contraction baselines may
  miss the requested size. Kron eliminates nodes instead: the result has no
  assignment, and `retained_nodes` indexes the retained vertices in input order.

The training function is intentionally small. It does not reproduce the
paper's dataset construction, validation selection or run schedules, and the
demo is not a benchmark. This release contains no benchmark results, datasets,
or pretrained weights. See [Sources](SOURCES.md) for the external methods.
