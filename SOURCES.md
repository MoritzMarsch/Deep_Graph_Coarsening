# Sources and scope

- The two own model implementations in src/dgc/_models come from the
  original Gumbel-Softmax STE and forest mask variants used for the spectral
  experiments. The package calls them through a small inference and training
  API. They do not require the experiment repository.
- Heavy Edge, Algebraic JC, Affinity GS, Variation Edges, and Variation
  Neighborhoods use [Andreas Loukas's reference implementation](https://github.com/loukasa/graph-coarsening)
  (Apache-2.0, exact revision pinned in pyproject.toml). The adapter provides
  compatibility for NumPy and SciPy aliases removed since that release.
- The Kron adapter calls [PyGSP](https://github.com/epfl-lts2/pygsp) on a seeded
  subset of retained nodes to compute a Schur complement. It is not the generic
  Loukas matching call with the name "kron" used in the archived benchmark.
- [GOREN](https://github.com/Chen-Cai-OSU/GraphCoarsening) (revision
  e45450fb2e47438558a040ced400d6d876d73e2f) learns coarse edge weights, not the
  contraction partition. [KGC and KGC(A)](https://github.com/ychen-stat-ml/GW-Graph-Coarsening)
  come from the authors' ICML 2023 implementation. Neither is bundled.

No external source tree is redistributed. The MIT license covers this
repository's own code, not its dependencies.
