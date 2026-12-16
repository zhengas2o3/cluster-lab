# cluster-lab

[![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Zero dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](#installation)

A small, dependency-free command-line tool and Python library for
**clustering analysis** of numeric CSV data: k-means, agglomerative
hierarchical clustering, DBSCAN, cluster-validity metrics
(silhouette, Davies–Bouldin, Calinski–Harabasz), elbow analysis, and a
synthetic Gaussian-blob generator for demos and benchmarks.

Everything is implemented from scratch in pure Python standard library —
no NumPy or scikit-learn to install. That makes it handy for teaching,
quick exploratory checks, CI jobs, and environments where a heavy ML
stack is not available. Results are deterministic for a fixed seed.

## Features

- **K-means done properly** — k-means++ seeding, multiple restarts
  (`--n-init`, lowest inertia wins), Lloyd iterations, and documented
  empty-cluster handling (the farthest point from its centroid is moved
  into the empty cluster). Reports inertia (WCSS), centroids, cluster
  sizes and iteration count. Labels are ordered by centroid coordinates
  so output is stable across seeds that find the same partition.
- **Hierarchical clustering** — single, complete and average (UPGMA)
  linkage with the full merge history (dendrogram steps with distances
  and sizes), cut by cluster count (`-k`) or merge distance
  (`--threshold`). Ties are broken deterministically by cluster id.
- **DBSCAN** — `eps` (inclusive) and `min_samples` (counting the point
  itself), with core / border / noise breakdown; noise is label `-1`.
  A border point reachable from two clusters joins the one discovered
  first.
- **Validity metrics** — per-sample and mean silhouette (singleton
  clusters score 0 by convention), Davies–Bouldin index and
  Calinski–Harabasz index, printed with every analysis and included in
  JSON output. DBSCAN metrics are computed over non-noise points.
- **Elbow analysis** — inertia and silhouette for `k = 1..K` with an
  ASCII inertia bar chart, to help choose `k`.
- **Synthetic data generator** — seeded Gaussian blobs (centres uniform
  in `[-spread, spread]`, points split as evenly as possible across
  centres, shuffled), with an optional true-label column.
- **CSV in, text/JSON out** — header row required, feature selection
  with `--features a,b,c`, a label column dropped with `--label`,
  input from a file or stdin (`-`), `--standardize` for z-scoring
  (population standard deviation; constant columns become zeros), and
  `--json` on every analysis subcommand. Non-numeric, ragged or empty
  input fails with a clear error naming the row and column.

## Installation

```bash
git clone https://github.com/zhengas2o3/cluster-lab.git
cd cluster-lab
pip install .
```

Or simply run it from the checkout without installing:

```bash
python3 -m cluster_lab --help
```

## Quickstart

Generate a synthetic dataset (300 samples, 3 Gaussian blobs in 2-D),
then cluster it with k-means. The `label` column holds the true blob
assignment, so it is dropped from the features with `--label`:

```bash
cluster-lab generate --n 300 --centers 3 --seed 42 -o demo.csv
cluster-lab kmeans demo.csv --label label -k 3
```

```text
wrote 300 sample(s) x 2 feature(s) from 3 centre(s) (std=1, seed=42) to demo.csv
samples: 300  features: 2  k: 3  standardized: no
inertia (WCSS): 604.828429  iterations: 2 (best of 10 restart(s), seed=42)

cluster  size          x1          x2
      0   100     -4.4513     -5.5270
      1   100      2.9560     -9.4111
      2   100      4.6912      3.5108

silhouette:        0.808886
davies-bouldin:    0.267997
calinski-harabasz: 3316.279449
```

K-means recovers the three blobs exactly (100 points each). If you did
not know `k` in advance, the elbow analysis shows inertia collapsing
and silhouette peaking at `k = 3`:

```bash
cluster-lab elbow demo.csv --label label --k-max 6
```

```text
samples: 300  features: 2  standardized: no

  k        inertia  silhouette
  1     14111.7651         n/a  ########################################
  2      4102.5122      0.6893  ############
  3       604.8284      0.8089  ##
  4      520.7786      0.6530  #
  5      448.8055      0.4838  #
  6      378.5398      0.3309  #
```

DBSCAN finds the same three clusters without being told `k`:

```bash
cluster-lab dbscan demo.csv --label label --eps 1.5 --min-samples 5
```

```text
samples: 300  features: 2  eps: 1.5  min_samples: 5  standardized: no
clusters: 3  sizes: [100, 100, 100]
core: 297  border: 3  noise: 0
metrics (excluding noise):
silhouette:        0.808886
davies-bouldin:    0.267997
calinski-harabasz: 3316.279449
```

And hierarchical clustering prints the whole merge history (here on six
1-D points `0, 1, 4, 6, 10, 11`; leaves are `0..5`, merge step `s`
creates node `6 + s`):

```bash
cluster-lab hierarchical small.csv --linkage average -k 3 --labels
```

```text
samples: 6  features: 1  linkage: average  standardized: no

 step   left  right     distance  new size
    0      0      1     1.000000         2
    1      4      5     1.000000         2
    2      2      3     2.000000         2
    3      6      8     4.500000         4
    4      7      9     7.750000         6

cut at k=3: cluster sizes [2, 2, 2]
silhouette:        0.694577
davies-bouldin:    0.313131
calinski-harabasz: 50.166667
labels: 0,0,1,1,2,2
```

Add `--json` to any analysis subcommand for machine-readable output
(including per-point labels and, for hierarchical clustering, the full
merge list with member indices).

## Subcommand reference

All analysis subcommands take an input CSV path (or `-` for stdin) and
share these options:

| Option | Meaning |
|---|---|
| `--label COL` | drop column `COL` from the features (e.g. a true-label column) |
| `--features A,B,C` | use only these feature columns, in this order |
| `--standardize` | z-score each feature first (population std; constant columns become 0) |
| `--json` | emit JSON instead of text |
| `--labels` | also print the per-point cluster labels (text mode) |

### `kmeans`

| Option | Default | Meaning |
|---|---|---|
| `-k`, `--clusters` | 3 | number of clusters |
| `--seed` | 42 | random seed for k-means++ |
| `--n-init` | 10 | restarts; the lowest-inertia run wins |
| `--max-iter` | 300 | maximum Lloyd iterations per restart |

### `hierarchical`

| Option | Default | Meaning |
|---|---|---|
| `--linkage` | `average` | `single`, `complete` or `average` (UPGMA) |
| `-k`, `--clusters` | 3 | cut the tree at k clusters |
| `--threshold` | — | cut at this merge distance instead of k |

### `dbscan`

| Option | Default | Meaning |
|---|---|---|
| `--eps` | 0.5 | neighbourhood radius (inclusive) |
| `--min-samples` | 5 | points within `eps`, including self, needed for a core point |

### `elbow`

| Option | Default | Meaning |
|---|---|---|
| `--k-max` | 10 | largest k to evaluate (inertia + silhouette for k ≥ 2) |
| `--seed` | 42 | random seed for k-means++ |
| `--n-init` | 10 | k-means restarts per k |

### `generate`

| Option | Default | Meaning |
|---|---|---|
| `--n` | 300 | number of samples |
| `--centers` | 3 | number of blob centres |
| `--dim` | 2 | feature dimension |
| `--std` | 1.0 | per-blob standard deviation |
| `--spread` | 10 | centres are drawn uniformly from `[-spread, spread]` |
| `--seed` | 42 | random seed |
| `--no-label` | — | omit the true-label column (included by default) |
| `-o`, `--output` | stdout | output CSV file |

## Library use

```python
from cluster_lab import kmeans, dbscan, hierarchical, silhouette_score

result = kmeans([[0], [1], [10], [11]], k=2, seed=42)
result.labels     # [0, 0, 1, 1]
result.centroids  # [[0.5], [10.5]]
result.inertia    # 1.0

labels = hierarchical([[0], [1], [4], [6]], "average").labels_for_k(2)
silhouette_score([[0], [2], [10], [12]], [0, 0, 1, 1])  # 79/99 ≈ 0.798
```

## Conventions and edge cases

- Distances are Euclidean throughout.
- Standardisation uses the **population** standard deviation (ddof=0).
- K-means labels are ordered by centroid coordinates; hierarchical
  labels by each cluster's smallest member index; DBSCAN labels by
  discovery order, with noise as `-1`.
- A singleton cluster has silhouette 0, so an all-singleton labelling
  scores 0.0. Metrics for a single cluster are undefined and raise
  `ClusterError` (the CLI prints `n/a`).
- Davies–Bouldin with coincident centroids and positive scatter is
  `inf`; Calinski–Harabasz with zero within-cluster dispersion (and
  `k < n`) is `inf`. In JSON these are emitted as the string `"inf"`
  so the output stays valid JSON.
- The exact algorithms are O(n²) in memory/time for the pairwise
  distance matrix (hierarchical, DBSCAN, silhouette), which is fine
  for the small-to-medium CSVs this tool targets.

## Project structure

```text
cluster-lab/
├── cluster_lab/
│   ├── __init__.py    # public API exports
│   ├── __main__.py    # python -m cluster_lab
│   ├── core.py        # algorithms, metrics, CSV I/O, blob generator
│   └── cli.py         # argparse CLI (kmeans/hierarchical/dbscan/elbow/generate)
├── tests/
│   └── test_cluster_lab.py
├── pyproject.toml
├── README.md
└── LICENSE
```

## Roadmap

- Ward linkage and a text dendrogram rendering.
- Mini-batch k-means for larger inputs.
- Gap statistic and BIC-style model selection alongside the elbow plot.
- Optional distance metrics (Manhattan, cosine).

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Ruizhao Zheng.
