"""Core clustering algorithms for cluster-lab (pure standard library).

Implements, from scratch:

* k-means with k-means++ seeding, multiple restarts and Lloyd iterations;
* agglomerative hierarchical clustering (single / complete / average
  linkage) with a full merge history and tree cutting;
* DBSCAN density clustering;
* cluster-validity metrics: silhouette, Davies-Bouldin, Calinski-Harabasz;
* elbow analysis (inertia and silhouette versus ``k``);
* synthetic Gaussian-blob generation and numeric CSV I/O.

Conventions worth knowing
-------------------------
* Distances are Euclidean throughout.
* Standardisation uses the *population* standard deviation (ddof=0);
  a zero-variance column becomes all zeros instead of dividing by zero.
* K-means labels are remapped so clusters are ordered by their centroid
  coordinates (lexicographic), which makes output stable across seeds
  that find the same partition.  Hierarchical labels are ordered by the
  smallest member index of each cluster.  DBSCAN labels follow discovery
  order (scanning points by index); noise is ``-1``.
* A singleton cluster gets silhouette ``0`` (the usual convention), so
  the silhouette of an all-singleton labelling is ``0.0``.  A single
  cluster has no silhouette / Davies-Bouldin / Calinski-Harabasz value
  and raises :class:`ClusterError`.
"""

from __future__ import annotations

import csv
import math
import random
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "ClusterError",
    "CSVData",
    "KMeansResult",
    "Merge",
    "HierarchicalResult",
    "DBSCANResult",
    "ElbowPoint",
    "euclidean",
    "squared_euclidean",
    "read_csv_data",
    "write_csv_data",
    "standardize",
    "kmeans",
    "hierarchical",
    "cut_tree",
    "dbscan",
    "silhouette_samples",
    "silhouette_score",
    "davies_bouldin_index",
    "calinski_harabasz_index",
    "elbow_analysis",
    "generate_blobs",
]


class ClusterError(ValueError):
    """Raised for invalid input data or invalid clustering parameters."""


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def squared_euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(squared_euclidean(a, b))


def _validate_data(data: Sequence[Sequence[float]]) -> List[List[float]]:
    """Return ``data`` as a list of float rows, or raise ClusterError."""
    rows = [[float(v) for v in row] for row in data]
    if not rows:
        raise ClusterError("data is empty: at least one sample is required")
    dim = len(rows[0])
    if dim == 0:
        raise ClusterError("data has no features")
    for i, row in enumerate(rows):
        if len(row) != dim:
            raise ClusterError(
                "ragged data: row 0 has %d feature(s) but row %d has %d"
                % (dim, i, len(row))
            )
        for v in row:
            if not math.isfinite(v):
                raise ClusterError("data contains a non-finite value")
    return rows


def _distance_matrix(rows: List[List[float]]) -> List[List[float]]:
    n = len(rows)
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = euclidean(rows[i], rows[j])
            dist[i][j] = d
            dist[j][i] = d
    return dist


def _group_indices(labels: Sequence[int]) -> Dict[int, List[int]]:
    groups: Dict[int, List[int]] = {}
    for idx, lab in enumerate(labels):
        groups.setdefault(lab, []).append(idx)
    return groups


def _centroid(rows: List[List[float]], members: Sequence[int]) -> List[float]:
    dim = len(rows[0])
    return [sum(rows[i][j] for i in members) / len(members) for j in range(dim)]


# ---------------------------------------------------------------------------
# CSV input / output
# ---------------------------------------------------------------------------

@dataclass
class CSVData:
    feature_names: List[str]
    rows: List[List[float]]
    label_name: Optional[str] = None
    label_values: Optional[List[str]] = None


def read_csv_data(
    path: str,
    label: Optional[str] = None,
    features: Optional[Sequence[str]] = None,
) -> CSVData:
    """Read numeric CSV data with a header row.

    ``path`` may be ``"-"`` to read from stdin.  ``label`` names a column
    to drop from the features (its raw string values are returned);
    ``features`` restricts the feature columns to the named subset, in
    the given order.  Non-numeric cells, ragged rows and empty input
    raise :class:`ClusterError` with the offending location.
    """
    if path == "-":
        text = sys.stdin.read()
        lines = text.splitlines()
    else:
        try:
            with open(path, "r", newline="", encoding="utf-8-sig") as fh:
                lines = fh.read().splitlines()
        except OSError as exc:
            raise ClusterError("cannot read %s: %s" % (path, exc.strerror or exc))

    reader = csv.reader(lines)
    records = [rec for rec in reader if rec and any(c.strip() for c in rec)]
    if not records:
        raise ClusterError("input is empty: expected a header row and data rows")

    header = [h.strip() for h in records[0]]
    if any(not h for h in header):
        raise ClusterError("header contains an empty column name")
    if len(set(header)) != len(header):
        raise ClusterError("header contains duplicate column names: %s" % header)
    if len(records) < 2:
        raise ClusterError("input has a header but no data rows")

    if label is not None and label not in header:
        raise ClusterError(
            "label column %r not found; available columns: %s"
            % (label, ", ".join(header))
        )
    if features is not None:
        features = list(features)
        if not features:
            raise ClusterError("no feature columns selected")
        for name in features:
            if name not in header:
                raise ClusterError(
                    "feature column %r not found; available columns: %s"
                    % (name, ", ".join(header))
                )
        if label is not None and label in features:
            raise ClusterError(
                "column %r cannot be both a feature and the label" % label
            )
        feature_names = features
    else:
        feature_names = [h for h in header if h != label]
    if not feature_names:
        raise ClusterError("no feature columns left after dropping the label")

    col_index = {name: header.index(name) for name in feature_names}
    label_index = header.index(label) if label is not None else None

    rows: List[List[float]] = []
    label_values: Optional[List[str]] = [] if label is not None else None
    for r, rec in enumerate(records[1:], start=2):  # 1-based, header is row 1
        if len(rec) != len(header):
            raise ClusterError(
                "ragged row %d: expected %d field(s), found %d"
                % (r, len(header), len(rec))
            )
        row: List[float] = []
        for name in feature_names:
            cell = rec[col_index[name]].strip()
            try:
                value = float(cell)
            except ValueError:
                raise ClusterError(
                    "non-numeric value %r at row %d, column %r" % (cell, r, name)
                )
            if not math.isfinite(value):
                raise ClusterError(
                    "non-finite value %r at row %d, column %r" % (cell, r, name)
                )
            row.append(value)
        rows.append(row)
        if label_values is not None:
            label_values.append(rec[label_index].strip())
    return CSVData(feature_names, rows, label, label_values)


def write_csv_data(
    path: Optional[str],
    feature_names: Sequence[str],
    rows: Sequence[Sequence[float]],
    label_name: Optional[str] = None,
    label_values: Optional[Sequence[object]] = None,
) -> None:
    """Write rows as CSV to ``path`` (or stdout when ``path`` is None/"-")."""
    header = list(feature_names) + ([label_name] if label_name else [])
    if path is None or path == "-":
        fh = sys.stdout
        close = False
    else:
        fh = open(path, "w", newline="", encoding="utf-8")
        close = True
    try:
        writer = csv.writer(fh)
        writer.writerow(header)
        for i, row in enumerate(rows):
            record = ["%.6f" % v for v in row]
            if label_name:
                record.append(str(label_values[i]))  # type: ignore[index]
            writer.writerow(record)
    finally:
        if close:
            fh.close()


# ---------------------------------------------------------------------------
# Standardisation
# ---------------------------------------------------------------------------

def standardize(
    data: Sequence[Sequence[float]],
) -> Tuple[List[List[float]], List[float], List[float]]:
    """Z-score each column using the population std (ddof=0).

    Returns ``(scaled_rows, means, stds)``.  A zero-variance column is
    mapped to all zeros (its reported std stays ``0.0``).
    """
    rows = _validate_data(data)
    n = len(rows)
    dim = len(rows[0])
    means = [sum(r[j] for r in rows) / n for j in range(dim)]
    stds = [
        math.sqrt(sum((r[j] - means[j]) ** 2 for r in rows) / n) for j in range(dim)
    ]
    scaled = [
        [
            (r[j] - means[j]) / stds[j] if stds[j] > 0 else 0.0
            for j in range(dim)
        ]
        for r in rows
    ]
    return scaled, means, stds


# ---------------------------------------------------------------------------
# K-means
# ---------------------------------------------------------------------------

@dataclass
class KMeansResult:
    labels: List[int]
    centroids: List[List[float]]
    inertia: float
    n_iter: int
    cluster_sizes: List[int]
    k: int


def _kmeans_plus_plus(
    rows: List[List[float]], k: int, rng: random.Random
) -> List[List[float]]:
    n = len(rows)
    centers = [list(rows[rng.randrange(n)])]
    closest_sq = [squared_euclidean(r, centers[0]) for r in rows]
    while len(centers) < k:
        total = sum(closest_sq)
        if total <= 0.0:
            # Every point coincides with a chosen centre (duplicates):
            # fall back to a uniform pick.
            idx = rng.randrange(n)
        else:
            threshold = rng.random() * total
            cumulative = 0.0
            idx = n - 1
            for i, d2 in enumerate(closest_sq):
                cumulative += d2
                if cumulative >= threshold:
                    idx = i
                    break
        centers.append(list(rows[idx]))
        for i, r in enumerate(rows):
            d2 = squared_euclidean(r, centers[-1])
            if d2 < closest_sq[i]:
                closest_sq[i] = d2
    return centers


def _assign(
    rows: List[List[float]],
    centroids: List[List[float]],
    previous: Optional[List[int]],
) -> List[int]:
    labels = []
    for i, row in enumerate(rows):
        dists = [squared_euclidean(row, c) for c in centroids]
        best = min(range(len(centroids)), key=lambda j: (dists[j], j))
        # Tie-keep: if the previous cluster is exactly as close as the
        # best one, stay put.  This stabilises duplicate points (where
        # several centroids coincide) instead of oscillating.
        if previous is not None and dists[previous[i]] == dists[best]:
            best = previous[i]
        labels.append(best)
    return labels


def _fix_empty_clusters(
    rows: List[List[float]], labels: List[int], k: int
) -> List[int]:
    """Fill empty clusters by stealing the farthest point from a big cluster.

    For each empty cluster, the point with the largest distance to its
    own centroid (among clusters with at least two members) is moved
    into it.  Ties go to the lowest point index.
    """
    labels = list(labels)
    while True:
        groups = _group_indices(labels)
        empty = [c for c in range(k) if c not in groups]
        if not empty:
            return labels
        centroids = {
            c: _centroid(rows, members) for c, members in groups.items()
        }
        target = empty[0]
        best_idx, best_d2 = -1, -1.0
        for i, row in enumerate(rows):
            if len(groups[labels[i]]) < 2:
                continue
            d2 = squared_euclidean(row, centroids[labels[i]])
            if d2 > best_d2:
                best_idx, best_d2 = i, d2
        if best_idx < 0:  # cannot happen when k <= n, but stay safe
            return labels
        labels[best_idx] = target


def _kmeans_single_run(
    rows: List[List[float]], k: int, rng: random.Random, max_iter: int
) -> Tuple[List[int], List[List[float]], float, int]:
    centroids = _kmeans_plus_plus(rows, k, rng)
    labels: Optional[List[int]] = None
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        new_labels = _assign(rows, centroids, labels)
        new_labels = _fix_empty_clusters(rows, new_labels, k)
        if new_labels == labels:
            break
        labels = new_labels
        groups = _group_indices(labels)
        centroids = [_centroid(rows, groups[c]) for c in range(k)]
    assert labels is not None
    groups = _group_indices(labels)
    centroids = [_centroid(rows, groups[c]) for c in range(k)]
    inertia = sum(
        squared_euclidean(row, centroids[labels[i]]) for i, row in enumerate(rows)
    )
    return labels, centroids, inertia, n_iter


def kmeans(
    data: Sequence[Sequence[float]],
    k: int,
    seed: Optional[int] = 42,
    n_init: int = 10,
    max_iter: int = 300,
) -> KMeansResult:
    """K-means clustering with k-means++ seeding and ``n_init`` restarts.

    The restart with the lowest inertia (within-cluster sum of squares)
    wins.  A fixed ``seed`` makes the whole procedure deterministic.
    Labels are remapped so clusters are ordered by centroid coordinates.
    """
    rows = _validate_data(data)
    n = len(rows)
    if k < 1:
        raise ClusterError("k must be at least 1, got %d" % k)
    if k > n:
        raise ClusterError("k (%d) cannot exceed the number of samples (%d)" % (k, n))
    if n_init < 1:
        raise ClusterError("n_init must be at least 1, got %d" % n_init)
    if max_iter < 1:
        raise ClusterError("max_iter must be at least 1, got %d" % max_iter)

    rng = random.Random(seed)
    best: Optional[Tuple[List[int], List[List[float]], float, int]] = None
    for _ in range(n_init):
        result = _kmeans_single_run(rows, k, rng, max_iter)
        if best is None or result[2] < best[2]:
            best = result
    labels, centroids, inertia, n_iter = best  # type: ignore[misc]

    order = sorted(range(k), key=lambda c: centroids[c])
    remap = {old: new for new, old in enumerate(order)}
    labels = [remap[lab] for lab in labels]
    centroids = [centroids[old] for old in order]
    sizes = [labels.count(c) for c in range(k)]
    return KMeansResult(labels, centroids, inertia, n_iter, sizes, k)


# ---------------------------------------------------------------------------
# Hierarchical agglomerative clustering
# ---------------------------------------------------------------------------

@dataclass
class Merge:
    """One agglomerative merge.  Leaves are ``0..n-1``; the node created
    by merge step ``s`` (0-based) gets id ``n + s``."""

    left: int
    right: int
    distance: float
    size: int
    members: List[int] = field(default_factory=list)


@dataclass
class HierarchicalResult:
    merges: List[Merge]
    linkage: str
    n_samples: int

    def labels_for_k(self, k: int) -> List[int]:
        return cut_tree(self.merges, self.n_samples, k=k)

    def labels_for_threshold(self, threshold: float) -> List[int]:
        return cut_tree(self.merges, self.n_samples, threshold=threshold)


def _linkage_distance(
    dist: List[List[float]],
    members_a: List[int],
    members_b: List[int],
    linkage: str,
) -> float:
    pair = [dist[i][j] for i in members_a for j in members_b]
    if linkage == "single":
        return min(pair)
    if linkage == "complete":
        return max(pair)
    return sum(pair) / len(pair)  # average (UPGMA)


def hierarchical(
    data: Sequence[Sequence[float]], linkage: str = "average"
) -> HierarchicalResult:
    """Agglomerative clustering; returns the full merge history.

    Ties are broken deterministically by cluster id, so repeated runs
    on the same data give identical dendrograms.
    """
    rows = _validate_data(data)
    if linkage not in ("single", "complete", "average"):
        raise ClusterError(
            "linkage must be 'single', 'complete' or 'average', got %r" % linkage
        )
    n = len(rows)
    dist = _distance_matrix(rows)
    members: Dict[int, List[int]] = {i: [i] for i in range(n)}
    merges: List[Merge] = []
    next_id = n
    while len(members) > 1:
        ids = sorted(members)
        best_pair: Optional[Tuple[int, int]] = None
        best_d = math.inf
        for a_pos in range(len(ids)):
            for b_pos in range(a_pos + 1, len(ids)):
                a, b = ids[a_pos], ids[b_pos]
                d = _linkage_distance(dist, members[a], members[b], linkage)
                if d < best_d:
                    best_d, best_pair = d, (a, b)
        a, b = best_pair  # type: ignore[misc]
        merged = sorted(members.pop(a) + members.pop(b))
        merges.append(Merge(a, b, best_d, len(merged), merged))
        members[next_id] = merged
        next_id += 1
    return HierarchicalResult(merges, linkage, n)


def cut_tree(
    merges: Sequence[Merge],
    n_samples: int,
    k: Optional[int] = None,
    threshold: Optional[float] = None,
) -> List[int]:
    """Cut a merge history into flat labels, by cluster count or distance.

    With ``threshold``, only merges whose distance is ``<= threshold``
    are applied.  Labels are ordered by each cluster's smallest member.
    """
    if (k is None) == (threshold is None):
        raise ClusterError("exactly one of k or threshold must be given")
    if k is not None and not 1 <= k <= n_samples:
        raise ClusterError(
            "k must be between 1 and %d, got %d" % (n_samples, k)
        )
    clusters: Dict[int, List[int]] = {i: [i] for i in range(n_samples)}
    for step, merge in enumerate(merges):
        if k is not None and len(clusters) <= k:
            break
        if threshold is not None and merge.distance > threshold:
            break
        merged = sorted(clusters.pop(merge.left) + clusters.pop(merge.right))
        clusters[n_samples + step] = merged
    ordered = sorted(clusters.values(), key=lambda members: members[0])
    labels = [0] * n_samples
    for lab, members in enumerate(ordered):
        for i in members:
            labels[i] = lab
    return labels


# ---------------------------------------------------------------------------
# DBSCAN
# ---------------------------------------------------------------------------

@dataclass
class DBSCANResult:
    labels: List[int]          # -1 = noise
    core_indices: List[int]
    border_indices: List[int]
    noise_indices: List[int]
    n_clusters: int
    cluster_sizes: List[int]
    eps: float
    min_samples: int


def dbscan(
    data: Sequence[Sequence[float]], eps: float = 0.5, min_samples: int = 5
) -> DBSCANResult:
    """DBSCAN density clustering.

    A point is *core* when at least ``min_samples`` points (including
    itself) lie within distance ``eps`` (inclusive).  Non-core points
    reachable from a core point are *border* points; the rest are noise
    (label ``-1``).  A border point reachable from two clusters joins
    the one discovered first when scanning points by index.
    """
    rows = _validate_data(data)
    if eps < 0:
        raise ClusterError("eps must be non-negative, got %r" % eps)
    if min_samples < 1:
        raise ClusterError("min_samples must be at least 1, got %d" % min_samples)
    n = len(rows)
    neighbors = [
        [j for j in range(n) if euclidean(rows[i], rows[j]) <= eps]
        for i in range(n)
    ]
    is_core = [len(neighbors[i]) >= min_samples for i in range(n)]

    labels: List[Optional[int]] = [None] * n
    cluster_id = 0
    for i in range(n):
        if labels[i] is not None or not is_core[i]:
            continue
        # Expand a new cluster from core point i (breadth-first).
        labels[i] = cluster_id
        queue = list(neighbors[i])
        seen = set(queue)
        while queue:
            j = queue.pop(0)
            if labels[j] is None:
                labels[j] = cluster_id
                if is_core[j]:
                    for m in neighbors[j]:
                        if m not in seen:
                            seen.add(m)
                            queue.append(m)
        cluster_id += 1

    final = [lab if lab is not None else -1 for lab in labels]
    core = [i for i in range(n) if is_core[i]]
    border = [i for i in range(n) if not is_core[i] and final[i] != -1]
    noise = [i for i in range(n) if final[i] == -1]
    sizes = [final.count(c) for c in range(cluster_id)]
    return DBSCANResult(
        final, core, border, noise, cluster_id, sizes, eps, min_samples
    )


# ---------------------------------------------------------------------------
# Validity metrics
# ---------------------------------------------------------------------------

def _check_metric_labels(
    rows: List[List[float]], labels: Sequence[int], name: str
) -> Dict[int, List[int]]:
    if len(labels) != len(rows):
        raise ClusterError(
            "%s: %d labels for %d samples" % (name, len(labels), len(rows))
        )
    groups = _group_indices(labels)
    if len(groups) < 2:
        raise ClusterError("%s is undefined for a single cluster" % name)
    return groups


def silhouette_samples(
    data: Sequence[Sequence[float]], labels: Sequence[int]
) -> List[float]:
    """Per-sample silhouette values in ``[-1, 1]``.

    Singleton clusters score ``0`` by convention, as do points whose
    mean intra- and nearest-cluster distances are both zero.
    """
    rows = _validate_data(data)
    groups = _check_metric_labels(rows, labels, "silhouette")
    dist = _distance_matrix(rows)
    samples = []
    for i in range(len(rows)):
        own = groups[labels[i]]
        if len(own) == 1:
            samples.append(0.0)
            continue
        a = sum(dist[i][j] for j in own if j != i) / (len(own) - 1)
        b = min(
            sum(dist[i][j] for j in members) / len(members)
            for lab, members in groups.items()
            if lab != labels[i]
        )
        denom = max(a, b)
        samples.append((b - a) / denom if denom > 0 else 0.0)
    return samples


def silhouette_score(data: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    samples = silhouette_samples(data, labels)
    return sum(samples) / len(samples)


def davies_bouldin_index(
    data: Sequence[Sequence[float]], labels: Sequence[int]
) -> float:
    """Davies-Bouldin index (lower is better).

    Mean over clusters of the worst ratio ``(S_i + S_j) / M_ij``, where
    ``S`` is the mean distance to the cluster centroid and ``M`` the
    distance between centroids.  Coincident centroids with positive
    scatter give ``inf``; perfectly coincident point clusters give 0.
    """
    rows = _validate_data(data)
    groups = _check_metric_labels(rows, labels, "Davies-Bouldin index")
    labs = sorted(groups)
    centroids = {lab: _centroid(rows, groups[lab]) for lab in labs}
    scatter = {
        lab: sum(euclidean(rows[i], centroids[lab]) for i in groups[lab])
        / len(groups[lab])
        for lab in labs
    }
    total = 0.0
    for a in labs:
        worst = 0.0
        for b in labs:
            if a == b:
                continue
            m = euclidean(centroids[a], centroids[b])
            if m == 0.0:
                ratio = math.inf if scatter[a] + scatter[b] > 0 else 0.0
            else:
                ratio = (scatter[a] + scatter[b]) / m
            worst = max(worst, ratio)
        total += worst
    return total / len(labs)


def calinski_harabasz_index(
    data: Sequence[Sequence[float]], labels: Sequence[int]
) -> float:
    """Calinski-Harabasz index (higher is better): ``[B/(k-1)] / [W/(n-k)]``

    with ``B`` / ``W`` the between- / within-cluster dispersions.
    Undefined when every point is its own cluster (``k == n``); zero
    within-cluster dispersion with ``k < n`` gives ``inf``.
    """
    rows = _validate_data(data)
    groups = _check_metric_labels(rows, labels, "Calinski-Harabasz index")
    n, k = len(rows), len(groups)
    if k == n:
        raise ClusterError(
            "Calinski-Harabasz index is undefined when every point is "
            "its own cluster"
        )
    overall = _centroid(rows, list(range(n)))
    between = 0.0
    within = 0.0
    for members in groups.values():
        centre = _centroid(rows, members)
        between += len(members) * squared_euclidean(centre, overall)
        within += sum(squared_euclidean(rows[i], centre) for i in members)
    if within == 0.0:
        return math.inf
    return (between / (k - 1)) / (within / (n - k))


# ---------------------------------------------------------------------------
# Elbow analysis
# ---------------------------------------------------------------------------

@dataclass
class ElbowPoint:
    k: int
    inertia: float
    silhouette: Optional[float]  # None for k == 1


def elbow_analysis(
    data: Sequence[Sequence[float]],
    k_max: int = 10,
    seed: Optional[int] = 42,
    n_init: int = 10,
    max_iter: int = 300,
) -> List[ElbowPoint]:
    """Inertia (and silhouette for ``k >= 2``) for ``k = 1..k_max``."""
    rows = _validate_data(data)
    if k_max < 1:
        raise ClusterError("k_max must be at least 1, got %d" % k_max)
    if k_max > len(rows):
        raise ClusterError(
            "k_max (%d) cannot exceed the number of samples (%d)"
            % (k_max, len(rows))
        )
    points = []
    for k in range(1, k_max + 1):
        result = kmeans(rows, k, seed=seed, n_init=n_init, max_iter=max_iter)
        sil = silhouette_score(rows, result.labels) if k >= 2 else None
        points.append(ElbowPoint(k, result.inertia, sil))
    return points


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def generate_blobs(
    n: int = 300,
    centers: int = 3,
    dim: int = 2,
    std: float = 1.0,
    seed: Optional[int] = 42,
    spread: float = 10.0,
) -> Tuple[List[List[float]], List[int], List[List[float]]]:
    """Generate Gaussian blobs, in the spirit of sklearn's ``make_blobs``.

    Centre coordinates are drawn uniformly from ``[-spread, spread]``;
    the ``n`` points are split as evenly as possible across centres,
    sampled as isotropic Gaussians with standard deviation ``std``, and
    shuffled.  Everything is driven by one ``random.Random(seed)``, so
    a fixed seed reproduces the dataset exactly.

    Returns ``(rows, true_labels, centre_coordinates)``.
    """
    if n < 1:
        raise ClusterError("n must be at least 1, got %d" % n)
    if centers < 1:
        raise ClusterError("centers must be at least 1, got %d" % centers)
    if dim < 1:
        raise ClusterError("dim must be at least 1, got %d" % dim)
    if std < 0:
        raise ClusterError("std must be non-negative, got %r" % std)
    if spread <= 0:
        raise ClusterError("spread must be positive, got %r" % spread)

    rng = random.Random(seed)
    centre_coords = [
        [rng.uniform(-spread, spread) for _ in range(dim)] for _ in range(centers)
    ]
    base, remainder = divmod(n, centers)
    counts = [base + (1 if i < remainder else 0) for i in range(centers)]

    rows: List[List[float]] = []
    labels: List[int] = []
    for c in range(centers):
        for _ in range(counts[c]):
            rows.append([rng.gauss(centre_coords[c][j], std) for j in range(dim)])
            labels.append(c)
    order = list(range(n))
    rng.shuffle(order)
    rows = [rows[i] for i in order]
    labels = [labels[i] for i in order]
    return rows, labels, centre_coords
