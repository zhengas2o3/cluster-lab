"""Command-line interface for cluster-lab."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import List, Optional, Sequence

from . import __version__
from .core import (
    ClusterError,
    calinski_harabasz_index,
    davies_bouldin_index,
    dbscan,
    elbow_analysis,
    generate_blobs,
    hierarchical,
    kmeans,
    read_csv_data,
    silhouette_score,
    standardize,
    write_csv_data,
)


def _add_input_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", help="input CSV file (header row required), or - for stdin")
    parser.add_argument(
        "--label",
        metavar="COL",
        help="name of a non-feature column to drop (e.g. a true-label column)",
    )
    parser.add_argument(
        "--features",
        metavar="A,B,C",
        help="comma-separated feature columns to use (default: all except --label)",
    )
    parser.add_argument(
        "--standardize",
        action="store_true",
        help="z-score each feature first (population std; constant columns become 0)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")


def _load(args) -> tuple:
    features = None
    if getattr(args, "features", None):
        features = [f.strip() for f in args.features.split(",") if f.strip()]
    data = read_csv_data(args.input, label=args.label, features=features)
    rows = data.rows
    if args.standardize:
        rows, _, _ = standardize(rows)
    return data.feature_names, rows


def _metrics(rows, labels) -> dict:
    """Validity metrics, with None where a metric is undefined."""
    out = {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    distinct = set(labels)
    if len(distinct) < 2:
        return out
    out["silhouette"] = silhouette_score(rows, labels)
    out["davies_bouldin"] = davies_bouldin_index(rows, labels)
    if len(distinct) < len(rows):
        out["calinski_harabasz"] = calinski_harabasz_index(rows, labels)
    return out


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    if math.isinf(value):
        return "inf"
    return "%.6f" % value


def _print_metrics(metrics: dict) -> None:
    print("silhouette:        %s" % _fmt(metrics["silhouette"]))
    print("davies-bouldin:    %s" % _fmt(metrics["davies_bouldin"]))
    print("calinski-harabasz: %s" % _fmt(metrics["calinski_harabasz"]))


def _jsonable(value):
    """Replace non-finite floats with strings so JSON stays valid."""
    if isinstance(value, float) and not math.isfinite(value):
        return "inf" if value > 0 else "-inf"
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _emit(payload: dict) -> None:
    print(json.dumps(_jsonable(payload), indent=2))


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_kmeans(args) -> int:
    names, rows = _load(args)
    result = kmeans(
        rows, args.clusters, seed=args.seed, n_init=args.n_init,
        max_iter=args.max_iter,
    )
    metrics = _metrics(rows, result.labels)
    if args.json:
        _emit({
            "command": "kmeans",
            "samples": len(rows),
            "features": names,
            "standardized": args.standardize,
            "k": result.k,
            "inertia": result.inertia,
            "n_iter": result.n_iter,
            "cluster_sizes": result.cluster_sizes,
            "centroids": result.centroids,
            "labels": result.labels,
            "metrics": metrics,
        })
        return 0
    print(
        "samples: %d  features: %d  k: %d  standardized: %s"
        % (len(rows), len(names), result.k, "yes" if args.standardize else "no")
    )
    print("inertia (WCSS): %.6f  iterations: %d (best of %d restart(s), seed=%s)"
          % (result.inertia, result.n_iter, args.n_init, args.seed))
    print()
    width = max(len(n) for n in names)
    header = "cluster  size  " + "  ".join(n.rjust(max(width, 10)) for n in names)
    print(header)
    for c, centroid in enumerate(result.centroids):
        cells = "  ".join(("%10.4f" % v).rjust(max(width, 10)) for v in centroid)
        print("%7d  %4d  %s" % (c, result.cluster_sizes[c], cells))
    print()
    _print_metrics(metrics)
    if args.labels:
        print("labels: %s" % ",".join(str(l) for l in result.labels))
    return 0


def cmd_hierarchical(args) -> int:
    names, rows = _load(args)
    result = hierarchical(rows, linkage=args.linkage)
    if args.threshold is not None:
        labels = result.labels_for_threshold(args.threshold)
        cut = {"threshold": args.threshold}
    else:
        labels = result.labels_for_k(args.clusters)
        cut = {"k": args.clusters}
    sizes = [labels.count(c) for c in range(max(labels) + 1)] if labels else []
    metrics = _metrics(rows, labels)
    if args.json:
        _emit({
            "command": "hierarchical",
            "samples": len(rows),
            "features": names,
            "standardized": args.standardize,
            "linkage": result.linkage,
            "cut": cut,
            "merges": [
                {
                    "step": step,
                    "left": m.left,
                    "right": m.right,
                    "distance": m.distance,
                    "size": m.size,
                    "members": m.members,
                }
                for step, m in enumerate(result.merges)
            ],
            "cluster_sizes": sizes,
            "labels": labels,
            "metrics": metrics,
        })
        return 0
    print(
        "samples: %d  features: %d  linkage: %s  standardized: %s"
        % (len(rows), len(names), result.linkage,
           "yes" if args.standardize else "no")
    )
    print()
    print(" step   left  right     distance  new size")
    for step, m in enumerate(result.merges):
        print("%5d  %5d  %5d  %11.6f  %8d" % (step, m.left, m.right, m.distance, m.size))
    print()
    if args.threshold is not None:
        print("cut at distance <= %g: %d cluster(s), sizes %s"
              % (args.threshold, len(sizes), sizes))
    else:
        print("cut at k=%d: cluster sizes %s" % (args.clusters, sizes))
    _print_metrics(metrics)
    if args.labels:
        print("labels: %s" % ",".join(str(l) for l in labels))
    return 0


def cmd_dbscan(args) -> int:
    names, rows = _load(args)
    result = dbscan(rows, eps=args.eps, min_samples=args.min_samples)
    # Metrics are computed over clustered (non-noise) points only.
    kept = [i for i, lab in enumerate(result.labels) if lab != -1]
    if kept and len({result.labels[i] for i in kept}) >= 2:
        metrics = _metrics(
            [rows[i] for i in kept], [result.labels[i] for i in kept]
        )
    else:
        metrics = {"silhouette": None, "davies_bouldin": None,
                   "calinski_harabasz": None}
    if args.json:
        _emit({
            "command": "dbscan",
            "samples": len(rows),
            "features": names,
            "standardized": args.standardize,
            "eps": result.eps,
            "min_samples": result.min_samples,
            "n_clusters": result.n_clusters,
            "cluster_sizes": result.cluster_sizes,
            "core_count": len(result.core_indices),
            "border_count": len(result.border_indices),
            "noise_count": len(result.noise_indices),
            "labels": result.labels,
            "metrics_excluding_noise": metrics,
        })
        return 0
    print(
        "samples: %d  features: %d  eps: %g  min_samples: %d  standardized: %s"
        % (len(rows), len(names), result.eps, result.min_samples,
           "yes" if args.standardize else "no")
    )
    print("clusters: %d  sizes: %s" % (result.n_clusters, result.cluster_sizes))
    print(
        "core: %d  border: %d  noise: %d"
        % (len(result.core_indices), len(result.border_indices),
           len(result.noise_indices))
    )
    print("metrics (excluding noise):")
    _print_metrics(metrics)
    if args.labels:
        print("labels: %s" % ",".join(str(l) for l in result.labels))
    return 0


def cmd_elbow(args) -> int:
    names, rows = _load(args)
    points = elbow_analysis(
        rows, k_max=args.k_max, seed=args.seed, n_init=args.n_init,
    )
    if args.json:
        _emit({
            "command": "elbow",
            "samples": len(rows),
            "features": names,
            "standardized": args.standardize,
            "points": [
                {"k": p.k, "inertia": p.inertia, "silhouette": p.silhouette}
                for p in points
            ],
        })
        return 0
    print(
        "samples: %d  features: %d  standardized: %s"
        % (len(rows), len(names), "yes" if args.standardize else "no")
    )
    print()
    print("  k        inertia  silhouette")
    max_inertia = max(p.inertia for p in points) or 1.0
    for p in points:
        bar = "#" * int(round(40 * p.inertia / max_inertia))
        sil = "%10.4f" % p.silhouette if p.silhouette is not None else "       n/a"
        print("%3d  %13.4f  %s  %s" % (p.k, p.inertia, sil, bar))
    return 0


def cmd_generate(args) -> int:
    rows, labels, centres = generate_blobs(
        n=args.n, centers=args.centers, dim=args.dim, std=args.std,
        seed=args.seed, spread=args.spread,
    )
    feature_names = ["x%d" % (j + 1) for j in range(args.dim)]
    label_name = None if args.no_label else "label"
    label_values = None if args.no_label else labels
    write_csv_data(args.output, feature_names, rows, label_name, label_values)
    message = (
        "wrote %d sample(s) x %d feature(s) from %d centre(s) "
        "(std=%g, seed=%s)%s"
        % (args.n, args.dim, args.centers, args.std, args.seed,
           " to %s" % args.output if args.output else "")
    )
    # Keep stdout pure CSV when no output file is given.
    print(message, file=sys.stderr if not args.output else sys.stdout)
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cluster-lab",
        description=(
            "Clustering analysis for numeric CSV data: k-means, "
            "hierarchical, DBSCAN, elbow analysis and synthetic blobs. "
            "Pure Python standard library, zero dependencies."
        ),
    )
    parser.add_argument("--version", action="version",
                        version="cluster-lab %s" % __version__)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("kmeans", help="k-means clustering (k-means++ seeding)")
    _add_input_args(p)
    p.add_argument("-k", "--clusters", type=int, default=3,
                   help="number of clusters (default: 3)")
    p.add_argument("--seed", type=int, default=42,
                   help="random seed for k-means++ (default: 42)")
    p.add_argument("--n-init", type=int, default=10,
                   help="number of restarts; lowest inertia wins (default: 10)")
    p.add_argument("--max-iter", type=int, default=300,
                   help="maximum Lloyd iterations per restart (default: 300)")
    p.add_argument("--labels", action="store_true", help="also print cluster labels")
    p.set_defaults(func=cmd_kmeans)

    p = sub.add_parser("hierarchical", help="agglomerative hierarchical clustering")
    _add_input_args(p)
    p.add_argument("--linkage", choices=["single", "complete", "average"],
                   default="average", help="linkage criterion (default: average)")
    cut = p.add_mutually_exclusive_group()
    cut.add_argument("-k", "--clusters", type=int, default=3,
                     help="cut the tree at k clusters (default: 3)")
    cut.add_argument("--threshold", type=float,
                     help="cut the tree at this merge distance instead of k")
    p.add_argument("--labels", action="store_true", help="also print cluster labels")
    p.set_defaults(func=cmd_hierarchical)

    p = sub.add_parser("dbscan", help="DBSCAN density clustering")
    _add_input_args(p)
    p.add_argument("--eps", type=float, default=0.5,
                   help="neighbourhood radius, inclusive (default: 0.5)")
    p.add_argument("--min-samples", type=int, default=5,
                   help="points (incl. self) needed for a core point (default: 5)")
    p.add_argument("--labels", action="store_true", help="also print cluster labels")
    p.set_defaults(func=cmd_dbscan)

    p = sub.add_parser("elbow", help="inertia and silhouette for k = 1..K")
    _add_input_args(p)
    p.add_argument("--k-max", type=int, default=10,
                   help="largest k to evaluate (default: 10)")
    p.add_argument("--seed", type=int, default=42,
                   help="random seed for k-means++ (default: 42)")
    p.add_argument("--n-init", type=int, default=10,
                   help="k-means restarts per k (default: 10)")
    p.set_defaults(func=cmd_elbow)

    p = sub.add_parser("generate", help="generate synthetic Gaussian blobs as CSV")
    p.add_argument("--n", type=int, default=300, help="number of samples (default: 300)")
    p.add_argument("--centers", type=int, default=3,
                   help="number of blob centres (default: 3)")
    p.add_argument("--dim", type=int, default=2, help="feature dimension (default: 2)")
    p.add_argument("--std", type=float, default=1.0,
                   help="per-blob standard deviation (default: 1.0)")
    p.add_argument("--spread", type=float, default=10.0,
                   help="centres are drawn uniformly from [-spread, spread] (default: 10)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    p.add_argument("--no-label", action="store_true",
                   help="omit the true-label column (included by default)")
    p.add_argument("-o", "--output", help="output CSV file (default: stdout)")
    p.set_defaults(func=cmd_generate)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    try:
        return args.func(args)
    except ClusterError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
