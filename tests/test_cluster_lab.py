"""Tests for cluster-lab.

Expected values in the algorithm tests are worked out by hand in the
comments, independently of the implementation.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cluster_lab import (  # noqa: E402
    ClusterError,
    calinski_harabasz_index,
    cut_tree,
    davies_bouldin_index,
    dbscan,
    elbow_analysis,
    euclidean,
    generate_blobs,
    hierarchical,
    kmeans,
    read_csv_data,
    silhouette_samples,
    silhouette_score,
    squared_euclidean,
    standardize,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run_cli(*argv, stdin=None):
    return subprocess.run(
        [sys.executable, "-m", "cluster_lab", *argv],
        capture_output=True, text=True, cwd=PROJECT_ROOT, input=stdin,
    )


class TestDistances(unittest.TestCase):
    def test_euclidean_345(self):
        self.assertAlmostEqual(euclidean([0, 0], [3, 4]), 5.0)

    def test_squared_euclidean(self):
        self.assertAlmostEqual(squared_euclidean([1, 2], [4, 6]), 25.0)

    def test_distance_to_self_is_zero(self):
        self.assertEqual(euclidean([1.5, -2.5], [1.5, -2.5]), 0.0)


class TestKMeansHandVerified(unittest.TestCase):
    def test_two_pairs_1d(self):
        # {0,1} and {10,11}: centroids 0.5 / 10.5,
        # inertia = 4 * 0.5^2 = 1.0 exactly.
        result = kmeans([[0], [1], [10], [11]], k=2, seed=1)
        self.assertEqual(result.labels, [0, 0, 1, 1])
        self.assertEqual(result.centroids, [[0.5], [10.5]])
        self.assertAlmostEqual(result.inertia, 1.0)
        self.assertEqual(result.cluster_sizes, [2, 2])

    def test_two_pairs_2d(self):
        # {(0,0),(0,2)} and {(10,0),(10,2)}: centroids (0,1) / (10,1),
        # each point is 1 away from its centroid -> inertia 4.
        result = kmeans([[0, 0], [0, 2], [10, 0], [10, 2]], k=2, seed=3)
        self.assertEqual(result.labels, [0, 0, 1, 1])
        self.assertEqual(result.centroids, [[0.0, 1.0], [10.0, 1.0]])
        self.assertAlmostEqual(result.inertia, 4.0)

    def test_k1_inertia_is_total_variance_times_n(self):
        # [0,2,4]: mean 2, inertia = 4 + 0 + 4 = 8.
        result = kmeans([[0], [2], [4]], k=1)
        self.assertEqual(result.labels, [0, 0, 0])
        self.assertEqual(result.centroids, [[2.0]])
        self.assertAlmostEqual(result.inertia, 8.0)

    def test_k_equals_n_zero_inertia(self):
        result = kmeans([[0], [5], [9]], k=3, seed=0)
        self.assertAlmostEqual(result.inertia, 0.0)
        self.assertEqual(sorted(result.cluster_sizes), [1, 1, 1])

    def test_duplicate_points_do_not_hang_or_empty(self):
        # Two identical points, k=2: empty-cluster handling must split
        # them, inertia 0, one point per cluster.
        result = kmeans([[0], [0]], k=2, seed=5)
        self.assertAlmostEqual(result.inertia, 0.0)
        self.assertEqual(result.cluster_sizes, [1, 1])

    def test_three_well_separated_groups(self):
        data = [[0], [0.2], [10], [10.2], [20], [20.2]]
        result = kmeans(data, k=3, seed=11)
        self.assertEqual(result.labels, [0, 0, 1, 1, 2, 2])
        # Each pair contributes 2 * 0.1^2 = 0.02.
        self.assertAlmostEqual(result.inertia, 0.06)

    def test_labels_ordered_by_centroid(self):
        # Input order is reversed; cluster 0 must be the low centroid.
        result = kmeans([[10], [11], [0], [1]], k=2, seed=2)
        self.assertEqual(result.labels, [1, 1, 0, 0])
        self.assertEqual(result.centroids, [[0.5], [10.5]])

    def test_inertia_matches_definition(self):
        rows, _, _ = generate_blobs(n=90, centers=3, dim=2, seed=7)
        result = kmeans(rows, k=3, seed=7)
        manual = sum(
            squared_euclidean(row, result.centroids[result.labels[i]])
            for i, row in enumerate(rows)
        )
        self.assertAlmostEqual(result.inertia, manual)

    def test_centroids_are_cluster_means(self):
        rows, _, _ = generate_blobs(n=60, centers=3, dim=3, seed=4)
        result = kmeans(rows, k=3, seed=4)
        for c in range(3):
            members = [r for r, lab in zip(rows, result.labels) if lab == c]
            for j in range(3):
                self.assertAlmostEqual(
                    result.centroids[c][j],
                    sum(m[j] for m in members) / len(members),
                )

    def test_deterministic_for_fixed_seed(self):
        rows, _, _ = generate_blobs(n=120, centers=4, dim=2, seed=9)
        first = kmeans(rows, k=4, seed=123)
        second = kmeans(rows, k=4, seed=123)
        self.assertEqual(first.labels, second.labels)
        self.assertEqual(first.inertia, second.inertia)

    def test_more_restarts_never_worse(self):
        rows, _, _ = generate_blobs(n=150, centers=5, dim=2, std=2.0, seed=3)
        one = kmeans(rows, k=5, seed=42, n_init=1)
        many = kmeans(rows, k=5, seed=42, n_init=10)
        # The first restart of the n_init=10 run is the n_init=1 run
        # (same RNG stream), so the best of 10 can only improve.
        self.assertLessEqual(many.inertia, one.inertia + 1e-12)

    def test_recovers_generated_blobs(self):
        rows, truth, _ = generate_blobs(n=300, centers=3, dim=2, std=0.5, seed=42)
        result = kmeans(rows, k=3, seed=42)
        # Agreement up to label permutation: every true group must map
        # to a single found cluster.
        for t in range(3):
            found = {result.labels[i] for i in range(300) if truth[i] == t}
            self.assertEqual(len(found), 1)

    def test_invalid_k(self):
        with self.assertRaises(ClusterError):
            kmeans([[0], [1]], k=0)
        with self.assertRaises(ClusterError):
            kmeans([[0], [1]], k=3)

    def test_invalid_n_init_and_max_iter(self):
        with self.assertRaises(ClusterError):
            kmeans([[0], [1]], k=1, n_init=0)
        with self.assertRaises(ClusterError):
            kmeans([[0], [1]], k=1, max_iter=0)

    def test_empty_and_ragged_data(self):
        with self.assertRaises(ClusterError):
            kmeans([], k=1)
        with self.assertRaises(ClusterError):
            kmeans([[0, 1], [2]], k=1)


class TestHierarchicalHandVerified(unittest.TestCase):
    # Points A=0, B=1, C=4, D=6 on a line.
    # Pairwise: AB=1, CD=2, BC=3, AC=4, BD=5, AD=6.
    # Every linkage first merges {A,B}@1 then {C,D}@2; the final merge
    # distance is min=3 (single), max=6 (complete), mean=4.5 (average).
    DATA = [[0], [1], [4], [6]]

    def test_single_linkage_merges(self):
        result = hierarchical(self.DATA, "single")
        self.assertEqual([m.distance for m in result.merges], [1.0, 2.0, 3.0])
        self.assertEqual([m.size for m in result.merges], [2, 2, 4])
        self.assertEqual(result.merges[0].members, [0, 1])
        self.assertEqual(result.merges[1].members, [2, 3])
        self.assertEqual(result.merges[2].members, [0, 1, 2, 3])

    def test_complete_linkage_merges(self):
        result = hierarchical(self.DATA, "complete")
        self.assertEqual([m.distance for m in result.merges], [1.0, 2.0, 6.0])

    def test_average_linkage_merges(self):
        result = hierarchical(self.DATA, "average")
        self.assertEqual([m.distance for m in result.merges], [1.0, 2.0, 4.5])

    def test_merge_node_ids(self):
        # Leaves 0..3, merges create nodes 4 then 5; final merge joins them.
        result = hierarchical(self.DATA, "single")
        self.assertEqual((result.merges[0].left, result.merges[0].right), (0, 1))
        self.assertEqual((result.merges[1].left, result.merges[1].right), (2, 3))
        self.assertEqual((result.merges[2].left, result.merges[2].right), (4, 5))

    def test_three_points_each_linkage(self):
        # Points 0, 2, 3: merge {2,3}@1 first; then single=min(2,3)=2,
        # complete=max=3, average=2.5.
        for linkage, expected in [("single", 2.0), ("complete", 3.0),
                                  ("average", 2.5)]:
            result = hierarchical([[0], [2], [3]], linkage)
            self.assertEqual([m.distance for m in result.merges], [1.0, expected])

    def test_2d_triangle(self):
        # (0,0), (3,0), (0,4): distances 3, 4, 5 -> merge first pair @3;
        # single then 4, complete 5, average 4.5.
        data = [[0, 0], [3, 0], [0, 4]]
        for linkage, expected in [("single", 4.0), ("complete", 5.0),
                                  ("average", 4.5)]:
            result = hierarchical(data, linkage)
            self.assertEqual(result.merges[0].members, [0, 1])
            self.assertAlmostEqual(result.merges[0].distance, 3.0)
            self.assertAlmostEqual(result.merges[1].distance, expected)

    def test_cut_at_k(self):
        result = hierarchical(self.DATA, "average")
        self.assertEqual(result.labels_for_k(1), [0, 0, 0, 0])
        self.assertEqual(result.labels_for_k(2), [0, 0, 1, 1])
        self.assertEqual(result.labels_for_k(3), [0, 0, 1, 2])
        self.assertEqual(result.labels_for_k(4), [0, 1, 2, 3])

    def test_cut_at_threshold(self):
        result = hierarchical(self.DATA, "single")  # merges at 1, 2, 3
        self.assertEqual(result.labels_for_threshold(0.5), [0, 1, 2, 3])
        self.assertEqual(result.labels_for_threshold(2.0), [0, 0, 1, 1])
        self.assertEqual(result.labels_for_threshold(3.0), [0, 0, 0, 0])

    def test_merge_distances_non_decreasing(self):
        rows, _, _ = generate_blobs(n=40, centers=3, dim=2, seed=5)
        for linkage in ("single", "complete", "average"):
            distances = [m.distance for m in hierarchical(rows, linkage).merges]
            self.assertEqual(distances, sorted(distances))

    def test_single_point(self):
        result = hierarchical([[1, 2]], "single")
        self.assertEqual(result.merges, [])
        self.assertEqual(result.labels_for_k(1), [0])

    def test_invalid_linkage_and_cut(self):
        with self.assertRaises(ClusterError):
            hierarchical(self.DATA, "ward")
        result = hierarchical(self.DATA, "single")
        with self.assertRaises(ClusterError):
            result.labels_for_k(0)
        with self.assertRaises(ClusterError):
            result.labels_for_k(5)
        with self.assertRaises(ClusterError):
            cut_tree(result.merges, 4)  # neither k nor threshold
        with self.assertRaises(ClusterError):
            cut_tree(result.merges, 4, k=2, threshold=1.0)  # both


class TestDBSCANHandVerified(unittest.TestCase):
    # Points: 0, 0.4, 0.8, 1.2 | 10, 10.4 | 20 ; eps=0.5, min_samples=3
    # (counting the point itself).  Neighbourhood sizes: 2,3,3,2,2,2,1
    # so only 0.4 and 0.8 are core; 0 and 1.2 are border; the 10/10.4
    # pair never reaches 3 neighbours, so both are noise, as is 20.
    DATA = [[0], [0.4], [0.8], [1.2], [10], [10.4], [20]]

    def test_core_border_noise(self):
        result = dbscan(self.DATA, eps=0.5, min_samples=3)
        self.assertEqual(result.labels, [0, 0, 0, 0, -1, -1, -1])
        self.assertEqual(result.core_indices, [1, 2])
        self.assertEqual(result.border_indices, [0, 3])
        self.assertEqual(result.noise_indices, [4, 5, 6])
        self.assertEqual(result.n_clusters, 1)
        self.assertEqual(result.cluster_sizes, [4])

    def test_min_samples_two_forms_second_cluster(self):
        # With min_samples=2 every point except 20 is core, and the
        # 10/10.4 pair becomes its own cluster.
        result = dbscan(self.DATA, eps=0.5, min_samples=2)
        self.assertEqual(result.labels, [0, 0, 0, 0, 1, 1, -1])
        self.assertEqual(result.core_indices, [0, 1, 2, 3, 4, 5])
        self.assertEqual(result.border_indices, [])
        self.assertEqual(result.cluster_sizes, [4, 2])

    def test_eps_is_inclusive(self):
        # Distance exactly eps counts as a neighbour.
        result = dbscan([[0], [1.0]], eps=1.0, min_samples=2)
        self.assertEqual(result.labels, [0, 0])

    def test_border_point_joins_first_cluster(self):
        # A = 0, .3, .6, .9 ; middle 1.6 ; B = 2.3, 2.6, 2.9, 3.2
        # eps=0.75, min_samples=4.  Core: .3,.6,.9 and 2.3,2.6,2.9
        # (each sees 4 points).  1.6 sees only {.9, 1.6, 2.3} = 3, so it
        # is border reachable from both clusters; it joins A, which is
        # discovered first.  0 and 3.2 are border too.
        data = [[0], [0.3], [0.6], [0.9], [1.6], [2.3], [2.6], [2.9], [3.2]]
        result = dbscan(data, eps=0.75, min_samples=4)
        self.assertEqual(result.core_indices, [1, 2, 3, 5, 6, 7])
        self.assertEqual(result.border_indices, [0, 4, 8])
        self.assertEqual(result.noise_indices, [])
        self.assertEqual(result.labels, [0, 0, 0, 0, 0, 1, 1, 1, 1])

    def test_all_noise(self):
        result = dbscan([[0], [10], [20]], eps=0.5, min_samples=2)
        self.assertEqual(result.labels, [-1, -1, -1])
        self.assertEqual(result.n_clusters, 0)
        self.assertEqual(result.cluster_sizes, [])

    def test_min_samples_one_no_noise(self):
        # Every point is core; clusters are eps-connected components.
        result = dbscan([[0], [0.4], [5]], eps=0.5, min_samples=1)
        self.assertEqual(result.labels, [0, 0, 1])
        self.assertEqual(result.noise_indices, [])

    def test_eps_zero_groups_identical_points(self):
        result = dbscan([[1], [1], [2]], eps=0.0, min_samples=2)
        self.assertEqual(result.labels, [0, 0, -1])

    def test_invalid_parameters(self):
        with self.assertRaises(ClusterError):
            dbscan([[0]], eps=-0.1)
        with self.assertRaises(ClusterError):
            dbscan([[0]], eps=0.5, min_samples=0)


class TestMetricsHandVerified(unittest.TestCase):
    # Clusters {0,2} and {10,12} on a line.
    DATA = [[0], [2], [10], [12]]
    LABELS = [0, 0, 1, 1]

    def test_silhouette_samples(self):
        # Point 0: a=2, b=(10+12)/2=11 -> (11-2)/11 = 9/11.
        # Point 2: a=2, b=(8+10)/2=9   -> 7/9.  Symmetric for 10, 12.
        samples = silhouette_samples(self.DATA, self.LABELS)
        for got, expected in zip(samples, [9 / 11, 7 / 9, 7 / 9, 9 / 11]):
            self.assertAlmostEqual(got, expected)

    def test_silhouette_score(self):
        # Mean of the above = (9/11 + 7/9) / 2 = 79/99.
        self.assertAlmostEqual(
            silhouette_score(self.DATA, self.LABELS), 79 / 99
        )

    def test_silhouette_singleton_is_zero(self):
        # {0,2} and singleton {100}: s(0)=(100-2)/100=0.98,
        # s(2)=(98-2)/98=48/49, s(100)=0 by convention.
        samples = silhouette_samples([[0], [2], [100]], [0, 0, 1])
        self.assertAlmostEqual(samples[0], 0.98)
        self.assertAlmostEqual(samples[1], 48 / 49)
        self.assertEqual(samples[2], 0.0)

    def test_silhouette_all_singletons_is_zero(self):
        self.assertEqual(silhouette_score([[0], [5], [9]], [0, 1, 2]), 0.0)

    def test_silhouette_identical_points(self):
        # a = b = 0 for every point -> 0 by convention, not NaN.
        self.assertEqual(
            silhouette_score([[1], [1], [1], [1]], [0, 0, 1, 1]), 0.0
        )

    def test_silhouette_single_cluster_raises(self):
        with self.assertRaises(ClusterError):
            silhouette_score(self.DATA, [0, 0, 0, 0])

    def test_davies_bouldin(self):
        # S1 = S2 = 1 (mean distance to centroid), M = 10 -> DB = 0.2.
        self.assertAlmostEqual(
            davies_bouldin_index(self.DATA, self.LABELS), 0.2
        )

    def test_davies_bouldin_unequal_scatter(self):
        # {0,4}: S=2, centroid 2.  {10,12}: S=1, centroid 11.  M=9.
        # DB = (2+1)/9 = 1/3.
        self.assertAlmostEqual(
            davies_bouldin_index([[0], [4], [10], [12]], [0, 0, 1, 1]), 1 / 3
        )

    def test_davies_bouldin_three_clusters(self):
        # {0,2},{10,12},{20,22}: S=1 each; worst ratio per cluster is
        # (1+1)/10 = 0.2 for all three -> DB = 0.2.
        data = [[0], [2], [10], [12], [20], [22]]
        self.assertAlmostEqual(
            davies_bouldin_index(data, [0, 0, 1, 1, 2, 2]), 0.2
        )

    def test_davies_bouldin_coincident_centroids(self):
        # Same centroid (1) but positive scatter -> inf.
        value = davies_bouldin_index([[0], [2], [0], [2]], [0, 0, 1, 1])
        self.assertTrue(math.isinf(value))

    def test_calinski_harabasz(self):
        # Overall mean 6.  B = 2*25 + 2*25 = 100, W = 4.
        # CH = [100/1] / [4/2] = 50.
        self.assertAlmostEqual(
            calinski_harabasz_index(self.DATA, self.LABELS), 50.0
        )

    def test_calinski_harabasz_three_clusters(self):
        # {0,2},{10,12},{20,22}: mean 11, B = 200+0+200 = 400, W = 6.
        # CH = [400/2] / [6/3] = 100.
        data = [[0], [2], [10], [12], [20], [22]]
        self.assertAlmostEqual(
            calinski_harabasz_index(data, [0, 0, 1, 1, 2, 2]), 100.0
        )

    def test_calinski_harabasz_zero_within_is_inf(self):
        value = calinski_harabasz_index(
            [[0], [0], [10], [10]], [0, 0, 1, 1]
        )
        self.assertTrue(math.isinf(value))

    def test_calinski_harabasz_all_singletons_raises(self):
        with self.assertRaises(ClusterError):
            calinski_harabasz_index([[0], [5]], [0, 1])

    def test_metric_label_length_mismatch(self):
        with self.assertRaises(ClusterError):
            silhouette_score(self.DATA, [0, 1])
        with self.assertRaises(ClusterError):
            davies_bouldin_index(self.DATA, [0, 0, 0, 0])


class TestElbow(unittest.TestCase):
    def test_hand_verified_curve(self):
        # Points 0,1,10,11.  k=1: mean 5.5, inertia
        # 30.25+20.25+20.25+30.25 = 101.  k=2: 1.0 (see k-means test).
        # k=3: split one pair -> 0.5.  k=4: 0.
        points = elbow_analysis([[0], [1], [10], [11]], k_max=4, seed=7)
        self.assertEqual([p.k for p in points], [1, 2, 3, 4])
        for point, expected in zip(points, [101.0, 1.0, 0.5, 0.0]):
            self.assertAlmostEqual(point.inertia, expected)
        self.assertIsNone(points[0].silhouette)  # undefined for k=1

    def test_silhouette_at_k2_hand_verified(self):
        # Labels 0,0,1,1 on 0,1,10,11: s(0)=(10.5-1)/10.5=19/21,
        # s(1)=(9.5-1)/9.5=17/19, symmetric -> mean 359/399.
        points = elbow_analysis([[0], [1], [10], [11]], k_max=2, seed=7)
        self.assertAlmostEqual(points[1].silhouette, 359 / 399)

    def test_inertia_non_increasing_on_blobs(self):
        rows, _, _ = generate_blobs(n=200, centers=3, dim=2, std=0.8, seed=42)
        points = elbow_analysis(rows, k_max=8, seed=42)
        inertias = [p.inertia for p in points]
        for earlier, later in zip(inertias, inertias[1:]):
            self.assertGreaterEqual(earlier + 1e-9, later)

    def test_invalid_k_max(self):
        with self.assertRaises(ClusterError):
            elbow_analysis([[0], [1]], k_max=0)
        with self.assertRaises(ClusterError):
            elbow_analysis([[0], [1]], k_max=3)


class TestStandardize(unittest.TestCase):
    def test_population_std(self):
        # Column [1,2,3]: mean 2, population std sqrt(2/3);
        # scaled values are -sqrt(3/2), 0, +sqrt(3/2).
        scaled, means, stds = standardize([[1], [2], [3]])
        self.assertEqual(means, [2.0])
        self.assertAlmostEqual(stds[0], math.sqrt(2 / 3))
        self.assertAlmostEqual(scaled[0][0], -math.sqrt(1.5))
        self.assertAlmostEqual(scaled[1][0], 0.0)
        self.assertAlmostEqual(scaled[2][0], math.sqrt(1.5))

    def test_zero_variance_column_becomes_zeros(self):
        scaled, means, stds = standardize([[5, 1], [5, 2], [5, 3]])
        self.assertEqual([row[0] for row in scaled], [0.0, 0.0, 0.0])
        self.assertEqual(stds[0], 0.0)
        self.assertEqual(means[0], 5.0)

    def test_scaled_columns_have_unit_population_variance(self):
        rows, _, _ = generate_blobs(n=100, centers=3, dim=3, seed=1)
        scaled, _, _ = standardize(rows)
        for j in range(3):
            mean = sum(r[j] for r in scaled) / len(scaled)
            var = sum((r[j] - mean) ** 2 for r in scaled) / len(scaled)
            self.assertAlmostEqual(mean, 0.0, places=9)
            self.assertAlmostEqual(var, 1.0, places=9)


class TestGenerate(unittest.TestCase):
    def test_deterministic_with_seed(self):
        rows_a, labels_a, _ = generate_blobs(n=50, centers=3, seed=42)
        rows_b, labels_b, _ = generate_blobs(n=50, centers=3, seed=42)
        self.assertEqual(rows_a, rows_b)
        self.assertEqual(labels_a, labels_b)

    def test_different_seed_differs(self):
        rows_a, _, _ = generate_blobs(n=50, centers=3, seed=42)
        rows_b, _, _ = generate_blobs(n=50, centers=3, seed=43)
        self.assertNotEqual(rows_a, rows_b)

    def test_counts_split_as_evenly_as_possible(self):
        # 10 points over 3 centres -> 4, 3, 3.
        _, labels, _ = generate_blobs(n=10, centers=3, seed=0)
        self.assertEqual([labels.count(i) for i in range(3)], [4, 3, 3])

    def test_shape_and_centres_within_spread(self):
        rows, labels, centres = generate_blobs(
            n=30, centers=4, dim=3, seed=2, spread=5.0
        )
        self.assertEqual(len(rows), 30)
        self.assertTrue(all(len(r) == 3 for r in rows))
        self.assertEqual(len(centres), 4)
        for centre in centres:
            for v in centre:
                self.assertTrue(-5.0 <= v <= 5.0)

    def test_zero_std_points_sit_on_centres(self):
        rows, labels, centres = generate_blobs(
            n=9, centers=3, dim=2, std=0.0, seed=6
        )
        for row, lab in zip(rows, labels):
            self.assertEqual(row, centres[lab])

    def test_invalid_parameters(self):
        for kwargs in ({"n": 0}, {"centers": 0}, {"dim": 0},
                       {"std": -1.0}, {"spread": 0.0}):
            with self.assertRaises(ClusterError):
                generate_blobs(**kwargs)


class TestCSVInput(unittest.TestCase):
    def write_csv(self, text):
        fh = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, encoding="utf-8"
        )
        fh.write(text)
        fh.close()
        self.addCleanup(os.unlink, fh.name)
        return fh.name

    def test_basic_read(self):
        path = self.write_csv("a,b\n1,2\n3,4\n")
        data = read_csv_data(path)
        self.assertEqual(data.feature_names, ["a", "b"])
        self.assertEqual(data.rows, [[1.0, 2.0], [3.0, 4.0]])
        self.assertIsNone(data.label_values)

    def test_label_column_dropped_and_returned(self):
        path = self.write_csv("a,b,label\n1,2,cat\n3,4,dog\n")
        data = read_csv_data(path, label="label")
        self.assertEqual(data.feature_names, ["a", "b"])
        self.assertEqual(data.label_values, ["cat", "dog"])

    def test_feature_subset_and_order(self):
        path = self.write_csv("a,b,c\n1,2,3\n4,5,6\n")
        data = read_csv_data(path, features=["c", "a"])
        self.assertEqual(data.feature_names, ["c", "a"])
        self.assertEqual(data.rows, [[3.0, 1.0], [6.0, 4.0]])

    def test_blank_lines_ignored(self):
        path = self.write_csv("a,b\n1,2\n\n3,4\n")
        self.assertEqual(len(read_csv_data(path).rows), 2)

    def test_non_numeric_cell(self):
        path = self.write_csv("a,b\n1,2\n3,oops\n")
        with self.assertRaises(ClusterError) as ctx:
            read_csv_data(path)
        self.assertIn("row 3", str(ctx.exception))
        self.assertIn("'b'", str(ctx.exception))

    def test_ragged_row(self):
        path = self.write_csv("a,b\n1,2\n3\n")
        with self.assertRaises(ClusterError):
            read_csv_data(path)

    def test_empty_and_header_only(self):
        with self.assertRaises(ClusterError):
            read_csv_data(self.write_csv(""))
        with self.assertRaises(ClusterError):
            read_csv_data(self.write_csv("a,b\n"))

    def test_duplicate_header(self):
        with self.assertRaises(ClusterError):
            read_csv_data(self.write_csv("a,a\n1,2\n"))

    def test_unknown_label_and_feature(self):
        path = self.write_csv("a,b\n1,2\n")
        with self.assertRaises(ClusterError):
            read_csv_data(path, label="nope")
        with self.assertRaises(ClusterError):
            read_csv_data(path, features=["a", "nope"])

    def test_label_cannot_also_be_feature(self):
        path = self.write_csv("a,b\n1,2\n")
        with self.assertRaises(ClusterError):
            read_csv_data(path, label="b", features=["a", "b"])

    def test_missing_file(self):
        with self.assertRaises(ClusterError):
            read_csv_data("/nonexistent/definitely-not-here.csv")

    def test_non_finite_cell(self):
        path = self.write_csv("a,b\n1,nan\n")
        with self.assertRaises(ClusterError):
            read_csv_data(path)


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.csv_path = os.path.join(self.tmp.name, "demo.csv")
        proc = run_cli(
            "generate", "--n", "300", "--centers", "3", "--seed", "42",
            "-o", self.csv_path,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_generate_writes_label_column(self):
        with open(self.csv_path) as fh:
            header = fh.readline().strip()
            lines = fh.readlines()
        self.assertEqual(header, "x1,x2,label")
        self.assertEqual(len(lines), 300)

    def test_generate_no_label_to_stdout(self):
        proc = run_cli("generate", "--n", "5", "--no-label", "--seed", "1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.strip().splitlines()
        self.assertEqual(lines[0], "x1,x2")
        self.assertEqual(len(lines), 6)

    def test_kmeans_text_and_json(self):
        proc = run_cli("kmeans", self.csv_path, "--label", "label", "-k", "3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("inertia (WCSS):", proc.stdout)
        self.assertIn("silhouette:", proc.stdout)

        proc = run_cli(
            "kmeans", self.csv_path, "--label", "label", "-k", "3", "--json"
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["k"], 3)
        self.assertEqual(sum(payload["cluster_sizes"]), 300)
        self.assertEqual(len(payload["labels"]), 300)
        self.assertEqual(len(payload["centroids"]), 3)
        self.assertGreater(payload["metrics"]["silhouette"], 0.5)

    def test_kmeans_standardize_and_features(self):
        proc = run_cli(
            "kmeans", self.csv_path, "--features", "x1,x2",
            "--standardize", "-k", "3", "--json",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["standardized"])
        self.assertEqual(payload["features"], ["x1", "x2"])

    def test_hierarchical_json(self):
        small = os.path.join(self.tmp.name, "small.csv")
        with open(small, "w") as fh:
            fh.write("x\n0\n1\n4\n6\n")
        proc = run_cli(
            "hierarchical", small, "--linkage", "average", "-k", "2", "--json"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(
            [m["distance"] for m in payload["merges"]], [1.0, 2.0, 4.5]
        )
        self.assertEqual(payload["labels"], [0, 0, 1, 1])

    def test_hierarchical_threshold_text(self):
        small = os.path.join(self.tmp.name, "small.csv")
        with open(small, "w") as fh:
            fh.write("x\n0\n1\n4\n6\n")
        proc = run_cli("hierarchical", small, "--threshold", "2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("2 cluster(s)", proc.stdout)

    def test_dbscan_json(self):
        proc = run_cli(
            "dbscan", self.csv_path, "--label", "label",
            "--eps", "1.5", "--min-samples", "5", "--json",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(
            payload["core_count"] + payload["border_count"]
            + payload["noise_count"],
            300,
        )
        self.assertGreaterEqual(payload["n_clusters"], 1)

    def test_elbow_json(self):
        proc = run_cli(
            "elbow", self.csv_path, "--label", "label",
            "--k-max", "5", "--json",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        points = json.loads(proc.stdout)["points"]
        self.assertEqual([p["k"] for p in points], [1, 2, 3, 4, 5])
        self.assertIsNone(points[0]["silhouette"])
        inertias = [p["inertia"] for p in points]
        self.assertEqual(inertias, sorted(inertias, reverse=True))

    def test_stdin_input(self):
        proc = run_cli(
            "kmeans", "-", "-k", "2", "--json",
            stdin="x\n0\n1\n10\n11\n",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertAlmostEqual(payload["inertia"], 1.0)
        self.assertEqual(payload["labels"], [0, 0, 1, 1])

    def test_bad_input_exits_nonzero(self):
        bad = os.path.join(self.tmp.name, "bad.csv")
        with open(bad, "w") as fh:
            fh.write("x,y\n1,oops\n")
        proc = run_cli("kmeans", bad)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("non-numeric", proc.stderr)

    def test_k_too_large_exits_nonzero(self):
        proc = run_cli("kmeans", self.csv_path, "--label", "label", "-k", "301")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("cannot exceed", proc.stderr)

    def test_help_and_version(self):
        proc = run_cli("--help")
        self.assertEqual(proc.returncode, 0)
        for word in ("kmeans", "hierarchical", "dbscan", "elbow", "generate"):
            self.assertIn(word, proc.stdout)
        proc = run_cli("--version")
        self.assertIn("cluster-lab 0.1.0", proc.stdout)

    def test_no_subcommand_shows_help(self):
        proc = run_cli()
        self.assertEqual(proc.returncode, 2)
        self.assertIn("usage", proc.stdout.lower())


if __name__ == "__main__":
    unittest.main()
