"""Synthetic tests of the offline replay. No archived outcome is a test fixture."""
from math import sqrt
import unittest

from replay import (
    Candidate, UNITS, analyze_unit, check_hardware, decompose, kendall_tau_b,
    parse_candidates, pearson, ranks,
)


def make_unit(a, b, losses):
    return analyze_unit(
        1, 0, [Candidate(m, *values) for m, values in enumerate(zip(a, b, losses), 1)]
    )


def synthetic_summary():
    rows = []
    for pair, replicate in UNITS:
        for level in range(1, 9):
            a, b = level / 32, (9 - level) / 16
            # Cross-draw distances deliberately differ from both within-draw means.
            distances = [
                [0 if i == j else a if max(i, j) < 8 else b if min(i, j) >= 8 else 1
                 for j in range(12)]
                for i in range(12)
            ]
            rows.append(dict(pair=pair, r=replicate, m=level, t2v_A=a, t2v_B=b,
                             ce=float(9 - level), dist12=distances))
    return {"rows": rows}


class SelectionTests(unittest.TestCase):
    def test_average_weights_draws_equally_and_can_choose_a_third_level(self):
        # Pooling 28 A distances and 6 B distances would instead choose level 1.
        unit = make_unit(
            [1, 0, .75, 0, 0, 0, 0, 0], [0, 1, .75, 0, 0, 0, 0, 0],
            [8, 7, 6, 3, 4, 4, 4, 5],
        )
        self.assertEqual(unit.levels, (1, 2, 3))

    def test_each_selection_and_hindsight_tie_favors_lowest_level(self):
        unit = make_unit([1] * 8, [2] * 8, [5, 5, 4, 4, 6, 6, 7, 7])
        self.assertEqual(unit.levels, (1, 1, 1))
        self.assertEqual(unit.best_level, 3)

    def test_regret_and_excess_can_differ(self):
        unit = make_unit(range(8, 0, -1), range(1, 9), [4, 3, 7, 7, 7, 7, 7, 6])
        self.assertEqual(unit.uniform_regret, 3)
        self.assertEqual(unit.choices["A"].regret, 1)
        self.assertEqual(unit.choices["A"].excess, -2)
        self.assertEqual(unit.choices["B"].regret, 3)
        self.assertEqual(unit.choices["B"].excess, 0)

    def test_switches_are_by_level_even_when_losses_tie(self):
        unit = make_unit(range(8, 0, -1), range(1, 9), [5] * 8)
        groups = decompose([unit], "B", "A")
        self.assertEqual(groups["switched"].n, 1)
        self.assertEqual(groups["switched"].conditional_mean, 0)
        self.assertEqual(groups["unchanged"].n, 0)
        self.assertIsNone(groups["unchanged"].conditional_mean)

    def test_change_weights_switched_and_unchanged_against_full_denominator(self):
        switched = make_unit(range(8, 0, -1), range(1, 9), [7, 7, 7, 7, 7, 7, 7, 3])
        unchanged = make_unit(range(8, 0, -1), range(8, 0, -1), [7, 7, 7, 7, 7, 7, 7, 3])
        groups = decompose([switched, unchanged], "B", "A")
        self.assertEqual(groups["switched"].conditional_mean, -4)
        self.assertEqual(groups["switched"].contribution, -2)
        self.assertEqual(groups["unchanged"].conditional_mean, 0)
        self.assertEqual(groups["unchanged"].contribution, 0)

    def test_rank_agreement_can_coexist_with_a_poor_choice(self):
        unit = make_unit(range(8, 0, -1), range(8, 0, -1), list(range(8, 0, -1)))
        self.assertTrue(unit.stable)
        self.assertEqual(unit.levels, (1, 1, 1))
        self.assertEqual(unit.choices["Average"].excess, 7)

    def test_correlations_with_ties_and_reversed_order(self):
        self.assertEqual(ranks([7, 3, 7, 1]), [3.5, 2, 3.5, 1])
        self.assertEqual(pearson([1, 2, 3], [3, 2, 1]), -1)
        self.assertAlmostEqual(kendall_tau_b([1, 1, 2], [1, 2, 3]), 2 / sqrt(6))
        self.assertEqual(kendall_tau_b([1, 2, 3], [3, 2, 1]), -1)

    def test_constant_draw_has_undefined_agreement_but_retains_selection(self):
        unit = make_unit([1] * 8, range(8), [5] * 8)
        self.assertEqual(unit.levels, (1, 8, 8))
        self.assertIsNone(unit.pearson)
        self.assertIsNone(unit.spearman)
        self.assertIsNone(unit.kendall)
        self.assertFalse(unit.stable)


class ArchiveValidationTests(unittest.TestCase):
    def test_loads_all_levels_and_only_uses_within_draw_distances(self):
        summary = synthetic_summary()
        summary["rows"].reverse()
        cells = parse_candidates(summary)
        self.assertEqual(len(cells), 48)
        self.assertEqual(cells[2, 1, 1], Candidate(1, 1 / 32, 8 / 16, 8))

    def test_refuses_incomplete_archive(self):
        summary = synthetic_summary()
        summary["rows"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete candidate archive"):
            parse_candidates(summary)

    def test_refuses_duplicate_candidate(self):
        summary = synthetic_summary()
        summary["rows"].append(summary["rows"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate candidate"):
            parse_candidates(summary)

    def test_refuses_nonfinite_loss(self):
        summary = synthetic_summary()
        summary["rows"][0]["ce"] = float("nan")
        with self.assertRaisesRegex(ValueError, "ce must be a finite number"):
            parse_candidates(summary)

    def test_refuses_invalid_distance_shape(self):
        summary = synthetic_summary()
        summary["rows"][0]["dist12"][0].pop()
        with self.assertRaisesRegex(ValueError, "12 by 12"):
            parse_candidates(summary)

    def test_refuses_inconsistent_archived_score(self):
        summary = synthetic_summary()
        summary["rows"][0]["dist12"][8][9] = 0
        with self.assertRaisesRegex(ValueError, "t2v_B disagrees"):
            parse_candidates(summary)

    def test_hardware_allows_a_score_change_at_uniform(self):
        key = (1, 0, 8)
        cells = parse_candidates(synthetic_summary())
        other = {**cells, key: Candidate(8, .9, .3, cells[key].loss)}
        check_hardware(cells, other)

    def test_hardware_rejects_a_loss_change_at_uniform(self):
        key = (1, 0, 8)
        cells = parse_candidates(synthetic_summary())
        other = {**cells, key: Candidate(8, .9, .3, cells[key].loss + 1)}
        with self.assertRaisesRegex(ValueError, "Cross-entropy changed"):
            check_hardware(cells, other)

    def test_hardware_rejects_a_score_change_away_from_uniform(self):
        key = (1, 0, 7)
        cells = parse_candidates(synthetic_summary())
        other = {**cells, key: Candidate(7, .9, .3, cells[key].loss)}
        with self.assertRaisesRegex(ValueError, "Task2Vec changed outside"):
            check_hardware(cells, other)
