"""Checks for hardware costs, affinity scores and scheduling behavior."""

from dataclasses import replace
import math
import unittest

from hera.affinity import (affinity_score, normalized_benefit, regularizer,
                           scheduling_score)
from hera.hardware import DEFAULT_HARDWARE, analogue_cost, digital_cost
from hera.scheduling import select_tier


class HardwareTests(unittest.TestCase):
    def test_packed_read_and_invocation_energy(self):
        h = DEFAULT_HARDWARE
        # Three 4-bit weights occupy two bytes, read once for all five vectors.
        result = digital_cost(3, 5)
        self.assertAlmostEqual(result.latency_s, 30/1.12e12 + 2/64e9, places=22)
        self.assertAlmostEqual(result.energy_j, 30*.28e-12 + 16*.2e-12 + 2.1e-9, places=22)
        self.assertEqual(digital_cost(3, 0).energy_j, 0)
        self.assertEqual(digital_cost(0, 5).latency_s, 0)

    def test_compute_peak_changes_only_compute_time(self):
        low = digital_cost(1000, 10, replace(DEFAULT_HARDWARE, dcnm_peak_ops_s=0.56e12))
        high = digital_cost(1000, 10)
        self.assertEqual(low.energy_j, high.energy_j)
        self.assertAlmostEqual(low.latency_s-high.latency_s, 20000/1.12e12, places=22)

    def test_analogue_parallel_and_serial_events(self):
        result = analogue_cost(3, serial_events=2, active_events=10)
        self.assertAlmostEqual(result.latency_s, 120e-9, places=22)
        self.assertAlmostEqual(result.energy_j, 3*10*20e-9*.09324, places=22)
        self.assertEqual(analogue_cost(0, 2, 10).energy_j, 0)

    def test_invalid_counts_and_hardware(self):
        for weights, u in ((-1, 1), (2.5, 1), (1, -1), (1, math.nan)):
            with self.assertRaises(ValueError):
                digital_cost(weights, u)
        with self.assertRaises(ValueError):
            replace(DEFAULT_HARDWARE, dcnm_peak_ops_s=0)
        with self.assertRaises(ValueError):
            analogue_cost(1, serial_events=0.5, active_events=1)


class ScoreTests(unittest.TestCase):
    def test_first_order_benefit_and_signed_score(self):
        benefit = normalized_benefit(2.0, 3.0, 10.0, 20.0)
        self.assertAlmostEqual(benefit, .35)
        exact_edp_saving = (10*20-8*17)/(10*20)
        self.assertNotEqual(benefit, exact_edp_saving)
        self.assertEqual(affinity_score(-2.0, 4.0), -.5)

    def test_mean_regularizer(self):
        self.assertEqual(regularizer([1.0, 3.0]), 2.0)
        self.assertEqual(regularizer([1.0, 3.0], .5), 1.0)
        self.assertEqual(regularizer([0.0, 0.0]), 0.0)
        with self.assertRaises(ValueError):
            regularizer([])
        with self.assertRaises(ValueError):
            regularizer([1, -1])

    def test_ratio_of_means_and_online_risk(self):
        # Unequal workloads distinguish ratio-of-means from mean-of-ratios.
        self.assertAlmostEqual(affinity_score((1+3)/2, (1+9)/2), .4)
        self.assertNotAlmostEqual(.4, (1/1+3/9)/2)
        score = scheduling_score(4, 2, 3, .01, .02, 10, 20)
        self.assertAlmostEqual(score, .35/(4*.03))
        with self.assertRaises(ValueError):
            scheduling_score(0, 2, 3, .01, .02, 10, 20)
        with self.assertRaises(ValueError):
            affinity_score(1, 0)
        with self.assertRaises(ValueError):
            normalized_benefit(1, 1, 0, 1)

    def test_fixed_residency_and_threshold_equality(self):
        self.assertEqual(select_tier(None, 1, "A_ONLY"), "A")
        self.assertEqual(select_tier(100, 1, "D_ONLY"), "D")
        self.assertEqual(select_tier(1, 1, "CROSS_TIER"), "D")
        self.assertEqual(select_tier(1.001, 1, "DUAL"), "A")
        self.assertEqual(select_tier(-1, 0, "CROSS_TIER"), "D")
        with self.assertRaises(ValueError):
            select_tier(None, 0, "CROSS_TIER")
        with self.assertRaises(ValueError):
            select_tier(1, 0, "missing")


if __name__ == "__main__":
    unittest.main()
