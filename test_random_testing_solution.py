"""Unit tests for random_testing_solution.py."""

import random
import tempfile
import unittest
from pathlib import Path

from random_testing_solution import (
    FailureRegion,
    average_tests_to_detect,
    create_block_failure_region,
    generate_test_cases,
    run_detection_experiments,
    save_test_suite,
)


class RandomTestingSolutionTests(unittest.TestCase):
    def test_generates_requested_number_of_five_dimensional_points(self):
        cases = generate_test_cases(25, 5, rng=random.Random(1))
        self.assertEqual(len(cases), 25)
        self.assertTrue(all(len(point) == 5 for point in cases))
        self.assertTrue(all(0.0 < value < 1.0 for point in cases for value in point))

    def test_block_has_requested_volume_and_stays_in_domain(self):
        region = create_block_failure_region(0.25, 5, rng=random.Random(2))
        self.assertAlmostEqual(region.side_length**5, 0.25, places=12)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in region.lower))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in region.upper))

    def test_region_contains_its_boundaries(self):
        region = FailureRegion(0.01, (0.1,) * 5, (0.5,) * 5)
        self.assertTrue(region.contains((0.1,) * 5))
        self.assertTrue(region.contains((0.5,) * 5))
        self.assertFalse(region.contains((0.6,) * 5))

    def test_detection_experiment_always_ends_on_failure_input(self):
        region = create_block_failure_region(0.25, 5, rng=random.Random(3))
        results = run_detection_experiments(region, 100, rng=random.Random(4))
        self.assertEqual(len(results), 100)
        self.assertTrue(all(item.tests_until_detection >= 1 for item in results))
        self.assertTrue(all(region.contains(item.failure_input) for item in results))
        self.assertGreaterEqual(average_tests_to_detect(results), 1.0)

    def test_saved_suite_has_header_plus_one_line_per_case(self):
        cases = generate_test_cases(10, 5, rng=random.Random(5))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Test suite.txt"
            save_test_suite(cases, path)
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 11)


if __name__ == "__main__":
    unittest.main()
