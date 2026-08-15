"""Random testing solution for a five-dimensional unit input domain.

The program implements the three examination tasks:

1. Generate 5,000 uniformly random five-dimensional test cases.
2. Insert random axis-aligned hypercubic failure regions whose volumes are
   0.25, 0.85, and 0.025.
3. Estimate the average number of random tests needed to detect each region
   and save every observed failure-causing input.

Only Python's standard library is required.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Iterable, Sequence


DIMENSIONS = 5
DOMAIN_MIN = 0.0
DOMAIN_MAX = 1.0
DEFAULT_TEST_CASES = 5_000
DEFAULT_EXPERIMENTS = 5_000
DEFAULT_FAILURE_SIZES = (0.25, 0.85, 0.025)
DEFAULT_SEED = 911


Point = tuple[float, ...]


def _open_unit_random(rng: random.Random) -> float:
    """Return a reproducible uniform value strictly between zero and one."""
    return (rng.getrandbits(53) + 0.5) / (1 << 53)


@dataclass(frozen=True)
class FailureRegion:
    """An axis-aligned hypercubic failure region in [0, 1]^d."""

    failure_size: float
    lower: Point
    upper: Point

    @property
    def side_length(self) -> float:
        return self.upper[0] - self.lower[0]

    def contains(self, point: Sequence[float]) -> bool:
        """Return True when *point* is inside this failure region."""
        if len(point) != len(self.lower):
            raise ValueError("Point and failure region must have equal dimensions.")
        return all(low <= value <= high for value, low, high in zip(point, self.lower, self.upper))


@dataclass(frozen=True)
class DetectionResult:
    """The first failure observed in one independent random-testing trial."""

    failure_size: float
    trial_number: int
    tests_until_detection: int
    failure_input: Point


def generate_test_cases(
    number_of_cases: int = DEFAULT_TEST_CASES,
    dimensions: int = DIMENSIONS,
    *,
    rng: random.Random,
) -> list[Point]:
    """Generate points uniformly and independently from the unit domain."""
    if number_of_cases <= 0:
        raise ValueError("number_of_cases must be positive.")
    if dimensions <= 0:
        raise ValueError("dimensions must be positive.")

    return [
        tuple(_open_unit_random(rng) for _ in range(dimensions))
        for _ in range(number_of_cases)
    ]


def save_test_suite(test_cases: Sequence[Point], output_path: Path) -> None:
    """Save test cases as comma-separated values with a descriptive header."""
    if not test_cases:
        raise ValueError("The test suite cannot be empty.")

    dimensions = len(test_cases[0])
    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        output_file.write("test_case," + ",".join(f"x{i}" for i in range(1, dimensions + 1)) + "\n")
        for case_number, point in enumerate(test_cases, start=1):
            coordinates = ",".join(f"{value:.10f}" for value in point)
            output_file.write(f"{case_number},{coordinates}\n")


def create_block_failure_region(
    failure_size: float,
    dimensions: int = DIMENSIONS,
    *,
    rng: random.Random,
) -> FailureRegion:
    """Place a random hypercube with the requested total d-dimensional volume.

    If theta is the failure size and s is the common side length, then
    s**dimensions = theta, so s = theta**(1/dimensions).  Each lower bound is
    sampled uniformly from [0, 1-s], which guarantees the block stays inside
    the input domain.
    """
    if not 0.0 < failure_size <= 1.0:
        raise ValueError("failure_size must be in the interval (0, 1].")
    if dimensions <= 0:
        raise ValueError("dimensions must be positive.")

    side_length = failure_size ** (1.0 / dimensions)
    available_space = DOMAIN_MAX - side_length
    lower = tuple(available_space * _open_unit_random(rng) for _ in range(dimensions))
    upper = tuple(value + side_length for value in lower)
    return FailureRegion(failure_size=failure_size, lower=lower, upper=upper)


def failure_inputs_from_suite(
    test_cases: Sequence[Point], regions: Sequence[FailureRegion]
) -> list[tuple[FailureRegion, int, Point]]:
    """Return every test-suite point that lies inside each failure region."""
    failures: list[tuple[FailureRegion, int, Point]] = []
    for region in regions:
        for case_number, point in enumerate(test_cases, start=1):
            if region.contains(point):
                failures.append((region, case_number, point))
    return failures


def run_detection_experiments(
    region: FailureRegion,
    experiments: int = DEFAULT_EXPERIMENTS,
    *,
    rng: random.Random,
) -> list[DetectionResult]:
    """Repeatedly generate random tests until the fault is detected.

    Each experiment starts from test count zero and ends at the first point
    inside the supplied failure region.  The returned counts are the random
    testing F-measures for the experiments.
    """
    if experiments <= 0:
        raise ValueError("experiments must be positive.")

    dimensions = len(region.lower)
    results: list[DetectionResult] = []

    for trial_number in range(1, experiments + 1):
        tests_until_detection = 0
        while True:
            tests_until_detection += 1
            point = tuple(_open_unit_random(rng) for _ in range(dimensions))
            if region.contains(point):
                results.append(
                    DetectionResult(
                        failure_size=region.failure_size,
                        trial_number=trial_number,
                        tests_until_detection=tests_until_detection,
                        failure_input=point,
                    )
                )
                break

    return results


def average_tests_to_detect(results: Sequence[DetectionResult]) -> float:
    """Calculate the arithmetic mean random-testing F-measure."""
    if not results:
        raise ValueError("At least one detection result is required.")
    return fmean(result.tests_until_detection for result in results)


def _format_point(point: Iterable[float]) -> str:
    return ",".join(f"{value:.10f}" for value in point)


def save_failure_causing_inputs(
    suite_failures: Sequence[tuple[FailureRegion, int, Point]],
    detection_results: Sequence[DetectionResult],
    output_path: Path,
) -> None:
    """Store all observed inputs that caused a failure in a readable text file."""
    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        output_file.write("FAILURE-CAUSING INPUTS FROM THE 5,000-CASE TEST SUITE\n")
        output_file.write("failure_size,test_case,x1,x2,x3,x4,x5\n")
        for region, case_number, point in suite_failures:
            output_file.write(f"{region.failure_size:g},{case_number},{_format_point(point)}\n")

        output_file.write("\nFIRST FAILURE-CAUSING INPUT FROM EACH DETECTION EXPERIMENT\n")
        output_file.write("failure_size,trial,tests_until_detection,x1,x2,x3,x4,x5\n")
        for result in detection_results:
            output_file.write(
                f"{result.failure_size:g},{result.trial_number},"
                f"{result.tests_until_detection},{_format_point(result.failure_input)}\n"
            )


def _region_summary(region: FailureRegion) -> str:
    return (
        f"size={region.failure_size:g}; side={region.side_length:.10f}; "
        f"lower=({_format_point(region.lower)}); upper=({_format_point(region.upper)})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed used for reproducible randomness.")
    parser.add_argument(
        "--experiments",
        type=int,
        default=DEFAULT_EXPERIMENTS,
        help="Independent detection experiments per failure size.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory in which the two required text files are created.",
    )
    args = parser.parse_args()

    args.output_directory.mkdir(parents=True, exist_ok=True)

    # Separate pseudo-random streams keep the tasks reproducible and prevent a
    # change in one task from silently changing all later task outputs.
    suite_rng = random.Random(args.seed)
    region_rng = random.Random(args.seed + 1)
    detection_rng = random.Random(args.seed + 2)

    test_cases = generate_test_cases(rng=suite_rng)
    test_suite_path = args.output_directory / "Test suite.txt"
    save_test_suite(test_cases, test_suite_path)

    regions = [
        create_block_failure_region(size, rng=region_rng)
        for size in DEFAULT_FAILURE_SIZES
    ]
    suite_failures = failure_inputs_from_suite(test_cases, regions)

    all_detection_results: list[DetectionResult] = []
    for region in regions:
        all_detection_results.extend(
            run_detection_experiments(region, args.experiments, rng=detection_rng)
        )

    failure_inputs_path = args.output_directory / "Failure-causing inputs.txt"
    save_failure_causing_inputs(suite_failures, all_detection_results, failure_inputs_path)

    print(f"Created {test_suite_path} with {len(test_cases):,} test cases.")
    print("Random block failure regions:")
    for region in regions:
        print(f"  {_region_summary(region)}")

    print(f"\nAverage tests to detect a fault ({args.experiments:,} experiments per size):")
    for region in regions:
        region_results = [
            result for result in all_detection_results
            if result.failure_size == region.failure_size
        ]
        observed = average_tests_to_detect(region_results)
        theoretical = 1.0 / region.failure_size
        suite_failure_count = sum(1 for item in suite_failures if item[0] == region)
        print(
            f"  size {region.failure_size:g}: observed={observed:.4f}, "
            f"theoretical={theoretical:.4f}, "
            f"failures in test suite={suite_failure_count:,}"
        )

    print(f"Stored {len(suite_failures) + len(all_detection_results):,} failure records in {failure_inputs_path}.")


if __name__ == "__main__":
    main()
