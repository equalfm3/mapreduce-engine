"""Local combiner for pre-aggregation before the shuffle phase.

Applies the reduce function locally on each mapper's output to reduce
the volume of data transferred during shuffle. Only valid for associative
and commutative reduce functions (sum, max, count, etc.).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any, Callable, Dict, List, Tuple


CombinerFn = Callable[[Any, List[Any]], Any]


def combine(
    intermediate: List[Tuple[Any, Any]],
    combiner_fn: CombinerFn,
) -> List[Tuple[Any, Any]]:
    """Apply a combiner function to locally aggregate intermediate pairs.

    Groups intermediate key-value pairs by key and applies the combiner
    function to each group. This reduces shuffle volume when the combiner
    is associative and commutative.

    Args:
        intermediate: List of (key, value) pairs from a mapper.
        combiner_fn: Function(key, values) -> combined_value.

    Returns:
        List of (key, combined_value) pairs, one per unique key.
    """
    grouped: Dict[Any, List[Any]] = defaultdict(list)
    for key, value in intermediate:
        grouped[key].append(value)

    combined: List[Tuple[Any, Any]] = []
    for key in sorted(grouped.keys(), key=str):
        result = combiner_fn(key, grouped[key])
        combined.append((key, result))
    return combined


def sum_combiner(_key: Any, values: List[Any]) -> Any:
    """Combiner that sums numeric values.

    Args:
        _key: The grouping key (unused).
        values: List of numeric values.

    Returns:
        Sum of all values.
    """
    return sum(values)


def count_combiner(_key: Any, values: List[Any]) -> int:
    """Combiner that counts occurrences.

    Args:
        _key: The grouping key (unused).
        values: List of values to count.

    Returns:
        Number of values.
    """
    return len(values)


def max_combiner(_key: Any, values: List[Any]) -> Any:
    """Combiner that takes the maximum value.

    Args:
        _key: The grouping key (unused).
        values: List of comparable values.

    Returns:
        Maximum value.
    """
    return max(values)


def validate_combiner(
    combiner_fn: CombinerFn,
    reduce_fn: CombinerFn,
    test_data: List[Tuple[Any, Any]],
) -> bool:
    """Validate that a combiner produces the same result as direct reduction.

    Tests whether applying the combiner then reducing gives the same
    result as reducing directly. This checks the associativity/commutativity
    requirement.

    Args:
        combiner_fn: The combiner function to validate.
        reduce_fn: The reduce function for comparison.
        test_data: Sample (key, value) pairs to test with.

    Returns:
        True if combiner is valid (produces same results as direct reduce).
    """
    # Direct reduction
    grouped: Dict[Any, List[Any]] = defaultdict(list)
    for key, value in test_data:
        grouped[key].append(value)
    direct: Dict[Any, Any] = {}
    for key, values in grouped.items():
        direct[key] = reduce_fn(key, values)

    # Split data in half, combine each half, then reduce combined results
    mid = len(test_data) // 2
    combined_a = combine(test_data[:mid], combiner_fn)
    combined_b = combine(test_data[mid:], combiner_fn)
    all_combined = combined_a + combined_b
    final = combine(all_combined, reduce_fn)
    combined_result = {k: v for k, v in final}

    return direct == combined_result


def compute_reduction_ratio(
    original: List[Tuple[Any, Any]],
    combined: List[Tuple[Any, Any]],
) -> float:
    """Compute the data reduction ratio achieved by combining.

    Args:
        original: Original intermediate pairs.
        combined: Pairs after combining.

    Returns:
        Reduction ratio (1.0 means no reduction, 0.0 means total reduction).
    """
    if not original:
        return 1.0
    return len(combined) / len(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combiner demo")
    parser.add_argument("--words", type=int, default=50,
                        help="Number of words to generate")
    args = parser.parse_args()

    import random
    vocabulary = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
                  "hello", "world", "map", "reduce", "shuffle", "data", "key"]
    random.seed(42)
    words = [random.choice(vocabulary) for _ in range(args.words)]
    intermediate = [(w, 1) for w in words]

    print(f"Original intermediate pairs: {len(intermediate)}")
    print(f"Sample: {intermediate[:10]}...\n")

    combined = combine(intermediate, sum_combiner)
    print(f"After combining (sum): {len(combined)} unique keys")
    for key, val in combined:
        print(f"  {key}: {val}")

    ratio = compute_reduction_ratio(intermediate, combined)
    print(f"\nReduction ratio: {ratio:.2%} of original size")
    print(f"Shuffle volume reduced by: {1 - ratio:.0%}")

    print("\n--- Validating combiner ---")
    is_valid = validate_combiner(sum_combiner, sum_combiner, intermediate)
    print(f"Sum combiner valid: {is_valid}")

    is_valid_max = validate_combiner(max_combiner, max_combiner,
                                     [(w, random.randint(1, 10)) for w in words])
    print(f"Max combiner valid: {is_valid_max}")
