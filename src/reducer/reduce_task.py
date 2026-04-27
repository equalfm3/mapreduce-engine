"""Reduce task execution with sorted key-value iteration.

Executes user-defined reduce functions over grouped intermediate data,
producing final output key-value pairs. Supports multiple built-in
reduce functions and custom user functions.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.reducer.output_writer import MemoryWriter, OutputWriter, create_writer


ReduceFn = Callable[[str, List[Any]], Any]


@dataclass
class ReduceResult:
    """Output of a single reduce task.

    Attributes:
        reducer_id: Identifier of the reducer.
        output: List of (key, value) output pairs.
        keys_processed: Number of unique keys processed.
        values_processed: Total number of values across all keys.
        duration_seconds: Wall-clock execution time.
    """
    reducer_id: str
    output: List[Tuple[str, Any]] = field(default_factory=list)
    keys_processed: int = 0
    values_processed: int = 0
    duration_seconds: float = 0.0


def sum_reduce(_key: str, values: List[Any]) -> Any:
    """Reduce function that sums all values.

    Args:
        _key: The grouping key (unused).
        values: List of numeric values.

    Returns:
        Sum of values.
    """
    return sum(values)


def count_reduce(_key: str, values: List[Any]) -> int:
    """Reduce function that counts values.

    Args:
        _key: The grouping key (unused).
        values: List of values.

    Returns:
        Number of values.
    """
    return len(values)


def max_reduce(_key: str, values: List[Any]) -> Any:
    """Reduce function that returns the maximum value.

    Args:
        _key: The grouping key (unused).
        values: List of comparable values.

    Returns:
        Maximum value.
    """
    return max(values)


def concat_reduce(_key: str, values: List[Any]) -> str:
    """Reduce function that concatenates values as comma-separated string.

    Args:
        _key: The grouping key (unused).
        values: List of values to concatenate.

    Returns:
        Comma-separated string of values.
    """
    return ", ".join(str(v) for v in sorted(set(str(v) for v in values)))


REDUCE_FUNCTIONS: Dict[str, ReduceFn] = {
    "sum": sum_reduce,
    "count": count_reduce,
    "max": max_reduce,
    "concat": concat_reduce,
}


def execute_reduce_task(
    reducer_id: str,
    grouped_input: List[Tuple[str, List[Any]]],
    reduce_fn: ReduceFn,
    writer: Optional[OutputWriter] = None,
    output_path: Optional[str] = None,
) -> ReduceResult:
    """Execute a reduce task over grouped key-value data.

    Applies the reduce function to each (key, [values]) group and
    collects the output. Optionally writes results using an OutputWriter.

    Args:
        reducer_id: Identifier for this reducer.
        grouped_input: List of (key, [values]) groups.
        reduce_fn: The user-defined reduce function.
        writer: Optional output writer for persisting results.
        output_path: File path for the writer.

    Returns:
        ReduceResult with output pairs and execution statistics.
    """
    start = time.time()
    output: List[Tuple[str, Any]] = []
    total_values = 0

    for key, values in grouped_input:
        result = reduce_fn(key, values)
        output.append((key, result))
        total_values += len(values)

    duration = time.time() - start

    if writer and output_path:
        writer.write(output, output_path)

    return ReduceResult(
        reducer_id=reducer_id,
        output=output,
        keys_processed=len(grouped_input),
        values_processed=total_values,
        duration_seconds=duration,
    )


def run_reduce_phase(
    reducer_inputs: Dict[int, List[Tuple[str, List[Any]]]],
    reduce_fn: ReduceFn,
    output_format: str = "memory",
    output_dir: Optional[str] = None,
) -> List[ReduceResult]:
    """Run the reduce phase across all reducer partitions.

    Args:
        reducer_inputs: Dict mapping reducer_id to grouped (key, [values]).
        reduce_fn: The reduce function to apply.
        output_format: Output format ('text', 'json', 'csv', 'memory').
        output_dir: Directory for output files (if not memory).

    Returns:
        List of ReduceResult objects, one per reducer.
    """
    results: List[ReduceResult] = []
    for rid, groups in sorted(reducer_inputs.items()):
        reducer_id = f"reducer_{rid}"
        writer: Optional[OutputWriter] = None
        output_path: Optional[str] = None
        if output_format != "memory" and output_dir:
            writer = create_writer(output_format)
            output_path = f"{output_dir}/part-{rid:05d}.{output_format}"

        result = execute_reduce_task(
            reducer_id, groups, reduce_fn, writer, output_path
        )
        results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reduce task execution")
    parser.add_argument("--reduce-fn", default="sum",
                        choices=list(REDUCE_FUNCTIONS.keys()),
                        help="Reduce function")
    parser.add_argument("--format", default="memory",
                        help="Output format")
    args = parser.parse_args()

    sample_input: Dict[int, List[Tuple[str, List[Any]]]] = {
        0: [
            ("apple", [3, 7, 2, 5]),
            ("banana", [1, 4, 6]),
            ("cherry", [8, 2]),
        ],
        1: [
            ("date", [5, 3, 1]),
            ("elderberry", [2, 9]),
            ("fig", [4, 4, 4, 4]),
        ],
    }

    reduce_fn = REDUCE_FUNCTIONS[args.reduce_fn]
    print(f"Reduce function: {args.reduce_fn}\n")

    results = run_reduce_phase(sample_input, reduce_fn)

    for r in results:
        print(f"{r.reducer_id}: {r.keys_processed} keys, "
              f"{r.values_processed} values → {len(r.output)} outputs "
              f"({r.duration_seconds*1000:.1f}ms)")
        for key, value in r.output:
            print(f"    {key} → {value}")

    print("\n--- All reduce functions ---")
    test_key = "test"
    test_values = [3, 1, 4, 1, 5, 9, 2, 6]
    for name, fn in REDUCE_FUNCTIONS.items():
        result = fn(test_key, test_values)
        print(f"  {name}({test_key}, {test_values}) = {result}")
