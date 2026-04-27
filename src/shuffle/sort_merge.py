"""External sort-merge for intermediate MapReduce data.

When intermediate data exceeds memory, sorted runs are spilled to disk
and merged using a min-heap. Supports configurable memory limits and
multi-way merge of k sorted runs in O(n log k) time.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


@dataclass
class SortedRun:
    """A sorted sequence of key-value pairs, possibly spilled to disk.

    Attributes:
        run_id: Unique identifier for this run.
        pairs: In-memory pairs (empty if spilled).
        filepath: Path to spilled file (None if in-memory).
        size: Number of pairs in this run.
    """
    run_id: int
    pairs: List[Tuple[str, Any]] = field(default_factory=list)
    filepath: Optional[str] = None
    size: int = 0


def sort_pairs(pairs: Sequence[Tuple[Any, Any]]) -> List[Tuple[str, Any]]:
    """Sort key-value pairs by key.

    Args:
        pairs: Unsorted (key, value) pairs.

    Returns:
        Pairs sorted by string representation of key.
    """
    return sorted(pairs, key=lambda p: str(p[0]))


def spill_to_disk(
    pairs: Sequence[Tuple[Any, Any]],
    run_id: int,
    temp_dir: str,
) -> SortedRun:
    """Sort pairs and write them to a temporary file.

    Args:
        pairs: Unsorted pairs to spill.
        run_id: Identifier for this run.
        temp_dir: Directory for temporary files.

    Returns:
        A SortedRun with filepath set and pairs cleared.
    """
    sorted_data = sort_pairs(pairs)
    filepath = os.path.join(temp_dir, f"run_{run_id}.jsonl")
    with open(filepath, "w", encoding="utf-8") as f:
        for key, value in sorted_data:
            f.write(json.dumps({"k": str(key), "v": value}) + "\n")
    return SortedRun(run_id=run_id, filepath=filepath, size=len(sorted_data))


def read_run(run: SortedRun) -> Iterator[Tuple[str, Any]]:
    """Read pairs from a sorted run (in-memory or from disk).

    Args:
        run: The sorted run to read.

    Yields:
        (key, value) pairs in sorted order.
    """
    if run.pairs:
        yield from run.pairs
    elif run.filepath:
        with open(run.filepath, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line.strip())
                yield (record["k"], record["v"])


def merge_sorted_runs(runs: List[SortedRun]) -> Iterator[Tuple[str, Any]]:
    """Multi-way merge of k sorted runs using a min-heap.

    Merges k sorted runs into a single sorted sequence in O(n log k)
    time, where n is the total number of records.

    Args:
        runs: List of sorted runs to merge.

    Yields:
        (key, value) pairs in globally sorted order.
    """
    iterators = [read_run(run) for run in runs]
    heap: List[Tuple[str, int, Any]] = []

    for i, it in enumerate(iterators):
        try:
            key, value = next(it)
            heapq.heappush(heap, (key, i, value))
        except StopIteration:
            pass

    while heap:
        key, run_idx, value = heapq.heappop(heap)
        yield (key, value)
        try:
            next_key, next_value = next(iterators[run_idx])
            heapq.heappush(heap, (next_key, run_idx, next_value))
        except StopIteration:
            pass


def group_by_key(
    sorted_pairs: Iterator[Tuple[str, Any]]
) -> Iterator[Tuple[str, List[Any]]]:
    """Group consecutive pairs with the same key.

    Assumes input is sorted by key. Yields (key, [values]) groups.

    Args:
        sorted_pairs: Iterator of sorted (key, value) pairs.

    Yields:
        (key, list_of_values) for each unique key.
    """
    current_key: Optional[str] = None
    current_values: List[Any] = []

    for key, value in sorted_pairs:
        if key != current_key:
            if current_key is not None:
                yield (current_key, current_values)
            current_key = key
            current_values = [value]
        else:
            current_values.append(value)

    if current_key is not None:
        yield (current_key, current_values)


class ExternalSorter:
    """Sorts large datasets by spilling to disk when memory is exceeded.

    Accumulates pairs in memory up to a configurable limit, then spills
    sorted runs to disk. Final output is produced by merging all runs.
    """

    def __init__(self, memory_limit: int = 10000, temp_dir: Optional[str] = None) -> None:
        """Initialize the external sorter.

        Args:
            memory_limit: Maximum pairs to hold in memory before spilling.
            temp_dir: Directory for spill files (auto-created if None).
        """
        self.memory_limit = memory_limit
        self._temp_dir = temp_dir or tempfile.mkdtemp(prefix="mr_sort_")
        self._buffer: List[Tuple[Any, Any]] = []
        self._runs: List[SortedRun] = []
        self._run_counter = 0

    def add(self, key: Any, value: Any) -> None:
        """Add a key-value pair to the sorter.

        Args:
            key: The key.
            value: The value.
        """
        self._buffer.append((key, value))
        if len(self._buffer) >= self.memory_limit:
            self._spill()

    def _spill(self) -> None:
        """Spill the current buffer to disk as a sorted run."""
        if not self._buffer:
            return
        run = spill_to_disk(self._buffer, self._run_counter, self._temp_dir)
        self._runs.append(run)
        self._run_counter += 1
        self._buffer.clear()

    def sorted_output(self) -> Iterator[Tuple[str, Any]]:
        """Produce the final sorted output by merging all runs.

        Yields:
            (key, value) pairs in globally sorted order.
        """
        if self._buffer:
            remaining = SortedRun(
                run_id=self._run_counter,
                pairs=sort_pairs(self._buffer),
                size=len(self._buffer),
            )
            all_runs = self._runs + [remaining]
        else:
            all_runs = self._runs

        if not all_runs:
            return
        yield from merge_sorted_runs(all_runs)

    def cleanup(self) -> None:
        """Remove temporary spill files."""
        for run in self._runs:
            if run.filepath and os.path.exists(run.filepath):
                os.remove(run.filepath)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="External sort-merge demo")
    parser.add_argument("--records", type=int, default=100,
                        help="Number of records")
    parser.add_argument("--memory-limit", type=int, default=20,
                        help="Max records in memory before spill")
    args = parser.parse_args()

    import random
    random.seed(42)
    words = ["apple", "banana", "cherry", "date", "elderberry",
             "fig", "grape", "honeydew", "kiwi", "lemon"]
    data = [(random.choice(words), random.randint(1, 100))
            for _ in range(args.records)]

    print(f"Sorting {len(data)} records (memory limit: {args.memory_limit})\n")

    sorter = ExternalSorter(memory_limit=args.memory_limit)
    for k, v in data:
        sorter.add(k, v)

    print(f"Spilled {len(sorter._runs)} runs to disk")

    sorted_data = list(sorter.sorted_output())
    print(f"Sorted output: {len(sorted_data)} records")
    print(f"First 10: {sorted_data[:10]}")

    is_sorted = all(
        str(sorted_data[i][0]) <= str(sorted_data[i + 1][0])
        for i in range(len(sorted_data) - 1)
    )
    print(f"Correctly sorted: {is_sorted}")

    print("\n--- Grouped by key ---")
    groups = list(group_by_key(iter(sorted_data)))
    for key, values in groups[:5]:
        print(f"  {key}: {len(values)} values, sum={sum(values)}")

    sorter.cleanup()
    print("\nCleanup complete.")
