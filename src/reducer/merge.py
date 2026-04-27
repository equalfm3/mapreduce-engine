"""Multi-way merge of sorted intermediate files for the reduce phase.

Merges sorted partitions from multiple mappers into a single sorted
stream for each reducer. Uses a min-heap for efficient k-way merge.
"""

from __future__ import annotations

import argparse
import heapq
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


def merge_sorted_streams(
    streams: Sequence[Sequence[Tuple[str, Any]]],
) -> Iterator[Tuple[str, Any]]:
    """Merge multiple sorted streams into one sorted stream.

    Uses a min-heap to efficiently merge k sorted sequences in
    O(n log k) time where n is total records and k is number of streams.

    Args:
        streams: Sequence of sorted (key, value) sequences.

    Yields:
        (key, value) pairs in globally sorted order.
    """
    heap: List[Tuple[str, int, int, Any]] = []
    iterators = [iter(s) for s in streams]

    for i, it in enumerate(iterators):
        try:
            key, value = next(it)
            heapq.heappush(heap, (str(key), i, 0, value))
        except StopIteration:
            pass

    counters = [1] * len(streams)
    while heap:
        key, stream_idx, _seq, value = heapq.heappop(heap)
        yield (key, value)
        try:
            next_key, next_value = next(iterators[stream_idx])
            seq = counters[stream_idx]
            counters[stream_idx] += 1
            heapq.heappush(heap, (str(next_key), stream_idx, seq, next_value))
        except StopIteration:
            pass


def group_sorted(
    sorted_pairs: Iterator[Tuple[str, Any]],
) -> Iterator[Tuple[str, List[Any]]]:
    """Group consecutive sorted pairs by key.

    Args:
        sorted_pairs: Iterator of sorted (key, value) pairs.

    Yields:
        (key, [values]) for each unique key.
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


def merge_and_group(
    streams: Sequence[Sequence[Tuple[str, Any]]],
) -> Iterator[Tuple[str, List[Any]]]:
    """Merge sorted streams and group by key in one pass.

    Combines merge and grouping for efficiency — avoids materializing
    the full merged stream before grouping.

    Args:
        streams: Sorted (key, value) sequences from different mappers.

    Yields:
        (key, [values]) for each unique key across all streams.
    """
    merged = merge_sorted_streams(streams)
    yield from group_sorted(merged)


def merge_partition_files(
    partitions: Dict[int, List[Tuple[str, Any]]],
) -> Dict[int, List[Tuple[str, List[Any]]]]:
    """Merge and group data for each reducer partition.

    Args:
        partitions: Mapping of partition_id to sorted pairs.

    Returns:
        Mapping of partition_id to grouped (key, [values]) lists.
    """
    result: Dict[int, List[Tuple[str, List[Any]]]] = {}
    for pid, pairs in partitions.items():
        sorted_data = sorted(pairs, key=lambda p: str(p[0]))
        grouped = list(group_sorted(iter(sorted_data)))
        result[pid] = grouped
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-way merge demo")
    parser.add_argument("--streams", type=int, default=4,
                        help="Number of sorted streams")
    parser.add_argument("--records-per-stream", type=int, default=10,
                        help="Records per stream")
    args = parser.parse_args()

    import random
    random.seed(42)
    words = sorted(["apple", "banana", "cherry", "date", "elderberry",
                     "fig", "grape", "honeydew"])

    streams: List[List[Tuple[str, int]]] = []
    for i in range(args.streams):
        stream = sorted(
            [(random.choice(words), random.randint(1, 10))
             for _ in range(args.records_per_stream)],
            key=lambda p: p[0],
        )
        streams.append(stream)
        print(f"Stream {i}: {stream[:5]}...")

    print(f"\n--- Merging {args.streams} streams ---")
    merged = list(merge_sorted_streams(streams))
    print(f"Merged: {len(merged)} total records")
    print(f"First 10: {merged[:10]}")

    is_sorted = all(
        str(merged[i][0]) <= str(merged[i + 1][0])
        for i in range(len(merged) - 1)
    )
    print(f"Correctly sorted: {is_sorted}")

    print("\n--- Grouped by key ---")
    grouped = list(merge_and_group(streams))
    for key, values in grouped:
        print(f"  {key}: {values} (sum={sum(values)})")
