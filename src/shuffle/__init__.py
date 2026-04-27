"""Shuffle — partitioning, external sort-merge, and data transfer simulation."""

from src.shuffle.partitioner import (
    Partitioner, HashPartitioner, RangePartitioner, analyze_partition_balance,
)
from src.shuffle.sort_merge import (
    ExternalSorter, SortedRun, sort_pairs, merge_sorted_runs, group_by_key,
)
from src.shuffle.transfer import shuffle_transfer, shuffle_stats, ShuffleResult

__all__ = [
    "Partitioner", "HashPartitioner", "RangePartitioner",
    "analyze_partition_balance",
    "ExternalSorter", "SortedRun", "sort_pairs",
    "merge_sorted_runs", "group_by_key",
    "shuffle_transfer", "shuffle_stats", "ShuffleResult",
]
