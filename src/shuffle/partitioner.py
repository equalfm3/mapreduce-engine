"""Hash and range partitioning strategies for the shuffle phase.

Determines which reducer receives each intermediate key-value pair.
Hash partitioning provides uniform distribution; range partitioning
enables sorted output across reducers.
"""

from __future__ import annotations

import argparse
import hashlib
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple


class Partitioner(ABC):
    """Base class for partitioning strategies."""

    def __init__(self, num_partitions: int) -> None:
        """Initialize with the number of reduce partitions.

        Args:
            num_partitions: Number of reducers / output partitions.
        """
        self.num_partitions = num_partitions

    @abstractmethod
    def partition(self, key: Any) -> int:
        """Determine the partition index for a given key.

        Args:
            key: The intermediate key.

        Returns:
            Partition index in [0, num_partitions).
        """
        ...

    def partition_all(
        self, pairs: Sequence[Tuple[Any, Any]]
    ) -> Dict[int, List[Tuple[Any, Any]]]:
        """Partition a sequence of key-value pairs into buckets.

        Args:
            pairs: Sequence of (key, value) pairs.

        Returns:
            Dictionary mapping partition index to list of pairs.
        """
        buckets: Dict[int, List[Tuple[Any, Any]]] = {
            i: [] for i in range(self.num_partitions)
        }
        for key, value in pairs:
            idx = self.partition(key)
            buckets[idx].append((key, value))
        return buckets


class HashPartitioner(Partitioner):
    """Partitions keys using a deterministic hash function.

    Uses MD5 hash of the string representation of the key modulo
    the number of partitions. Provides good distribution for most
    key types.
    """

    def partition(self, key: Any) -> int:
        """Hash-based partition assignment.

        Args:
            key: The intermediate key.

        Returns:
            Partition index based on hash(key) mod num_partitions.
        """
        h = hashlib.md5(str(key).encode("utf-8")).hexdigest()
        return int(h, 16) % self.num_partitions


class RangePartitioner(Partitioner):
    """Partitions keys based on sorted range boundaries.

    Samples keys to determine range boundaries, then assigns each key
    to the partition whose range contains it. Produces sorted output
    across partitions.
    """

    def __init__(self, num_partitions: int, boundaries: List[Any]) -> None:
        """Initialize with range boundaries.

        Args:
            num_partitions: Number of partitions.
            boundaries: Sorted list of (num_partitions - 1) boundary values.
        """
        super().__init__(num_partitions)
        self.boundaries = sorted(boundaries)

    def partition(self, key: Any) -> int:
        """Range-based partition assignment.

        Args:
            key: The intermediate key.

        Returns:
            Partition index based on where key falls in the ranges.
        """
        for i, boundary in enumerate(self.boundaries):
            if str(key) <= str(boundary):
                return i
        return self.num_partitions - 1

    @classmethod
    def from_sample(
        cls,
        keys: Sequence[Any],
        num_partitions: int,
    ) -> "RangePartitioner":
        """Create a range partitioner by sampling keys.

        Args:
            keys: Sample of keys to determine boundaries.
            num_partitions: Number of partitions.

        Returns:
            A RangePartitioner with computed boundaries.
        """
        sorted_keys = sorted(set(str(k) for k in keys))
        if len(sorted_keys) <= num_partitions:
            boundaries = sorted_keys[:-1] if sorted_keys else []
        else:
            step = len(sorted_keys) / num_partitions
            boundaries = [
                sorted_keys[int((i + 1) * step)]
                for i in range(num_partitions - 1)
            ]
        return cls(num_partitions, boundaries)


def analyze_partition_balance(
    buckets: Dict[int, List[Tuple[Any, Any]]]
) -> Dict[str, Any]:
    """Analyze how evenly data is distributed across partitions.

    Args:
        buckets: Partition index to list of pairs.

    Returns:
        Statistics about partition balance.
    """
    sizes = [len(v) for v in buckets.values()]
    total = sum(sizes)
    if not sizes or total == 0:
        return {"total": 0, "partitions": len(sizes), "skew": 0.0}
    mean = total / len(sizes)
    max_size = max(sizes)
    skew = max_size / mean if mean > 0 else 0.0
    return {
        "total": total,
        "partitions": len(sizes),
        "sizes": sizes,
        "min": min(sizes),
        "max": max_size,
        "mean": round(mean, 2),
        "skew": round(skew, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Partitioner benchmark")
    parser.add_argument("--keys", type=int, default=10000,
                        help="Number of keys to partition")
    parser.add_argument("--reducers", type=int, default=4,
                        help="Number of reducer partitions")
    parser.add_argument("--strategy", default="hash",
                        choices=["hash", "range", "hash,range"],
                        help="Partitioning strategy")
    args = parser.parse_args()

    import random
    random.seed(42)
    vocabulary = ["apple", "banana", "cherry", "date", "elderberry",
                  "fig", "grape", "honeydew", "kiwi", "lemon",
                  "mango", "nectarine", "orange", "papaya", "quince"]
    pairs = [(random.choice(vocabulary), 1) for _ in range(args.keys)]

    strategies = args.strategy.split(",")
    for strategy_name in strategies:
        print(f"\n=== {strategy_name.upper()} Partitioner ===")
        if strategy_name == "hash":
            partitioner = HashPartitioner(args.reducers)
        else:
            keys = [k for k, _ in pairs]
            partitioner = RangePartitioner.from_sample(keys, args.reducers)
            print(f"Boundaries: {partitioner.boundaries}")

        buckets = partitioner.partition_all(pairs)
        stats = analyze_partition_balance(buckets)
        print(f"Total pairs: {stats['total']}")
        print(f"Partition sizes: {stats['sizes']}")
        print(f"Skew: {stats['skew']:.2f}x (1.0 = perfect balance)")

        for pid, bucket in sorted(buckets.items()):
            key_counts = Counter(k for k, _ in bucket)
            top_keys = key_counts.most_common(3)
            print(f"  Partition {pid}: {len(bucket)} pairs, "
                  f"top keys: {top_keys}")
