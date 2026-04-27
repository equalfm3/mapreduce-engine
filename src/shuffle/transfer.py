"""Simulated network transfer between mappers and reducers.

Models the shuffle data transfer phase where each mapper sends its
partitioned intermediate data to the appropriate reducer. Tracks
transfer volumes, simulates network latency, and computes shuffle
statistics.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.shuffle.partitioner import HashPartitioner, Partitioner, analyze_partition_balance
from src.shuffle.sort_merge import group_by_key, sort_pairs


@dataclass
class TransferRecord:
    """Record of a single mapper-to-reducer data transfer.

    Attributes:
        mapper_id: Source mapper.
        reducer_id: Destination reducer.
        num_pairs: Number of key-value pairs transferred.
        bytes_transferred: Estimated bytes transferred.
        latency_ms: Simulated transfer latency in milliseconds.
    """
    mapper_id: str
    reducer_id: int
    num_pairs: int
    bytes_transferred: int = 0
    latency_ms: float = 0.0


@dataclass
class ShuffleResult:
    """Complete result of the shuffle phase.

    Attributes:
        reducer_inputs: Grouped (key, [values]) for each reducer.
        transfers: All transfer records.
        total_pairs: Total pairs shuffled.
        total_bytes: Total estimated bytes transferred.
    """
    reducer_inputs: Dict[int, List[Tuple[str, List[Any]]]] = field(default_factory=dict)
    transfers: List[TransferRecord] = field(default_factory=list)
    total_pairs: int = 0
    total_bytes: int = 0


def estimate_pair_bytes(key: Any, value: Any) -> int:
    """Estimate the byte size of a key-value pair for transfer.

    Args:
        key: The key.
        value: The value.

    Returns:
        Estimated size in bytes.
    """
    return len(str(key).encode("utf-8")) + len(str(value).encode("utf-8")) + 8


def shuffle_transfer(
    mapper_outputs: Dict[str, List[Tuple[Any, Any]]],
    partitioner: Partitioner,
    simulate_latency: bool = False,
    latency_per_mb: float = 10.0,
) -> ShuffleResult:
    """Execute the shuffle phase: partition, transfer, sort, and group.

    Takes intermediate output from all mappers, partitions by key,
    simulates network transfer to reducers, sorts within each partition,
    and groups by key for the reduce phase.

    Args:
        mapper_outputs: Dict mapping mapper_id to list of (key, value) pairs.
        partitioner: Partitioning strategy to use.
        simulate_latency: Whether to simulate network transfer delays.
        latency_per_mb: Milliseconds of latency per megabyte transferred.

    Returns:
        ShuffleResult with grouped inputs for each reducer.
    """
    result = ShuffleResult()
    reducer_pairs: Dict[int, List[Tuple[Any, Any]]] = {
        i: [] for i in range(partitioner.num_partitions)
    }

    for mapper_id, pairs in mapper_outputs.items():
        buckets = partitioner.partition_all(pairs)
        for reducer_id, bucket in buckets.items():
            total_bytes = sum(
                estimate_pair_bytes(k, v) for k, v in bucket
            )
            latency = 0.0
            if simulate_latency and total_bytes > 0:
                latency = (total_bytes / (1024 * 1024)) * latency_per_mb
                time.sleep(latency / 1000.0)

            result.transfers.append(TransferRecord(
                mapper_id=mapper_id,
                reducer_id=reducer_id,
                num_pairs=len(bucket),
                bytes_transferred=total_bytes,
                latency_ms=latency,
            ))
            reducer_pairs[reducer_id].extend(bucket)
            result.total_pairs += len(bucket)
            result.total_bytes += total_bytes

    for reducer_id, pairs in reducer_pairs.items():
        sorted_data = sort_pairs(pairs)
        grouped = list(group_by_key(iter(sorted_data)))
        result.reducer_inputs[reducer_id] = grouped

    return result


def shuffle_stats(result: ShuffleResult) -> Dict[str, Any]:
    """Compute statistics about the shuffle phase.

    Args:
        result: The shuffle result to analyze.

    Returns:
        Dictionary with shuffle metrics.
    """
    pairs_per_reducer = {
        rid: sum(len(vals) for _, vals in groups)
        for rid, groups in result.reducer_inputs.items()
    }
    keys_per_reducer = {
        rid: len(groups)
        for rid, groups in result.reducer_inputs.items()
    }
    return {
        "total_pairs": result.total_pairs,
        "total_bytes": result.total_bytes,
        "total_bytes_mb": round(result.total_bytes / (1024 * 1024), 4),
        "num_transfers": len(result.transfers),
        "pairs_per_reducer": pairs_per_reducer,
        "keys_per_reducer": keys_per_reducer,
        "total_latency_ms": round(
            sum(t.latency_ms for t in result.transfers), 2
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shuffle transfer demo")
    parser.add_argument("--mappers", type=int, default=3, help="Number of mappers")
    parser.add_argument("--reducers", type=int, default=2, help="Number of reducers")
    parser.add_argument("--pairs-per-mapper", type=int, default=20,
                        help="Pairs per mapper")
    args = parser.parse_args()

    import random
    random.seed(42)
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog"]

    mapper_outputs: Dict[str, List[Tuple[Any, Any]]] = {}
    for i in range(args.mappers):
        pairs = [(random.choice(words), 1) for _ in range(args.pairs_per_mapper)]
        mapper_outputs[f"mapper_{i}"] = pairs

    partitioner = HashPartitioner(args.reducers)
    result = shuffle_transfer(mapper_outputs, partitioner)
    stats = shuffle_stats(result)

    print(f"Shuffle: {args.mappers} mappers → {args.reducers} reducers\n")
    print(f"Total pairs shuffled: {stats['total_pairs']}")
    print(f"Total bytes: {stats['total_bytes']} ({stats['total_bytes_mb']} MB)")
    print(f"Transfers: {stats['num_transfers']}")

    print("\n--- Transfer matrix ---")
    for t in result.transfers:
        print(f"  {t.mapper_id} → reducer_{t.reducer_id}: "
              f"{t.num_pairs} pairs, {t.bytes_transferred} bytes")

    print("\n--- Reducer inputs ---")
    for rid, groups in sorted(result.reducer_inputs.items()):
        total_vals = sum(len(vals) for _, vals in groups)
        print(f"  Reducer {rid}: {len(groups)} keys, {total_vals} values")
        for key, vals in groups[:3]:
            print(f"    {key}: {vals}")
        if len(groups) > 3:
            print(f"    ... and {len(groups) - 3} more keys")
