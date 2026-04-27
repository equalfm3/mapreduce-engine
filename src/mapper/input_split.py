"""Input splitting strategies for MapReduce map tasks.

Divides input data into splits that can be processed independently by
different mappers. Supports line-based splitting (for text files) and
block-based splitting (for binary/large files).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class InputSplit:
    """A chunk of input data assigned to a single mapper.

    Attributes:
        split_id: Unique identifier for this split.
        records: The actual data records in this split.
        source: Origin of the data (filename, partition, etc.).
        byte_offset: Starting byte offset in the original source.
        byte_length: Length in bytes of this split.
        metadata: Additional split metadata.
    """
    split_id: int
    records: List[Tuple[Any, Any]] = field(default_factory=list)
    source: str = ""
    byte_offset: int = 0
    byte_length: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Return the number of records in this split."""
        return len(self.records)


def split_lines(
    text: str,
    num_splits: int,
    source: str = "<memory>",
) -> List[InputSplit]:
    """Split text into line-based splits for map tasks.

    Each line becomes a (line_number, line_text) key-value pair.
    Lines are distributed as evenly as possible across splits.

    Args:
        text: The input text to split.
        num_splits: Number of splits to create.
        source: Source identifier for metadata.

    Returns:
        List of InputSplit objects, one per mapper.
    """
    lines = text.strip().split("\n") if text.strip() else []
    num_splits = min(num_splits, max(1, len(lines)))
    splits: List[InputSplit] = []
    chunk_size = math.ceil(len(lines) / num_splits) if num_splits > 0 else len(lines)

    offset = 0
    for i in range(num_splits):
        start = i * chunk_size
        end = min(start + chunk_size, len(lines))
        chunk_lines = lines[start:end]
        records = [(start + j, line) for j, line in enumerate(chunk_lines)]
        raw = "\n".join(chunk_lines)
        splits.append(InputSplit(
            split_id=i,
            records=records,
            source=source,
            byte_offset=offset,
            byte_length=len(raw.encode("utf-8")),
        ))
        offset += len(raw.encode("utf-8")) + 1  # +1 for newline
    return splits


def split_records(
    records: Sequence[Tuple[Any, Any]],
    num_splits: int,
) -> List[InputSplit]:
    """Split a sequence of key-value records evenly across mappers.

    Args:
        records: Sequence of (key, value) pairs.
        num_splits: Number of splits to create.

    Returns:
        List of InputSplit objects.
    """
    n = len(records)
    num_splits = min(num_splits, max(1, n))
    splits: List[InputSplit] = []
    chunk_size = math.ceil(n / num_splits) if num_splits > 0 else n

    for i in range(num_splits):
        start = i * chunk_size
        end = min(start + chunk_size, n)
        splits.append(InputSplit(
            split_id=i,
            records=list(records[start:end]),
            source="<records>",
        ))
    return splits


def split_file(
    filepath: str,
    num_splits: int,
) -> List[InputSplit]:
    """Split a text file into line-based splits.

    Args:
        filepath: Path to the input file.
        num_splits: Number of splits to create.

    Returns:
        List of InputSplit objects.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    return split_lines(text, num_splits, source=filepath)


def estimate_split_sizes(splits: List[InputSplit]) -> Dict[str, Any]:
    """Compute statistics about split sizes for load balancing analysis.

    Args:
        splits: List of input splits.

    Returns:
        Dictionary with min, max, mean, and skew of split sizes.
    """
    sizes = [len(s) for s in splits]
    if not sizes:
        return {"count": 0, "min": 0, "max": 0, "mean": 0.0, "skew": 0.0}
    mean = sum(sizes) / len(sizes)
    max_size = max(sizes)
    skew = (max_size / mean) if mean > 0 else 0.0
    return {
        "count": len(sizes),
        "min": min(sizes),
        "max": max_size,
        "mean": round(mean, 2),
        "skew": round(skew, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Input split demo")
    parser.add_argument("--input", type=str, default=None, help="Input file path")
    parser.add_argument("--splits", type=int, default=3, help="Number of splits")
    args = parser.parse_args()

    if args.input:
        splits = split_file(args.input, args.splits)
    else:
        sample_text = (
            "the quick brown fox jumps over the lazy dog\n"
            "to be or not to be that is the question\n"
            "all that glitters is not gold\n"
            "a journey of a thousand miles begins with a single step\n"
            "the only thing we have to fear is fear itself\n"
            "in the beginning was the word\n"
            "it was the best of times it was the worst of times\n"
            "call me ishmael\n"
            "it is a truth universally acknowledged\n"
        )
        splits = split_lines(sample_text, args.splits)

    print(f"Created {len(splits)} splits:\n")
    for s in splits:
        print(f"  Split {s.split_id}: {len(s)} records, "
              f"{s.byte_length} bytes from '{s.source}'")
        for key, val in s.records[:3]:
            print(f"    [{key}] {val[:60]}...")
        if len(s.records) > 3:
            print(f"    ... and {len(s.records) - 3} more")

    stats = estimate_split_sizes(splits)
    print(f"\nSplit statistics: {stats}")
