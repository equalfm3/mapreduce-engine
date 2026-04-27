"""Map task execution with input split processing.

Executes user-defined map functions over input splits, producing
intermediate key-value pairs. Supports optional local combining
and tracks per-mapper statistics.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.mapper.input_split import InputSplit, split_lines
from src.mapper.combiner import CombinerFn, combine, sum_combiner


MapFn = Callable[[Any, Any], List[Tuple[Any, Any]]]


@dataclass
class MapResult:
    """Output of a single map task.

    Attributes:
        mapper_id: Identifier of the mapper that produced this result.
        intermediate: List of (key, value) pairs emitted by the map function.
        records_processed: Number of input records processed.
        duration_seconds: Wall-clock execution time.
        combined: Whether a combiner was applied.
    """
    mapper_id: str
    intermediate: List[Tuple[Any, Any]] = field(default_factory=list)
    records_processed: int = 0
    duration_seconds: float = 0.0
    combined: bool = False


def wordcount_map(_key: Any, value: str) -> List[Tuple[str, int]]:
    """Map function for word count: emit (word, 1) for each word.

    Args:
        _key: Input key (line number, unused).
        value: Input value (a line of text).

    Returns:
        List of (word, 1) pairs.
    """
    pairs: List[Tuple[str, int]] = []
    for word in value.lower().split():
        cleaned = "".join(c for c in word if c.isalnum())
        if cleaned:
            pairs.append((cleaned, 1))
    return pairs


def inverted_index_map(key: Any, value: str) -> List[Tuple[str, Any]]:
    """Map function for inverted index: emit (word, doc_id) for each word.

    Args:
        key: Document identifier.
        value: Document text.

    Returns:
        List of (word, doc_id) pairs.
    """
    seen: set = set()
    pairs: List[Tuple[str, Any]] = []
    for word in value.lower().split():
        cleaned = "".join(c for c in word if c.isalnum())
        if cleaned and cleaned not in seen:
            pairs.append((cleaned, key))
            seen.add(cleaned)
    return pairs


def grep_map_factory(pattern: str) -> MapFn:
    """Create a map function that filters lines matching a pattern.

    Args:
        pattern: Substring to search for.

    Returns:
        A map function that emits matching lines.
    """
    def grep_map(key: Any, value: str) -> List[Tuple[Any, str]]:
        """Filter lines containing the pattern."""
        if pattern.lower() in value.lower():
            return [(key, value)]
        return []
    return grep_map


MAP_FUNCTIONS: Dict[str, MapFn] = {
    "wordcount": wordcount_map,
    "inverted_index": inverted_index_map,
}


def execute_map_task(
    mapper_id: str,
    split: InputSplit,
    map_fn: MapFn,
    combiner_fn: Optional[CombinerFn] = None,
) -> MapResult:
    """Execute a map task over an input split.

    Applies the map function to each record in the split, collects
    intermediate key-value pairs, and optionally applies a combiner.

    Args:
        mapper_id: Identifier for this mapper.
        split: The input split to process.
        map_fn: The user-defined map function.
        combiner_fn: Optional combiner for local pre-aggregation.

    Returns:
        MapResult with intermediate pairs and execution statistics.
    """
    start = time.time()
    intermediate: List[Tuple[Any, Any]] = []

    for key, value in split.records:
        pairs = map_fn(key, value)
        intermediate.extend(pairs)

    combined = False
    if combiner_fn is not None:
        intermediate = combine(intermediate, combiner_fn)
        combined = True

    duration = time.time() - start
    return MapResult(
        mapper_id=mapper_id,
        intermediate=intermediate,
        records_processed=len(split.records),
        duration_seconds=duration,
        combined=combined,
    )


def run_map_phase(
    splits: List[InputSplit],
    map_fn: MapFn,
    combiner_fn: Optional[CombinerFn] = None,
) -> List[MapResult]:
    """Run the map phase across all splits sequentially.

    Args:
        splits: List of input splits, one per mapper.
        map_fn: The user-defined map function.
        combiner_fn: Optional combiner for local pre-aggregation.

    Returns:
        List of MapResult objects, one per mapper.
    """
    results: List[MapResult] = []
    for split in splits:
        mapper_id = f"mapper_{split.split_id}"
        result = execute_map_task(mapper_id, split, map_fn, combiner_fn)
        results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map task execution")
    parser.add_argument("--input", type=str, default=None, help="Input file")
    parser.add_argument("--job", default="wordcount",
                        choices=list(MAP_FUNCTIONS.keys()), help="Job type")
    parser.add_argument("--mappers", type=int, default=4, help="Number of mappers")
    parser.add_argument("--combine", action="store_true", help="Enable combiner")
    args = parser.parse_args()

    sample_text = (
        "the quick brown fox jumps over the lazy dog\n"
        "the fox the fox the quick quick brown\n"
        "lazy lazy dog dog dog jumps jumps\n"
        "over the quick brown fox and the lazy dog\n"
        "the brown dog jumps over the quick fox\n"
        "fox fox fox brown brown lazy\n"
        "the the the quick quick over over\n"
        "dog jumps fox brown the lazy quick\n"
    )

    if args.input:
        with open(args.input, "r") as f:
            sample_text = f.read()

    splits = split_lines(sample_text, args.mappers)
    map_fn = MAP_FUNCTIONS[args.job]
    combiner_fn = sum_combiner if args.combine else None

    print(f"Job: {args.job} | Mappers: {len(splits)} | Combiner: {args.combine}\n")

    results = run_map_phase(splits, map_fn, combiner_fn)

    total_pairs = 0
    for r in results:
        print(f"{r.mapper_id}: {r.records_processed} records → "
              f"{len(r.intermediate)} pairs ({r.duration_seconds*1000:.1f}ms)"
              f"{' [combined]' if r.combined else ''}")
        total_pairs += len(r.intermediate)
        for k, v in r.intermediate[:5]:
            print(f"    ({k}, {v})")
        if len(r.intermediate) > 5:
            print(f"    ... and {len(r.intermediate) - 5} more")

    print(f"\nTotal intermediate pairs: {total_pairs}")
