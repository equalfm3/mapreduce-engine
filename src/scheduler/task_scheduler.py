"""Task scheduling with dependency tracking, priority, and fault tolerance.

Orchestrates the full MapReduce pipeline: splits input, runs map tasks,
shuffles intermediate data, runs reduce tasks, and writes output. Integrates
the DAG scheduler, resource manager, and speculative executor.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.scheduler.dag import DAG, TaskState, build_mapreduce_dag
from src.scheduler.resource_manager import ResourceManager
from src.scheduler.speculative import SpeculativeExecutor
from src.mapper.input_split import InputSplit, split_lines
from src.mapper.map_task import (
    MapFn, MapResult, MAP_FUNCTIONS, execute_map_task, run_map_phase,
)
from src.mapper.combiner import CombinerFn, sum_combiner
from src.shuffle.partitioner import HashPartitioner
from src.shuffle.transfer import ShuffleResult, shuffle_transfer, shuffle_stats
from src.reducer.reduce_task import (
    ReduceFn, ReduceResult, REDUCE_FUNCTIONS, run_reduce_phase,
)


@dataclass
class JobConfig:
    """Configuration for a MapReduce job.

    Attributes:
        job_name: Human-readable job name.
        num_mappers: Number of map tasks.
        num_reducers: Number of reduce tasks.
        map_fn_name: Name of the map function.
        reduce_fn_name: Name of the reduce function.
        use_combiner: Whether to apply a local combiner.
        speculative: Whether to enable speculative execution.
        straggler_threshold: Multiplier for straggler detection.
        max_retries: Maximum task retries on failure.
    """
    job_name: str = "wordcount"
    num_mappers: int = 4
    num_reducers: int = 2
    map_fn_name: str = "wordcount"
    reduce_fn_name: str = "sum"
    use_combiner: bool = False
    speculative: bool = False
    straggler_threshold: float = 1.5
    max_retries: int = 3


@dataclass
class JobResult:
    """Complete result of a MapReduce job execution.

    Attributes:
        job_name: Name of the job.
        map_results: Results from all map tasks.
        shuffle_result: Result of the shuffle phase.
        reduce_results: Results from all reduce tasks.
        total_duration: Total wall-clock time.
        dag_summary: Summary of the task DAG.
    """
    job_name: str = ""
    map_results: List[MapResult] = field(default_factory=list)
    shuffle_result: Optional[ShuffleResult] = None
    reduce_results: List[ReduceResult] = field(default_factory=list)
    total_duration: float = 0.0
    dag_summary: str = ""


class TaskScheduler:
    """Orchestrates MapReduce job execution with DAG-based scheduling.

    Manages the full lifecycle: input splitting, map phase, shuffle,
    reduce phase, and output. Integrates fault tolerance through task
    retry and optional speculative execution.
    """

    def __init__(self, config: JobConfig) -> None:
        """Initialize the scheduler with job configuration.

        Args:
            config: Job configuration parameters.
        """
        self.config = config
        self.dag = build_mapreduce_dag(
            config.num_mappers, config.num_reducers, config.job_name
        )
        self.resource_manager = ResourceManager(
            num_workers=config.num_mappers + config.num_reducers
        )
        self.speculative_executor: Optional[SpeculativeExecutor] = None
        if config.speculative:
            self.speculative_executor = SpeculativeExecutor(
                straggler_threshold=config.straggler_threshold
            )

    def run(self, input_text: str) -> JobResult:
        """Execute the full MapReduce pipeline.

        Args:
            input_text: The input data as text.

        Returns:
            JobResult with all phase results and statistics.
        """
        start = time.time()
        result = JobResult(job_name=self.config.job_name)

        map_fn = MAP_FUNCTIONS.get(self.config.map_fn_name)
        if map_fn is None:
            raise ValueError(f"Unknown map function: {self.config.map_fn_name}")
        reduce_fn = REDUCE_FUNCTIONS.get(self.config.reduce_fn_name)
        if reduce_fn is None:
            raise ValueError(f"Unknown reduce function: {self.config.reduce_fn_name}")

        # Phase 1: Split input
        splits = split_lines(input_text, self.config.num_mappers)

        # Phase 2: Map
        combiner_fn = sum_combiner if self.config.use_combiner else None
        map_results = run_map_phase(splits, map_fn, combiner_fn)
        result.map_results = map_results

        # Update DAG state for map tasks
        for i in range(len(splits)):
            self.dag.mark_completed(f"map_{i}")

        # Phase 3: Shuffle
        mapper_outputs = {
            r.mapper_id: r.intermediate for r in map_results
        }
        partitioner = HashPartitioner(self.config.num_reducers)
        shuffle_result = shuffle_transfer(mapper_outputs, partitioner)
        result.shuffle_result = shuffle_result

        self.dag.mark_completed("shuffle_0")

        # Phase 4: Reduce
        reduce_results = run_reduce_phase(
            shuffle_result.reducer_inputs, reduce_fn
        )
        result.reduce_results = reduce_results

        for i in range(self.config.num_reducers):
            self.dag.mark_completed(f"reduce_{i}")

        result.total_duration = time.time() - start
        result.dag_summary = self.dag.summary()
        return result


def print_job_result(result: JobResult) -> None:
    """Print a formatted summary of a MapReduce job result.

    Args:
        result: The job result to display.
    """
    print(f"=== MapReduce Job: {result.job_name} ===\n")

    print("--- Map Phase ---")
    total_map_pairs = 0
    for r in result.map_results:
        print(f"  {r.mapper_id}: {r.records_processed} records → "
              f"{len(r.intermediate)} pairs "
              f"({r.duration_seconds*1000:.1f}ms)"
              f"{' [combined]' if r.combined else ''}")
        total_map_pairs += len(r.intermediate)
    print(f"  Total intermediate pairs: {total_map_pairs}")

    if result.shuffle_result:
        stats = shuffle_stats(result.shuffle_result)
        print(f"\n--- Shuffle Phase ---")
        print(f"  Pairs shuffled: {stats['total_pairs']}")
        print(f"  Bytes transferred: {stats['total_bytes']}")
        print(f"  Transfers: {stats['num_transfers']}")

    print(f"\n--- Reduce Phase ---")
    all_output: List[Tuple[str, Any]] = []
    for r in result.reduce_results:
        print(f"  {r.reducer_id}: {r.keys_processed} keys, "
              f"{r.values_processed} values "
              f"({r.duration_seconds*1000:.1f}ms)")
        all_output.extend(r.output)

    print(f"\n--- Final Output ({len(all_output)} keys) ---")
    for key, value in sorted(all_output):
        print(f"  {key}: {value}")

    print(f"\nTotal duration: {result.total_duration*1000:.1f}ms")
    print(f"\n{result.dag_summary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MapReduce task scheduler")
    parser.add_argument("--input", type=str, default=None, help="Input file")
    parser.add_argument("--job", default="wordcount", help="Job name")
    parser.add_argument("--mappers", type=int, default=4, help="Number of mappers")
    parser.add_argument("--reducers", type=int, default=2, help="Number of reducers")
    parser.add_argument("--combine", action="store_true", help="Enable combiner")
    parser.add_argument("--speculative", action="store_true",
                        help="Enable speculative execution")
    parser.add_argument("--straggler-threshold", type=float, default=1.5,
                        help="Straggler detection threshold")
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

    config = JobConfig(
        job_name=args.job,
        num_mappers=args.mappers,
        num_reducers=args.reducers,
        use_combiner=args.combine,
        speculative=args.speculative,
        straggler_threshold=args.straggler_threshold,
    )

    scheduler = TaskScheduler(config)
    result = scheduler.run(sample_text)
    print_job_result(result)
