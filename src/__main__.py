"""Main entry point for the MapReduce engine.

Runs a complete MapReduce job demonstrating the full pipeline:
input splitting, map phase, shuffle, reduce phase, and output.
"""

from __future__ import annotations

import argparse

from src.scheduler.task_scheduler import (
    JobConfig, TaskScheduler, print_job_result,
)


SAMPLE_TEXT = """\
the quick brown fox jumps over the lazy dog
the fox the fox the quick quick brown
lazy lazy dog dog dog jumps jumps
over the quick brown fox and the lazy dog
the brown dog jumps over the quick fox
fox fox fox brown brown lazy
the the the quick quick over over
dog jumps fox brown the lazy quick
to be or not to be that is the question
all that glitters is not gold
a journey of a thousand miles begins with a single step
the only thing we have to fear is fear itself
"""


def main() -> None:
    """Run a MapReduce job from the command line."""
    parser = argparse.ArgumentParser(
        description="MapReduce Engine — run a complete MapReduce job"
    )
    parser.add_argument("--input", type=str, default=None,
                        help="Input file path (uses sample text if omitted)")
    parser.add_argument("--job", default="wordcount", help="Job name")
    parser.add_argument("--mappers", type=int, default=4,
                        help="Number of map tasks")
    parser.add_argument("--reducers", type=int, default=2,
                        help="Number of reduce tasks")
    parser.add_argument("--combine", action="store_true",
                        help="Enable local combiner")
    parser.add_argument("--speculative", action="store_true",
                        help="Enable speculative execution")
    parser.add_argument("--straggler-threshold", type=float, default=1.5,
                        help="Straggler detection threshold multiplier")
    args = parser.parse_args()

    if args.input:
        with open(args.input, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = SAMPLE_TEXT

    config = JobConfig(
        job_name=args.job,
        num_mappers=args.mappers,
        num_reducers=args.reducers,
        use_combiner=args.combine,
        speculative=args.speculative,
        straggler_threshold=args.straggler_threshold,
    )

    scheduler = TaskScheduler(config)
    result = scheduler.run(text)
    print_job_result(result)


if __name__ == "__main__":
    main()
