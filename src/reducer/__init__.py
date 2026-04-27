"""Reducer — reduce task execution, output writing, and multi-way merge."""

from src.reducer.reduce_task import (
    ReduceFn, ReduceResult, REDUCE_FUNCTIONS,
    execute_reduce_task, run_reduce_phase,
    sum_reduce, count_reduce, max_reduce,
)
from src.reducer.output_writer import (
    OutputWriter, TextWriter, JsonWriter, CsvWriter, MemoryWriter, create_writer,
)
from src.reducer.merge import merge_sorted_streams, group_sorted, merge_and_group

__all__ = [
    "ReduceFn", "ReduceResult", "REDUCE_FUNCTIONS",
    "execute_reduce_task", "run_reduce_phase",
    "sum_reduce", "count_reduce", "max_reduce",
    "OutputWriter", "TextWriter", "JsonWriter", "CsvWriter",
    "MemoryWriter", "create_writer",
    "merge_sorted_streams", "group_sorted", "merge_and_group",
]
