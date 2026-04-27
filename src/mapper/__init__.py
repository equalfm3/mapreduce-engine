"""Mapper — map task execution, input splitting, and local combining."""

from src.mapper.map_task import (
    MapFn, MapResult, MAP_FUNCTIONS,
    execute_map_task, run_map_phase,
    wordcount_map, inverted_index_map,
)
from src.mapper.input_split import InputSplit, split_lines, split_records, split_file
from src.mapper.combiner import combine, sum_combiner, count_combiner, max_combiner

__all__ = [
    "MapFn", "MapResult", "MAP_FUNCTIONS",
    "execute_map_task", "run_map_phase",
    "wordcount_map", "inverted_index_map",
    "InputSplit", "split_lines", "split_records", "split_file",
    "combine", "sum_combiner", "count_combiner", "max_combiner",
]
