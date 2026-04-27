"""Output formatting and writing for MapReduce reduce results.

Supports writing reduce output in multiple formats: plain text,
JSON, and CSV. Handles file creation, formatting, and summary
statistics for the output phase.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


class OutputWriter(ABC):
    """Base class for output format writers."""

    @abstractmethod
    def write(
        self,
        results: Sequence[Tuple[str, Any]],
        destination: str,
    ) -> int:
        """Write reduce results to a destination.

        Args:
            results: Sequence of (key, value) pairs from the reducer.
            destination: File path or output identifier.

        Returns:
            Number of records written.
        """
        ...

    @abstractmethod
    def format_record(self, key: str, value: Any) -> str:
        """Format a single key-value record as a string.

        Args:
            key: The output key.
            value: The output value.

        Returns:
            Formatted string representation.
        """
        ...


class TextWriter(OutputWriter):
    """Writes output as tab-separated key-value text."""

    def __init__(self, separator: str = "\t") -> None:
        """Initialize with a field separator.

        Args:
            separator: Character(s) between key and value.
        """
        self.separator = separator

    def format_record(self, key: str, value: Any) -> str:
        """Format as key<sep>value."""
        return f"{key}{self.separator}{value}"

    def write(
        self,
        results: Sequence[Tuple[str, Any]],
        destination: str,
    ) -> int:
        """Write results as text lines."""
        os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)
        with open(destination, "w", encoding="utf-8") as f:
            for key, value in results:
                f.write(self.format_record(key, value) + "\n")
        return len(results)


class JsonWriter(OutputWriter):
    """Writes output as JSON (one object per line or single array)."""

    def __init__(self, as_array: bool = False) -> None:
        """Initialize the JSON writer.

        Args:
            as_array: If True, write as a JSON array; otherwise JSONL.
        """
        self.as_array = as_array

    def format_record(self, key: str, value: Any) -> str:
        """Format as a JSON object string."""
        return json.dumps({"key": key, "value": value})

    def write(
        self,
        results: Sequence[Tuple[str, Any]],
        destination: str,
    ) -> int:
        """Write results as JSON."""
        os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)
        with open(destination, "w", encoding="utf-8") as f:
            if self.as_array:
                records = [{"key": k, "value": v} for k, v in results]
                json.dump(records, f, indent=2)
            else:
                for key, value in results:
                    f.write(self.format_record(key, value) + "\n")
        return len(results)


class CsvWriter(OutputWriter):
    """Writes output as CSV with header row."""

    def format_record(self, key: str, value: Any) -> str:
        """Format as CSV row string."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([key, value])
        return buf.getvalue().strip()

    def write(
        self,
        results: Sequence[Tuple[str, Any]],
        destination: str,
    ) -> int:
        """Write results as CSV."""
        os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)
        with open(destination, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["key", "value"])
            for key, value in results:
                writer.writerow([key, value])
        return len(results)


class MemoryWriter(OutputWriter):
    """Collects output in memory (for testing and pipelines)."""

    def __init__(self) -> None:
        """Initialize with an empty record list."""
        self.records: List[Tuple[str, Any]] = []

    def format_record(self, key: str, value: Any) -> str:
        """Format as tab-separated key-value."""
        return f"{key}\t{value}"

    def write(
        self,
        results: Sequence[Tuple[str, Any]],
        destination: str,
    ) -> int:
        """Append results to the in-memory record list."""
        self.records.extend(results)
        return len(results)


WRITERS: Dict[str, type] = {
    "text": TextWriter,
    "json": JsonWriter,
    "csv": CsvWriter,
    "memory": MemoryWriter,
}


def create_writer(format_name: str, **kwargs: Any) -> OutputWriter:
    """Factory function to create an output writer.

    Args:
        format_name: One of 'text', 'json', 'csv', 'memory'.
        **kwargs: Additional arguments for the writer constructor.

    Returns:
        An OutputWriter instance.

    Raises:
        ValueError: If format_name is not recognized.
    """
    cls = WRITERS.get(format_name)
    if cls is None:
        raise ValueError(f"Unknown format: {format_name}. Choose from {list(WRITERS)}")
    return cls(**kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Output writer demo")
    parser.add_argument("--format", default="text",
                        choices=list(WRITERS.keys()), help="Output format")
    parser.add_argument("--output", default=None, help="Output file path")
    args = parser.parse_args()

    sample_results: List[Tuple[str, Any]] = [
        ("apple", 42),
        ("banana", 17),
        ("cherry", 8),
        ("date", 23),
        ("elderberry", 5),
        ("fig", 31),
        ("grape", 19),
    ]

    print(f"Writing {len(sample_results)} records in {args.format} format\n")

    writer = create_writer(args.format)
    for key, value in sample_results:
        print(f"  {writer.format_record(key, value)}")

    if args.output:
        count = writer.write(sample_results, args.output)
        print(f"\nWrote {count} records to {args.output}")
    else:
        print("\n(Use --output <path> to write to file)")
