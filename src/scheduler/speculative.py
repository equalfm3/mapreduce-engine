"""Speculative execution for straggler mitigation in MapReduce.

Monitors running task durations and launches backup copies of tasks
that are significantly slower than the median. Uses the first result
that completes and cancels the duplicate.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class TaskProgress:
    """Tracks progress of a running task.

    Attributes:
        task_id: Unique task identifier.
        worker_id: Worker executing this task.
        start_time: When execution began.
        estimated_fraction: Estimated completion fraction (0.0 to 1.0).
        is_speculative: Whether this is a backup copy.
        original_task_id: If speculative, the ID of the original task.
    """
    task_id: str
    worker_id: str
    start_time: float = field(default_factory=time.time)
    estimated_fraction: float = 0.0
    is_speculative: bool = False
    original_task_id: Optional[str] = None


class SpeculativeExecutor:
    """Detects stragglers and launches speculative backup tasks.

    When most tasks in a phase have completed, tasks running significantly
    longer than the median are candidates for speculative execution. A
    backup copy is launched on another worker; whichever finishes first wins.

    Attributes:
        straggler_threshold: Multiplier over median duration to trigger speculation.
        min_completed_fraction: Minimum fraction of tasks completed before speculating.
    """

    def __init__(
        self,
        straggler_threshold: float = 1.5,
        min_completed_fraction: float = 0.75,
    ) -> None:
        """Initialize the speculative executor.

        Args:
            straggler_threshold: Duration multiplier to identify stragglers.
            min_completed_fraction: Fraction of tasks that must complete
                before speculation begins.
        """
        self.straggler_threshold = straggler_threshold
        self.min_completed_fraction = min_completed_fraction
        self._running: Dict[str, TaskProgress] = {}
        self._completed_durations: List[float] = []
        self._speculative_pairs: Dict[str, str] = {}  # original -> backup
        self._cancelled: Set[str] = set()

    @property
    def running(self) -> Dict[str, TaskProgress]:
        """Currently running tasks."""
        return self._running

    def start_task(self, task_id: str, worker_id: str) -> None:
        """Register a task as started.

        Args:
            task_id: The task being started.
            worker_id: The worker executing it.
        """
        self._running[task_id] = TaskProgress(
            task_id=task_id, worker_id=worker_id
        )

    def complete_task(self, task_id: str) -> Optional[str]:
        """Register a task as completed and cancel any speculative duplicate.

        Args:
            task_id: The completed task.

        Returns:
            Task ID of the cancelled duplicate, or None.
        """
        progress = self._running.pop(task_id, None)
        if progress is None:
            return None

        duration = time.time() - progress.start_time
        self._completed_durations.append(duration)

        cancelled_id: Optional[str] = None

        if progress.is_speculative and progress.original_task_id:
            original = progress.original_task_id
            if original in self._running:
                self._cancelled.add(original)
                self._running.pop(original, None)
                cancelled_id = original
            self._speculative_pairs.pop(original, None)
        else:
            backup = self._speculative_pairs.pop(task_id, None)
            if backup and backup in self._running:
                self._cancelled.add(backup)
                self._running.pop(backup, None)
                cancelled_id = backup

        return cancelled_id

    def update_progress(self, task_id: str, fraction: float) -> None:
        """Update the estimated completion fraction for a task.

        Args:
            task_id: The task to update.
            fraction: Estimated completion (0.0 to 1.0).
        """
        if task_id in self._running:
            self._running[task_id].estimated_fraction = min(1.0, max(0.0, fraction))

    def detect_stragglers(self, total_tasks: int) -> List[str]:
        """Identify tasks that are running significantly slower than average.

        Args:
            total_tasks: Total number of tasks in this phase.

        Returns:
            List of task IDs identified as stragglers.
        """
        completed = len(self._completed_durations)
        if completed < max(1, int(total_tasks * self.min_completed_fraction)):
            return []
        if not self._completed_durations:
            return []

        median_duration = statistics.median(self._completed_durations)
        threshold = median_duration * self.straggler_threshold
        now = time.time()

        stragglers: List[str] = []
        for tid, progress in self._running.items():
            if progress.is_speculative:
                continue
            if tid in self._speculative_pairs:
                continue
            elapsed = now - progress.start_time
            if elapsed > threshold:
                stragglers.append(tid)
        return stragglers

    def create_speculative_task(
        self, original_task_id: str, backup_worker_id: str
    ) -> Optional[str]:
        """Launch a speculative backup for a straggler task.

        Args:
            original_task_id: The straggler task to back up.
            backup_worker_id: Worker to run the backup on.

        Returns:
            The backup task ID, or None if already speculated.
        """
        if original_task_id in self._speculative_pairs:
            return None
        if original_task_id not in self._running:
            return None

        backup_id = f"{original_task_id}_spec"
        self._running[backup_id] = TaskProgress(
            task_id=backup_id,
            worker_id=backup_worker_id,
            is_speculative=True,
            original_task_id=original_task_id,
        )
        self._speculative_pairs[original_task_id] = backup_id
        return backup_id

    def get_stats(self) -> Dict[str, object]:
        """Return statistics about speculative execution.

        Returns:
            Dictionary with speculation metrics.
        """
        return {
            "running_tasks": len(self._running),
            "completed_tasks": len(self._completed_durations),
            "active_speculations": len(self._speculative_pairs),
            "total_cancelled": len(self._cancelled),
            "median_duration": (
                statistics.median(self._completed_durations)
                if self._completed_durations else 0.0
            ),
            "threshold": self.straggler_threshold,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speculative execution demo")
    parser.add_argument("--tasks", type=int, default=8, help="Number of tasks")
    parser.add_argument("--threshold", type=float, default=1.5,
                        help="Straggler threshold multiplier")
    args = parser.parse_args()

    spec = SpeculativeExecutor(straggler_threshold=args.threshold)
    total = args.tasks

    print(f"Simulating {total} tasks with straggler threshold {args.threshold}x\n")

    durations = [random.uniform(0.5, 1.5) for _ in range(total)]
    straggler_idx = random.randint(0, total - 1)
    durations[straggler_idx] = 5.0  # inject a straggler
    print(f"Task durations: {[f'{d:.1f}s' for d in durations]}")
    print(f"Straggler: task_{straggler_idx} (5.0s)\n")

    base_time = time.time()
    for i in range(total):
        spec.start_task(f"task_{i}", f"worker_{i % 4}")
        spec._running[f"task_{i}"].start_time = base_time

    # Simulate fast tasks completing
    for i in range(total):
        if i == straggler_idx:
            continue
        spec._running[f"task_{i}"].start_time = base_time - durations[i]
        spec.complete_task(f"task_{i}")

    # Now detect stragglers
    spec._running[f"task_{straggler_idx}"].start_time = base_time - 3.0
    stragglers = spec.detect_stragglers(total)
    print(f"Detected stragglers: {stragglers}")

    for sid in stragglers:
        backup = spec.create_speculative_task(sid, "worker_backup")
        print(f"  Launched backup: {backup}")

    # Backup finishes first
    for sid in stragglers:
        backup_id = f"{sid}_spec"
        cancelled = spec.complete_task(backup_id)
        print(f"  Backup completed, cancelled original: {cancelled}")

    print(f"\nStats: {spec.get_stats()}")
