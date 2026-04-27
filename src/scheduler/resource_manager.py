"""Worker pool management and task assignment for the MapReduce scheduler.

Manages a pool of worker slots, assigns tasks to available workers,
tracks worker health, and handles worker failures with task reassignment.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Set


class WorkerState(Enum):
    """Health states for a worker."""
    IDLE = auto()
    BUSY = auto()
    FAILED = auto()


@dataclass
class Worker:
    """A compute worker that can execute tasks.

    Attributes:
        worker_id: Unique identifier.
        state: Current health state.
        current_task: ID of the task currently assigned, or None.
        completed_tasks: Set of task IDs this worker has completed.
        capacity: Maximum concurrent tasks (for future multi-slot workers).
        heartbeat_ts: Timestamp of last heartbeat.
    """
    worker_id: str
    state: WorkerState = WorkerState.IDLE
    current_task: Optional[str] = None
    completed_tasks: Set[str] = field(default_factory=set)
    capacity: int = 1
    heartbeat_ts: float = field(default_factory=time.time)


@dataclass
class TaskAssignment:
    """Record of a task assigned to a worker.

    Attributes:
        task_id: The assigned task.
        worker_id: The worker executing it.
        start_time: When the assignment was made.
        end_time: When the task completed (None if still running).
    """
    task_id: str
    worker_id: str
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None


class ResourceManager:
    """Manages worker pool and task-to-worker assignments.

    Tracks which workers are available, assigns tasks to idle workers,
    detects worker failures via heartbeat timeout, and reassigns tasks
    from failed workers.
    """

    def __init__(
        self,
        num_workers: int = 4,
        heartbeat_timeout: float = 30.0,
    ) -> None:
        """Initialize the resource manager with a worker pool.

        Args:
            num_workers: Number of workers in the pool.
            heartbeat_timeout: Seconds before a worker is considered dead.
        """
        self._workers: Dict[str, Worker] = {}
        self._assignments: Dict[str, TaskAssignment] = {}
        self._heartbeat_timeout = heartbeat_timeout
        for i in range(num_workers):
            wid = f"worker_{i}"
            self._workers[wid] = Worker(worker_id=wid)

    @property
    def workers(self) -> Dict[str, Worker]:
        """All workers in the pool."""
        return self._workers

    @property
    def assignments(self) -> Dict[str, TaskAssignment]:
        """All current task assignments (task_id -> assignment)."""
        return self._assignments

    def get_idle_workers(self) -> List[str]:
        """Return IDs of workers that are idle and available.

        Returns:
            List of worker IDs in IDLE state.
        """
        return [
            wid for wid, w in self._workers.items()
            if w.state == WorkerState.IDLE
        ]

    def assign_task(self, task_id: str, worker_id: Optional[str] = None) -> Optional[str]:
        """Assign a task to a worker.

        Args:
            task_id: The task to assign.
            worker_id: Specific worker to use, or None for auto-select.

        Returns:
            The worker ID the task was assigned to, or None if no worker available.
        """
        if worker_id is None:
            idle = self.get_idle_workers()
            if not idle:
                return None
            worker_id = idle[0]

        worker = self._workers.get(worker_id)
        if worker is None or worker.state != WorkerState.IDLE:
            return None

        worker.state = WorkerState.BUSY
        worker.current_task = task_id
        self._assignments[task_id] = TaskAssignment(
            task_id=task_id, worker_id=worker_id
        )
        return worker_id

    def complete_task(self, task_id: str) -> Optional[str]:
        """Mark a task as completed and free its worker.

        Args:
            task_id: The completed task.

        Returns:
            The worker ID that was freed, or None if task not found.
        """
        assignment = self._assignments.get(task_id)
        if assignment is None:
            return None
        assignment.end_time = time.time()
        worker = self._workers[assignment.worker_id]
        worker.state = WorkerState.IDLE
        worker.current_task = None
        worker.completed_tasks.add(task_id)
        return assignment.worker_id

    def fail_worker(self, worker_id: str) -> List[str]:
        """Mark a worker as failed and return tasks that need reassignment.

        When a worker fails, its running task and all completed map tasks
        need re-execution (their output was on local disk).

        Args:
            worker_id: The failed worker.

        Returns:
            List of task IDs that need to be re-executed.
        """
        worker = self._workers.get(worker_id)
        if worker is None:
            return []
        worker.state = WorkerState.FAILED
        tasks_to_redo: List[str] = []
        if worker.current_task:
            tasks_to_redo.append(worker.current_task)
            worker.current_task = None
        return tasks_to_redo

    def heartbeat(self, worker_id: str) -> None:
        """Update the heartbeat timestamp for a worker.

        Args:
            worker_id: The worker sending the heartbeat.
        """
        if worker_id in self._workers:
            self._workers[worker_id].heartbeat_ts = time.time()

    def check_health(self) -> List[str]:
        """Check for workers that have missed their heartbeat deadline.

        Returns:
            List of worker IDs that appear to have failed.
        """
        now = time.time()
        failed: List[str] = []
        for wid, worker in self._workers.items():
            if worker.state == WorkerState.FAILED:
                continue
            if now - worker.heartbeat_ts > self._heartbeat_timeout:
                failed.append(wid)
        return failed

    def utilization(self) -> float:
        """Compute current worker utilization as a fraction.

        Returns:
            Fraction of non-failed workers that are busy (0.0 to 1.0).
        """
        active = [w for w in self._workers.values() if w.state != WorkerState.FAILED]
        if not active:
            return 0.0
        busy = sum(1 for w in active if w.state == WorkerState.BUSY)
        return busy / len(active)

    def summary(self) -> str:
        """Return a human-readable summary of the resource pool."""
        lines = [f"ResourceManager: {len(self._workers)} workers"]
        for wid, w in sorted(self._workers.items()):
            task_info = f" task={w.current_task}" if w.current_task else ""
            lines.append(f"  {wid}: {w.state.name}{task_info} "
                         f"completed={len(w.completed_tasks)}")
        lines.append(f"Utilization: {self.utilization():.0%}")
        return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resource manager demo")
    parser.add_argument("--workers", type=int, default=4, help="Number of workers")
    args = parser.parse_args()

    rm = ResourceManager(num_workers=args.workers)
    print(rm.summary())
    print()

    tasks = ["map_0", "map_1", "map_2", "map_3", "reduce_0", "reduce_1"]
    print("--- Assigning tasks ---")
    for tid in tasks:
        wid = rm.assign_task(tid)
        if wid:
            print(f"  {tid} → {wid}")
        else:
            print(f"  {tid} → no worker available (queued)")

    print(f"\n{rm.summary()}\n")

    print("--- Completing map_0, map_1 ---")
    rm.complete_task("map_0")
    rm.complete_task("map_1")
    print(rm.summary())
    print()

    print("--- Failing worker_2 (running map_2) ---")
    lost = rm.fail_worker("worker_2")
    print(f"Tasks to re-execute: {lost}")
    print(rm.summary())

    print("\n--- Assigning queued tasks to freed workers ---")
    for tid in ["reduce_0", "reduce_1", "map_2"]:
        wid = rm.assign_task(tid)
        if wid:
            print(f"  {tid} → {wid}")
