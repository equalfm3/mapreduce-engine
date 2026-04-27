"""DAG representation and topological ordering for MapReduce task graphs.

Supports topological sort, critical path analysis, and ready-task identification.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


class TaskState(Enum):
    """Lifecycle states for a DAG task."""
    PENDING = auto()
    READY = auto()
    ASSIGNED = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    SPECULATED = auto()


@dataclass
class TaskNode:
    """A single task in the DAG.

    Attributes:
        task_id: Unique identifier for this task.
        task_type: Category of task (map, reduce, shuffle, combine).
        state: Current lifecycle state.
        dependencies: Set of task IDs this task depends on.
        dependents: Set of task IDs that depend on this task.
        estimated_duration: Estimated execution time in seconds.
        metadata: Arbitrary data attached to the task.
        retries: Number of times this task has been retried.
        max_retries: Maximum allowed retries before permanent failure.
    """
    task_id: str
    task_type: str = "generic"
    state: TaskState = TaskState.PENDING
    dependencies: Set[str] = field(default_factory=set)
    dependents: Set[str] = field(default_factory=set)
    estimated_duration: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    retries: int = 0
    max_retries: int = 3


class DAG:
    """Directed acyclic graph for task dependency management.

    Supports adding tasks with dependencies, topological ordering,
    critical path computation, and identification of ready tasks.
    """

    def __init__(self) -> None:
        """Initialize an empty DAG."""
        self._nodes: Dict[str, TaskNode] = {}

    @property
    def nodes(self) -> Dict[str, TaskNode]:
        """All task nodes in the DAG."""
        return self._nodes

    def add_task(
        self,
        task_id: str,
        task_type: str = "generic",
        dependencies: Optional[Set[str]] = None,
        estimated_duration: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TaskNode:
        """Add a task node to the DAG.

        Args:
            task_id: Unique identifier for the task.
            task_type: Category of the task.
            dependencies: Set of task IDs this task depends on.
            estimated_duration: Estimated execution time in seconds.
            metadata: Arbitrary metadata for the task.

        Returns:
            The created TaskNode.

        Raises:
            ValueError: If task_id already exists or a dependency is missing.
        """
        if task_id in self._nodes:
            raise ValueError(f"Task '{task_id}' already exists in DAG")
        deps = dependencies or set()
        for dep_id in deps:
            if dep_id not in self._nodes:
                raise ValueError(f"Dependency '{dep_id}' not found in DAG")
        node = TaskNode(
            task_id=task_id,
            task_type=task_type,
            dependencies=set(deps),
            estimated_duration=estimated_duration,
            metadata=metadata or {},
        )
        self._nodes[task_id] = node
        for dep_id in deps:
            self._nodes[dep_id].dependents.add(task_id)
        return node

    def topological_sort(self) -> List[str]:
        """Return task IDs in a valid topological order (Kahn's algorithm).

        Returns:
            List of task IDs where every task appears after its dependencies.

        Raises:
            ValueError: If the graph contains a cycle.
        """
        in_degree: Dict[str, int] = {
            tid: len(node.dependencies) for tid, node in self._nodes.items()
        }
        queue: deque[str] = deque(
            tid for tid, deg in in_degree.items() if deg == 0
        )
        order: List[str] = []
        while queue:
            tid = queue.popleft()
            order.append(tid)
            for dep_tid in self._nodes[tid].dependents:
                in_degree[dep_tid] -= 1
                if in_degree[dep_tid] == 0:
                    queue.append(dep_tid)
        if len(order) != len(self._nodes):
            raise ValueError("DAG contains a cycle — topological sort impossible")
        return order

    def get_ready_tasks(self) -> List[str]:
        """Return task IDs whose dependencies are all completed.

        Returns:
            List of task IDs in PENDING state with all deps COMPLETED.
        """
        ready: List[str] = []
        for tid, node in self._nodes.items():
            if node.state != TaskState.PENDING:
                continue
            all_deps_done = all(
                self._nodes[d].state == TaskState.COMPLETED
                for d in node.dependencies
            )
            if all_deps_done:
                ready.append(tid)
        return ready

    def mark_completed(self, task_id: str) -> List[str]:
        """Mark a task as completed and return newly ready tasks.

        Args:
            task_id: The task to mark completed.

        Returns:
            List of task IDs that became ready as a result.
        """
        self._nodes[task_id].state = TaskState.COMPLETED
        newly_ready: List[str] = []
        for dep_tid in self._nodes[task_id].dependents:
            dep_node = self._nodes[dep_tid]
            if dep_node.state != TaskState.PENDING:
                continue
            if all(
                self._nodes[d].state == TaskState.COMPLETED
                for d in dep_node.dependencies
            ):
                newly_ready.append(dep_tid)
        return newly_ready

    def mark_failed(self, task_id: str) -> bool:
        """Mark a task as failed and attempt retry.

        Args:
            task_id: The task that failed.

        Returns:
            True if the task can be retried, False if max retries exceeded.
        """
        node = self._nodes[task_id]
        node.retries += 1
        if node.retries <= node.max_retries:
            node.state = TaskState.PENDING
            return True
        node.state = TaskState.FAILED
        return False

    def critical_path(self) -> Tuple[List[str], float]:
        """Compute the critical path — longest chain of dependent tasks.

        Returns:
            Tuple of (path as list of task IDs, total duration).
        """
        order = self.topological_sort()
        dist: Dict[str, float] = {tid: 0.0 for tid in order}
        parent: Dict[str, Optional[str]] = {tid: None for tid in order}

        for tid in order:
            node = self._nodes[tid]
            current = dist[tid] + node.estimated_duration
            for dep_tid in node.dependents:
                if current > dist[dep_tid]:
                    dist[dep_tid] = current
                    parent[dep_tid] = tid

        end_tid = max(
            order,
            key=lambda t: dist[t] + self._nodes[t].estimated_duration,
        )
        total = dist[end_tid] + self._nodes[end_tid].estimated_duration

        path: List[str] = []
        cur: Optional[str] = end_tid
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path, total

    def summary(self) -> str:
        """Return a human-readable summary of the DAG."""
        lines = [f"DAG: {len(self._nodes)} tasks"]
        for tid in self.topological_sort():
            node = self._nodes[tid]
            deps = ", ".join(sorted(node.dependencies)) or "none"
            lines.append(
                f"  {tid} [{node.task_type}] state={node.state.name} "
                f"deps=[{deps}] est={node.estimated_duration:.1f}s"
            )
        path, duration = self.critical_path()
        lines.append(f"Critical path: {' → '.join(path)} ({duration:.1f}s)")
        return "\n".join(lines)


def build_mapreduce_dag(
    num_mappers: int = 3,
    num_reducers: int = 2,
    job_name: str = "wordcount",
) -> DAG:
    """Build a standard MapReduce DAG with map → shuffle → reduce stages.

    Args:
        num_mappers: Number of map tasks.
        num_reducers: Number of reduce tasks.
        job_name: Name of the job for metadata.

    Returns:
        A DAG representing the MapReduce pipeline.
    """
    dag = DAG()
    mapper_ids: List[str] = []
    for i in range(num_mappers):
        mid = f"map_{i}"
        dag.add_task(mid, task_type="map", estimated_duration=2.0,
                     metadata={"job": job_name, "partition": i})
        mapper_ids.append(mid)

    shuffle_id = "shuffle_0"
    dag.add_task(shuffle_id, task_type="shuffle",
                 dependencies=set(mapper_ids), estimated_duration=3.0,
                 metadata={"job": job_name})

    for i in range(num_reducers):
        rid = f"reduce_{i}"
        dag.add_task(rid, task_type="reduce",
                     dependencies={shuffle_id}, estimated_duration=2.5,
                     metadata={"job": job_name, "partition": i})
    return dag


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DAG visualization for MapReduce")
    parser.add_argument("--job", default="wordcount", help="Job name")
    parser.add_argument("--mappers", type=int, default=3, help="Number of mappers")
    parser.add_argument("--reducers", type=int, default=2, help="Number of reducers")
    parser.add_argument("--print-dag", action="store_true", help="Print DAG summary")
    args = parser.parse_args()

    dag = build_mapreduce_dag(args.mappers, args.reducers, args.job)
    print(dag.summary())
    print()

    topo = dag.topological_sort()
    print(f"Topological order: {topo}")

    ready = dag.get_ready_tasks()
    print(f"Initially ready: {ready}")

    print("\n--- Simulating execution ---")
    for tid in topo:
        dag.nodes[tid].state = TaskState.PENDING
    for tid in topo:
        print(f"Ready: {dag.get_ready_tasks()}")
        dag.nodes[tid].state = TaskState.RUNNING
        print(f"  Completed {tid}, newly ready: {dag.mark_completed(tid)}")
