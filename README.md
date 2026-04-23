# MapReduce Engine

A from-scratch implementation of the MapReduce programming model: a DAG-based task scheduler, parallel map and reduce phases, a shuffle layer for redistributing intermediate data by key, configurable partitioning strategies, and fault tolerance through task re-execution. Built in Python with multiprocessing, allowing you to run real MapReduce jobs on your machine and observe how data flows through the pipeline. Demonstrates the framework that enabled Google to process the entire web — and why the map-shuffle-reduce pattern remains the foundation of modern data processing systems like Spark, Flink, and Hadoop.

## Theory & Background

### The Key Insight

Most large-scale data processing can be decomposed into two phases: **map** (apply a function to each record independently) and **reduce** (aggregate records with the same key). This decomposition is powerful because the map phase is embarrassingly parallel — each record can be processed independently on any machine — and the reduce phase is parallel across keys. The framework handles all the hard parts: distributing data, scheduling tasks, shuffling intermediate results, and recovering from failures.

The programmer writes two functions:
- `map(key, value) → list[(key', value')]` — transforms each input record into zero or more intermediate key-value pairs
- `reduce(key', list[value']) → list[value'']` — aggregates all values for a given intermediate key

Everything else — splitting input, distributing work, shuffling data between map and reduce, handling failures — is the framework's responsibility. This separation of concerns is what makes MapReduce scalable: the same user code runs on 10 machines or 10,000.

### The MapReduce Pipeline

A MapReduce job flows through four phases:

1. **Split**: The input is divided into $M$ splits, one per map task
2. **Map**: Each mapper processes its split, producing intermediate key-value pairs
3. **Shuffle**: Intermediate pairs are partitioned by key and transferred to the appropriate reducer
4. **Reduce**: Each reducer processes all values for its assigned keys, producing the final output

```mermaid
flowchart LR
    Input["Input Data"] --> Split["Split into M chunks"]

    Split --> M1["Mapper 1"]
    Split --> M2["Mapper 2"]
    Split --> M3["Mapper 3"]

    M1 --> Shuffle["Shuffle & Sort"]
    M2 --> Shuffle
    M3 --> Shuffle

    Shuffle --> R1["Reducer 1"]
    Shuffle --> R2["Reducer 2"]

    R1 --> Output["Output"]
    R2 --> Output

    subgraph Map Phase
        M1
        M2
        M3
    end

    subgraph Reduce Phase
        R1
        R2
    end

    style Split fill:#3498db,color:#fff
    style Shuffle fill:#e74c3c,color:#fff
    style Output fill:#2ecc71,color:#fff
```

### Partitioning and the Shuffle

The shuffle is the most expensive phase. Each mapper produces intermediate pairs for potentially every reducer, and each reducer needs all pairs for its assigned keys. With $M$ mappers and $R$ reducers, the shuffle creates $M \times R$ data transfers.

The **partition function** determines which reducer receives each intermediate key:

```math
\text{reducer}(k) = h(k) \mod R
```

where $h$ is a hash function and $R$ is the number of reducers. This ensures all values for the same key go to the same reducer, which is essential for correct aggregation.

The total data transferred during shuffle is:

```math
D_{\text{shuffle}} = \sum_{i=1}^{M} \sum_{j=1}^{R} |S_{ij}|
```

where $S_{ij}$ is the set of intermediate pairs from mapper $i$ destined for reducer $j$. In the worst case (uniform key distribution), each mapper sends $D_{\text{map}} / R$ data to each reducer, giving $D_{\text{shuffle}} = D_{\text{map}}$ — the entire intermediate dataset crosses the network.

**Combiners** reduce shuffle volume by performing a local pre-aggregation on each mapper. For associative and commutative reduce functions (like sum, max, count), the combiner applies the reduce function to local intermediate pairs before shuffling:

```math
D_{\text{shuffle}}^{\text{combined}} = D_{\text{shuffle}} \cdot \frac{|\text{unique keys per mapper}|}{|\text{total pairs per mapper}|}
```

For word count, where many words repeat within a single split, combiners can reduce shuffle volume by 80-90%.

### DAG Scheduling

While classic MapReduce has a single map-reduce stage, real workloads often require multiple stages chained together (e.g., join → filter → aggregate). A **DAG scheduler** represents the computation as a directed acyclic graph where nodes are tasks and edges are data dependencies.

The scheduler must decide:
1. **Task ordering**: Which tasks can run in parallel? Which must wait for dependencies?
2. **Resource allocation**: How many tasks to run concurrently given available workers?
3. **Data locality**: Can we schedule a task on the machine that already has its input data?

A task is **ready** when all its dependencies have completed:

```math
\text{ready}(t) \iff \forall d \in \text{deps}(t) : \text{completed}(d)
```

The scheduler maintains a priority queue of ready tasks, sorted by a scheduling policy (FIFO, shortest-job-first, or data-locality-aware). The **critical path** — the longest chain of dependent tasks — determines the minimum possible completion time:

```math
T_{\text{min}} = \max_{\text{paths } p} \sum_{t \in p} \text{duration}(t)
```

Parallelism can reduce total time below the sum of all task durations, but never below the critical path length.

### Fault Tolerance

In a large cluster, machine failures are routine — with 10,000 machines, you expect several failures per day. MapReduce handles this through **task re-execution**: if a mapper or reducer fails, the scheduler simply re-runs the task on another machine.

This works because map and reduce functions are **deterministic and side-effect-free** (a requirement of the programming model). Re-running a task produces the same output as the original execution. The framework tracks which tasks have completed and which need re-execution:

```math
\text{re-execute}(t) \iff \text{assigned}(t) \land \neg\text{completed}(t) \land \text{worker\_failed}(\text{worker}(t))
```

**Speculative execution** (backup tasks) handles stragglers — tasks that are much slower than average due to hardware issues or data skew. When most tasks in a phase have completed, the scheduler launches duplicate copies of the remaining tasks. Whichever copy finishes first is used:

```math
\text{speculate}(t) \iff \text{running}(t) \land \text{duration}(t) > \alpha \cdot \text{median\_duration}
```

where $\alpha$ is typically 1.5-2.0. Google's original MapReduce paper reported that speculative execution reduced job completion time by 44% for their production workloads.

### Shuffle and Sort Detail

```mermaid
sequenceDiagram
    participant M1 as Mapper 1
    participant M2 as Mapper 2
    participant Buf as Shuffle Buffers
    participant Sort as Sort/Merge
    participant R1 as Reducer 1
    participant R2 as Reducer 2

    M1->>Buf: Emit (key=A, val=1)
    M1->>Buf: Emit (key=B, val=2)
    M2->>Buf: Emit (key=A, val=3)
    M2->>Buf: Emit (key=B, val=1)

    Note over Buf: Partition by hash(key) mod R
    Buf->>Sort: Partition 0: {A:1, A:3}
    Buf->>Sort: Partition 1: {B:2, B:1}

    Sort->>Sort: Sort by key within partition
    Sort->>R1: Sorted: [(A, [1, 3])]
    Sort->>R2: Sorted: [(B, [2, 1])]

    R1->>R1: reduce(A, [1, 3]) → 4
    R2->>R2: reduce(B, [2, 1]) → 3
```

### Task Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Pending: Task created
    Pending --> Ready: Dependencies satisfied
    Ready --> Assigned: Scheduler dispatches to worker
    Assigned --> Running: Worker begins execution
    Running --> Completed: Success
    Running --> Failed: Worker crash or error
    Failed --> Ready: Re-enqueue for retry
    Running --> Speculated: Straggler detected
    Speculated --> Completed: First copy finishes
    Completed --> [*]

    note right of Speculated: Backup task launched on another worker
    note right of Failed: Retry up to max_retries times
```

### Job Execution Timeline

```mermaid
gantt
    title MapReduce Job: Word Count (3 mappers, 2 reducers)
    dateFormat X
    axisFormat %s

    section Input
        Split input into 3 chunks    :0, 2

    section Map Phase
        Mapper 1 (chunk 1)           :2, 8
        Mapper 2 (chunk 2)           :2, 7
        Mapper 3 (chunk 3)           :2, 9

    section Shuffle
        Sort & partition (mapper 1)  :8, 10
        Sort & partition (mapper 2)  :7, 9
        Sort & partition (mapper 3)  :9, 11
        Network transfer             :9, 13

    section Reduce Phase
        Reducer 1 (keys A-M)         :13, 17
        Reducer 2 (keys N-Z)         :13, 16

    section Output
        Write final results          :17, 18
```

### Tradeoffs and Alternatives

| Aspect | This Implementation | Alternative | Tradeoff |
|--------|-------------------|-------------|----------|
| **Execution model** | Batch MapReduce | Stream processing (Flink, Kafka Streams) | Batch is simpler and handles large datasets well; streaming provides lower latency but adds complexity for exactly-once semantics and state management |
| **Shuffle** | Hash partitioning with sort-merge | Range partitioning, broadcast join | Hash partitioning is simple and balanced for uniform keys; range partitioning enables sorted output; broadcast join avoids shuffle for small tables |
| **Fault tolerance** | Task re-execution (lineage-based) | Checkpointing (Flink), replication | Re-execution is simple and works well for short tasks; checkpointing is better for long-running tasks; replication wastes resources but provides instant recovery |
| **Scheduling** | FIFO with speculative execution | Fair scheduler, capacity scheduler, delay scheduling | FIFO is simple; fair scheduling prevents large jobs from starving small ones; delay scheduling improves data locality by waiting briefly for local slots |
| **Intermediate storage** | Local disk (spill to disk) | In-memory (Spark RDD) | Disk-based is reliable and handles large intermediates; in-memory is 10-100x faster but limited by RAM and requires careful memory management |

### Key References

- Dean & Ghemawat, "MapReduce: Simplified Data Processing on Large Clusters" (2004) — [OSDI](https://research.google/pubs/pub62/)
- Zaharia et al., "Resilient Distributed Datasets: A Fault-Tolerant Abstraction for In-Memory Cluster Computing" (2012) — [NSDI](https://www.usenix.org/conference/nsdi12/technical-sessions/presentation/zaharia)
- Isard et al., "Dryad: Distributed Data-Parallel Programs from Sequential Building Blocks" (2007) — [EuroSys](https://doi.org/10.1145/1272996.1273005)
- White, "Hadoop: The Definitive Guide" (4th ed., 2015) — practical Hadoop/MapReduce reference
- Carbone et al., "Apache Flink: Stream and Batch Processing in a Single Engine" (2015) — [IEEE Data Eng. Bulletin](http://sites.computer.org/debull/A15dec/p28.pdf)

## Real-World Applications

MapReduce and its descendants (Spark, Flink, Presto) process the majority of the world's data. The map-shuffle-reduce pattern is the workhorse behind search engine indexing, recommendation systems, financial reporting, and scientific data analysis. Understanding this framework is essential for anyone working with data at scale.

| Industry | Use Case | Impact |
|----------|----------|--------|
| **Data warehousing** | ETL pipelines that transform raw event logs into structured analytical tables, processing terabytes daily (Hive, Spark SQL, BigQuery) | Enables analysts to query petabyte-scale datasets with SQL, turning weeks of custom code into hours of pipeline configuration |
| **Log analytics** | Processing billions of server logs, click streams, and application events to compute metrics, detect anomalies, and generate dashboards | Reduces time-to-insight from days to minutes; companies like Netflix process over 1 trillion events per day using MapReduce-style frameworks |
| **ETL pipelines** | Extract-Transform-Load workflows that clean, deduplicate, join, and aggregate data from hundreds of sources into a unified data lake | Automates data integration that would otherwise require armies of data engineers; a single Spark job can replace dozens of manual scripts |
| **Scientific computing** | Genomics pipelines (sequence alignment, variant calling), climate modeling data aggregation, and particle physics event processing | Enables analysis of datasets too large for single machines; the Human Genome Project's data processing was fundamentally a MapReduce workload |
| **Ad-hoc analytics** | Interactive query engines (Presto, Trino) that compile SQL into MapReduce-style execution plans for exploratory data analysis | Allows data scientists to query production data directly without pre-building aggregation tables, accelerating hypothesis testing from days to seconds |

## Project Structure

```
mapreduce-engine/
├── src/
│   ├── __init__.py
│   ├── scheduler/
│   │   ├── __init__.py
│   │   ├── dag.py                 # DAG representation and topological ordering
│   │   ├── task_scheduler.py      # Task scheduling with dependency tracking and priority
│   │   ├── speculative.py         # Speculative execution for straggler mitigation
│   │   └── resource_manager.py    # Worker pool management and task assignment
│   ├── mapper/
│   │   ├── __init__.py
│   │   ├── map_task.py            # Map task execution with input split processing
│   │   ├── combiner.py            # Local combiner for pre-aggregation before shuffle
│   │   └── input_split.py         # Input splitting strategies (line-based, block-based)
│   ├── reducer/
│   │   ├── __init__.py
│   │   ├── reduce_task.py         # Reduce task execution with sorted key-value iteration
│   │   ├── output_writer.py       # Output formatting and writing (text, JSON, CSV)
│   │   └── merge.py               # Multi-way merge of sorted intermediate files
│   └── shuffle/
│       ├── __init__.py
│       ├── partitioner.py         # Hash and range partitioning strategies
│       ├── sort_merge.py          # External sort-merge for intermediate data
│       └── transfer.py            # Simulated network transfer between mappers and reducers
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Run a word count MapReduce job on sample text
python -m src.mapper.map_task --input data/sample.txt --job wordcount --mappers 4

# Run the full pipeline: map → shuffle → reduce
python -m src.scheduler.task_scheduler --input data/sample.txt --job wordcount --mappers 4 --reducers 2

# Visualize the DAG for a multi-stage job
python -m src.scheduler.dag --job join-aggregate --print-dag

# Run with speculative execution enabled
python -m src.scheduler.task_scheduler --input data/large.txt --job wordcount --speculative --straggler-threshold 1.5

# Benchmark shuffle performance with different partitioning strategies
python -m src.shuffle.partitioner --keys 1000000 --reducers 8 --strategy hash,range
```

## Implementation Details

### What makes this non-trivial

- **DAG scheduling with dependency resolution**: The scheduler builds a DAG of tasks where reduce tasks depend on all map tasks completing (or at least their relevant partitions). The implementation uses topological sorting to determine execution order and tracks fine-grained dependencies — a reducer can start as soon as all mappers have produced its partition, not when all mappers have finished entirely.
- **External sort-merge for shuffle**: When intermediate data exceeds memory, the shuffle layer spills sorted runs to disk and performs a multi-way merge. The implementation uses a min-heap to merge $k$ sorted runs in $O(n \log k)$ time, where $n$ is the total number of records. Buffer management ensures that each run gets a fair share of available memory.
- **Combiner integration**: The combiner runs the reduce function locally on each mapper's output before shuffling. The implementation correctly handles the contract that combiners may run zero, one, or multiple times — the reduce function must be associative and commutative for combiners to be correct. The framework validates this property and warns if the combiner produces different results than direct reduction.
- **Speculative execution**: The scheduler monitors task progress and launches backup copies of stragglers. The implementation must handle the race condition where both copies complete — it uses the first result and cancels the duplicate. It also avoids speculating on tasks that are slow due to data skew (which would just create another slow task) vs. tasks slow due to hardware issues.
- **Fault tolerance with task retry**: When a worker fails, all its running and completed map tasks are re-executed (because their output is on local disk, which is now inaccessible). Completed reduce tasks are not re-executed (their output is on the distributed filesystem). The implementation tracks task state transitions and correctly handles cascading failures where a re-executed map task's output triggers re-execution of dependent reduce tasks.
