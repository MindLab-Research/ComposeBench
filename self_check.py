#!/usr/bin/env python3
"""Deterministic self-check for the ComposeBench source artifact."""
from collections import Counter

import gen_tasks as G
import harness


def main():
    data = G.build()
    tasks = data["tasks"]
    assert len(tasks) == 108, len(tasks)

    by_kind = Counter(t["kind"] for t in tasks)
    assert by_kind == {"chain": 60, "fanin": 48}, by_kind

    chain_depths = Counter(t["depth"] for t in tasks if t["kind"] == "chain")
    assert chain_depths == {1: 12, 2: 12, 3: 12, 4: 12, 5: 12}, chain_depths

    fanin_widths = Counter(t["width"] for t in tasks if t["kind"] == "fanin")
    assert fanin_widths == {3: 12, 5: 12, 7: 12, 9: 12}, fanin_widths

    ids = [t["task_id"] for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate task ids"

    for task in tasks:
        got = G.eval_dag(task["oracle_dag"], task["oracle_return"])
        assert got == task["answer"], (task["task_id"], got, task["answer"])
        got_batch = harness._run_dag(task["oracle_dag"], task["oracle_return"], {})
        assert got_batch == task["answer"], (task["task_id"], got_batch, task["answer"])
        if task["kind"] == "chain" and task["depth"] == 1:
            assert len(task["oracle_dag"]) == 1, task["task_id"]

    print("composebench self-check passed: 108 tasks, gold answers, Batch-FC DAG execution")


if __name__ == "__main__":
    main()
