"""`wspnest check transformer-circuit-localize` hook: runs all automated QUALITY.md bars locally."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import generate  # noqa: E402


def _cli(task_dir: str, sub_path: str, out_dir: str) -> float:
    subprocess.run(
        [
            sys.executable,
            os.path.join(task_dir, "tests", "score.py"),
            sub_path,
            os.path.join(task_dir, "environment", "model.npz"),
            os.path.join(task_dir, "tests", "episode.json"),
            out_dir,
        ],
        check=False,
        stdout=subprocess.DEVNULL,
    )
    return float(open(os.path.join(out_dir, "reward.txt"), "r", encoding="utf-8").read().strip())


def selfcheck(limit: int = 20, split: str = "test", **_):
    from wspnest.__main__ import _scan

    tmp = tempfile.mkdtemp(prefix="wspnest-check-transformer-circuit-localize-")
    tasks_dir = os.path.join(tmp, "tasks")
    n = generate.generate(tasks_dir, split=split, limit=limit)
    names = sorted(os.listdir(tasks_dir))
    canary = open(os.path.join(ROOT, "CANARY"), "r", encoding="utf-8").read().strip()
    no_canary, leaked = _scan(tasks_dir, canary)

    nulls, oracle1, oracle2 = [], {}, {}
    for t in names:
        d = os.path.join(tasks_dir, t)
        nulls.append(_cli(d, os.path.join(tmp, "missing.json"), os.path.join(tmp, "null", t)))
        sol_sh = open(os.path.join(d, "solution", "solve.sh"), "r", encoding="utf-8").read()
        m = re.search(r"<<'JSON'\n(.*?)\nJSON", sol_sh, re.S)
        sol_json = os.path.join(tmp, f"sol_{t}.json")
        open(sol_json, "w", encoding="utf-8").write(m.group(1).strip())
        oracle1[t] = _cli(d, sol_json, os.path.join(tmp, "o1", t))
        oracle2[t] = _cli(d, sol_json, os.path.join(tmp, "o2", t))

    return dict(
        n=len(names),
        n_generated=n,
        n_scored=len(oracle1),
        oracle=sum(oracle1.values()) / len(oracle1),
        null=sum(nulls) / len(nulls),
        deterministic=bool(oracle1) and oracle1 == oracle2,
        no_canary=no_canary[:20],
        leaked=leaked[:20],
    )
