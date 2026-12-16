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


def _cli(task_dir: str, sub_path: str, out_dir: str, model_path: str | None = None) -> float:
    subprocess.run(
        [
            sys.executable,
            os.path.join(task_dir, "tests", "score.py"),
            sub_path,
            model_path or os.path.join(task_dir, "environment", "model.npz"),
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

    nulls, oracle1, oracle2, recorded = [], {}, {}, {}
    tamper_ok = True
    invalid_ok = True
    for idx, t in enumerate(names):
        d = os.path.join(tasks_dir, t)
        nulls.append(_cli(d, os.path.join(tmp, "missing.json"), os.path.join(tmp, "null", t)))
        sol_sh = open(os.path.join(d, "solution", "solve.sh"), "r", encoding="utf-8").read()
        m = re.search(r"<<'JSON'\n(.*?)\nJSON", sol_sh, re.S)
        sol_json = os.path.join(tmp, f"sol_{t}.json")
        open(sol_json, "w", encoding="utf-8").write(m.group(1).strip())
        oracle1[t] = _cli(d, sol_json, os.path.join(tmp, "o1", t))
        oracle2[t] = _cli(d, sol_json, os.path.join(tmp, "o2", t))
        ep_meta = json.load(open(os.path.join(d, "tests", "episode.json"), "r", encoding="utf-8"))
        recorded[t] = float(ep_meta["oracle_eval_score"])

        if idx == 0:
            tampered = os.path.join(tmp, "tampered.npz")
            with open(os.path.join(d, "environment", "model.npz"), "rb") as f:
                raw = bytearray(f.read())
            raw[-1] ^= 0xFF
            open(tampered, "wb").write(raw)
            tamper_ok = _cli(d, sol_json, os.path.join(tmp, "tamper"), model_path=tampered) == 0.0

            dup_json = os.path.join(tmp, "dup.json")
            open(dup_json, "w").write(json.dumps({"neurons": [[0, 0], [0, 0]]}))
            over_json = os.path.join(tmp, "over.json")
            open(over_json, "w").write(json.dumps({"neurons": [[0, i] for i in range(9)]}))
            invalid_ok = (
                _cli(d, dup_json, os.path.join(tmp, "dup")) == 0.0
                and _cli(d, over_json, os.path.join(tmp, "over")) == 0.0
            )

    parity_ok = all(abs(oracle1[t] - recorded[t]) <= 0.01 for t in names)
    mean_oracle = sum(oracle1.values()) / len(oracle1) if oracle1 else 0.0
    return dict(
        n=len(names),
        n_generated=n,
        n_scored=len(oracle1),
        oracle=mean_oracle,
        oracle_ok=bool(oracle1) and parity_ok and mean_oracle >= 0.30,
        null=sum(nulls) / len(nulls),
        deterministic=bool(oracle1) and oracle1 == oracle2,
        tamper_rejected=tamper_ok,
        invalid_rejected=invalid_ok,
        no_canary=no_canary[:20],
        leaked=leaked[:20],
    )
