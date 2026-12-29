from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

SCRATCH = Path(
    "/Users/isaac/.gemini/antigravity/brain/7139395a-b64f-41d6-83d7-5c9d0065cee7/scratch/drive_runs"
)
RESULTS = Path(__file__).resolve().parent / "results"

PAPER_REFS = {
    "antmaze-large-stitch-v0": {"HSVL": 31.0, "HIQL": 67.0},
    "antmaze-large-navigate-v0": {"HSVL": 92.0, "HIQL": 91.0},
    "antmaze-giant-stitch-v0": {"HSVL": 0.0, "HIQL": 2.0},
}

RUNS = [
    {
        "env": "antmaze-large-stitch-v0",
        "run": "hsvl_s42",
        "dest": RESULTS / "antmaze-large-stitch-v0" / "hsvl_s42",
        "metrics_srcs": [
            SCRATCH / "hsvl_a100_bf16_live_metrics.jsonl",
            SCRATCH / "hsvl_s42_1M_metrics.jsonl",
        ],
        "config_copies": {
            "config_part1.json": SCRATCH / "hsvl_a100_bf16_live_config.json",
        },
        "expected_train_rows": 1000,
        "main": True,
    },
    {
        "env": "antmaze-large-stitch-v0",
        "run": "mean_s42",
        "dest": RESULTS / "antmaze-large-stitch-v0" / "mean_s42",
        "metrics_srcs": [
            SCRATCH / "mean_s42_crash_metrics.jsonl",
            SCRATCH / "mean_s42_1M_metrics.jsonl",
        ],
        "config_copies": {},
        "expected_train_rows": 2000,
        "main": True,
    },
    {
        "env": "antmaze-large-stitch-v0",
        "run": "exp_s42",
        "dest": RESULTS / "antmaze-large-stitch-v0" / "exp_s42",
        "metrics_srcs": [SCRATCH / "exp_s42_1M_metrics.jsonl"],
        "config_copies": {},
        "expected_train_rows": 2000,
        "main": True,
    },
    {
        "env": "antmaze-large-navigate-v0",
        "run": "mean_s42",
        "dest": RESULTS / "antmaze-large-navigate-v0" / "mean_s42",
        "metrics_srcs": [SCRATCH / "nav_mean_s42_1M_metrics.jsonl"],
        "config_copies": {},
        "expected_train_rows": 2000,
        "main": True,
    },
    {
        "env": "antmaze-large-navigate-v0",
        "run": "exp_s42",
        "dest": RESULTS / "antmaze-large-navigate-v0" / "exp_s42",
        "metrics_srcs": [
            SCRATCH / "nav_exp_s42_live_metrics.jsonl",
            SCRATCH / "nav_exp_s42_1M_metrics.jsonl",
        ],
        "config_copies": {
            "config_part1.json": SCRATCH / "nav_exp_s42_config.json",
        },
        "expected_train_rows": 2000,
        "main": True,
    },
    {
        "env": "antmaze-giant-stitch-v0",
        "run": "mean_s42",
        "dest": RESULTS / "antmaze-giant-stitch-v0" / "mean_s42",
        "metrics_srcs": [SCRATCH / "giant_mean_s42_1M_metrics.jsonl"],
        "config_copies": {},
        "expected_train_rows": 2000,
        "main": True,
    },
    {
        "env": "validation_fp32_vs_bf16",
        "run": "exp_smoke_l4_fp32",
        "dest": RESULTS / "validation_fp32_vs_bf16" / "exp_smoke_l4_fp32",
        "metrics_srcs": [SCRATCH / "exp_smoke_l4_fp32_metrics.jsonl"],
        "config_copies": {"config.json": SCRATCH / "exp_smoke_l4_fp32_config.json"},
        "expected_train_rows": 40,
        "main": False,
    },
    {
        "env": "validation_fp32_vs_bf16",
        "run": "exp_smoke_a100_bf16",
        "dest": RESULTS / "validation_fp32_vs_bf16" / "exp_smoke_a100_bf16",
        "metrics_srcs": [SCRATCH / "exp_smoke_a100_bf16_metrics.jsonl"],
        "config_copies": {"config.json": SCRATCH / "exp_smoke_a100_bf16_config.json"},
        "expected_train_rows": 40,
        "main": False,
    },
    {
        "env": "validation_fp32_vs_bf16",
        "run": "hsvl_l4_fp32_partial",
        "dest": RESULTS / "validation_fp32_vs_bf16" / "hsvl_l4_fp32_partial",
        "metrics_srcs": [SCRATCH / "hsvl_l4_fp32_metrics.jsonl"],
        "config_copies": {"config.json": SCRATCH / "hsvl_l4_fp32_config.json"},
        "expected_train_rows": 162,
        "main": False,
    },
    {
        "env": "validation_fp32_vs_bf16",
        "run": "hsvl_a100_bf16_partial",
        "dest": RESULTS / "validation_fp32_vs_bf16" / "hsvl_a100_bf16_partial",
        "metrics_srcs": [SCRATCH / "hsvl_a100_bf16_metrics.jsonl"],
        "config_copies": {"config.json": SCRATCH / "hsvl_a100_bf16_config.json"},
        "expected_train_rows": 111,
        "main": False,
    },
]


def _has_nonfinite(obj) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_nonfinite(v) for v in obj)
    return False


def merge_jsonl(paths: list[Path]) -> tuple[list[dict], bool]:
    merged: dict[tuple[int, str], dict] = {}
    has_nan = False
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing metrics source: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if _has_nonfinite(rec):
                    has_nan = True
                key = (int(rec["step"]), rec.get("type", "train"))
                merged[key] = rec
    ordered = [
        merged[k]
        for k in sorted(merged.keys(), key=lambda x: (x[0], 0 if x[1] == "train" else 1))
    ]
    return ordered, has_nan


def _check_strictly_increasing(steps: list[int]) -> bool:
    return all(b > a for a, b in zip(steps, steps[1:]))


def main() -> None:
    summary = {"paper_references_pct": PAPER_REFS, "runs": {}, "validation": {}}
    print(
        f"{'Run':44s} {'Cfg':>4s} {'Train':>5s} {'Mono':>5s} {'NaN':>4s} "
        f"{'Evals':>20s} {'1M/Last':>8s} {'v_min':>9s} {'val_loss':>8s}"
    )
    print("-" * 116)

    for spec in RUNS:
        dest: Path = spec["dest"]
        dest.mkdir(parents=True, exist_ok=True)

        for target_name, src in spec["config_copies"].items():
            if not src.exists():
                raise FileNotFoundError(f"Missing config source: {src}")
            shutil.copy2(src, dest / target_name)

        cfg_path = dest / "config.json"
        cfg_ok = False
        if cfg_path.exists():
            json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_ok = True

        records, has_nan = merge_jsonl(spec["metrics_srcs"])
        out_metrics = dest / "metrics.jsonl"
        with out_metrics.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

        train_rows = [r for r in records if r.get("type", "train") == "train"]
        eval_rows = [r for r in records if r.get("type") == "eval"]
        train_steps = [int(r["step"]) for r in train_rows]
        eval_steps = [int(r["step"]) for r in eval_rows]
        mono = _check_strictly_increasing(train_steps) and _check_strictly_increasing(eval_steps)

        last_tr = train_rows[-1]
        final_train = {
            k_out: last_tr.get(k_in)
            for k_out, k_in in [
                ("step", "step"),
                ("value_loss", "training/value/value_loss"),
                ("svl_loss", "training/value/svl_loss"),
                ("cstep_loss", "training/value/cstep_loss"),
                ("v_min", "training/value/v_min"),
                ("v_mean", "training/value/v_mean"),
                ("v_max", "training/value/v_max"),
                ("steps_per_second", "time/steps_per_second"),
            ]
            if k_in in last_tr or k_out == "step"
        }

        evals = {}
        for er in eval_rows:
            step_str = str(int(er["step"]))
            evals[step_str] = {
                "overall": round(float(er["evaluation/overall_success"]) * 100.0, 2),
                "tasks": {
                    f"task{i}": round(float(er[f"evaluation/task{i}_success"]) * 100.0, 2)
                    for i in range(1, 6)
                },
            }

        entry = {
            "env": spec["env"],
            "run": spec["run"],
            "config_present": cfg_ok,
            "train_rows": len(train_rows),
            "train_step_range": [train_steps[0], train_steps[-1]],
            "monotonic_steps": mono,
            "eval_steps": eval_steps,
            "evals_pct": evals,
            "final_train": final_train,
            "has_nan": has_nan,
        }
        bucket = "runs" if spec["main"] else "validation"
        summary[bucket][f"{spec['env']}/{spec['run']}"] = entry

        last_eval_str = "-"
        if eval_rows:
            last_eval_str = f"{eval_rows[-1]['evaluation/overall_success'] * 100:.1f}%"
        eval_steps_k = ",".join(f"{s // 1000}k" for s in eval_steps) or "-"
        v_min = final_train.get("v_min")
        val_loss = final_train.get("value_loss")
        print(
            f"{spec['env'] + '/' + spec['run']:44s} "
            f"{'OK' if cfg_ok else 'MISS':>4s} "
            f"{len(train_rows):5d} "
            f"{'OK' if mono else 'FAIL':>5s} "
            f"{'YES' if has_nan else 'NO':>4s} "
            f"{eval_steps_k:>20s} "
            f"{last_eval_str:>8s} "
            f"{f'{v_min:.2f}' if v_min is not None else '-':>9s} "
            f"{f'{val_loss:.3f}' if val_loss is not None else '-':>8s}"
        )

        if len(train_rows) != spec["expected_train_rows"]:
            raise AssertionError(
                f"{spec['env']}/{spec['run']}: expected {spec['expected_train_rows']} train rows, got {len(train_rows)}"
            )
        if not mono or has_nan:
            raise AssertionError(f"{spec['env']}/{spec['run']}: integrity check failed (mono={mono}, has_nan={has_nan})")
        if not cfg_ok:
            raise AssertionError(f"{spec['env']}/{spec['run']}: missing or invalid config.json")

    summary_path = RESULTS / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()
