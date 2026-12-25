"""Run OGBench experiments and save outputs to Google Drive (if mounted) or ./outputs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / "official-hsvl/.venv/bin/python"
DRIVE = Path("/content/drive/MyDrive/Robotics-RL-runs")
SAVE_DIR = DRIVE if Path("/content/drive/MyDrive").exists() else ROOT / "outputs"

# (env, short_name, Hydra overrides matching SVL paper Table 3; see DEVIATIONS.md)
EXPERIMENTS = [
    ("antmaze-large-stitch-v0", "hsvl", ["agent=hsvl", "agent.actor_p_trajgoal=0.5", "agent.actor_p_randomgoal=0.5"]),
    ("antmaze-large-stitch-v0", "mean", ["agent=hsvl-c", "agent.c_step_expectile=0.5", "agent.actor_p_trajgoal=0.5", "agent.actor_p_randomgoal=0.5"]),
    ("antmaze-large-stitch-v0", "exp", ["agent=hsvl-c", "agent.c_step_expectile=0.75", "agent.actor_p_trajgoal=0.5", "agent.actor_p_randomgoal=0.5"]),
    # ("antmaze-medium-stitch-v0", "hsvl", ["agent=hsvl", "agent.discount=0.99", "agent.actor_p_trajgoal=0.5", "agent.actor_p_randomgoal=0.5"]),
    # ("antmaze-medium-stitch-v0", "exp", ["agent=hsvl-c", "agent.c_step_expectile=0.75", "agent.discount=0.99", "agent.actor_p_trajgoal=0.5", "agent.actor_p_randomgoal=0.5"]),
    # ("antmaze-large-navigate-v0", "exp", ["agent=hsvl-c", "agent.c_step_expectile=0.75"]),
]

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, nargs="+", default=[42])
p.add_argument("--steps", type=int, default=1_000_000)
p.add_argument("--precision", choices=["default", "tensorfloat32", "bfloat16"], default="bfloat16")
p.add_argument("--smoke", action="store_true")
p.add_argument("--gpu", type=str, default=None)
p.add_argument("--dry-run", action="store_true")
args = p.parse_args()

runs = [EXPERIMENTS[2]] if args.smoke else EXPERIMENTS
steps = 20_000 if args.smoke else args.steps
eval_every = 20_000 if args.smoke else 250_000
eval_eps = 10 if args.smoke else 50

env = os.environ.copy()
if sys.platform.startswith("linux"):
    env.setdefault("MUJOCO_GL", "egl")
env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if args.gpu is not None:
    env["CUDA_VISIBLE_DEVICES"] = args.gpu

python_cmd = str(PYTHON) if PYTHON.exists() else sys.executable

for env_name, name, overrides in runs:
    for seed in args.seeds:
        folder = f"{name}_smoke_s{seed}" if args.smoke else f"{name}_s{seed}"
        out = SAVE_DIR / env_name / folder
        if out.exists() and any(out.rglob("done.txt")):
            print(f"[SKIP] {out}")
            continue

        cmd = [
            python_cmd, str(ROOT / "c_train.py"),
            f"env_name={env_name}",
            f"seed={seed}",
            f"save_dir={out}",
            f"matmul_precision={args.precision}",
            f"train.train_steps={steps}",
            f"train.eval_interval={eval_every}",
            f"train.save_interval={eval_every}",
            f"train.eval_episodes={eval_eps}",
            "hydra.output_subdir=null",
            "hydra.run.dir=.",
            *overrides,
        ]
        print(f"\n[RUN] {env_name} | {name} | seed={seed} | steps={steps} | precision={args.precision}\n  {' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
