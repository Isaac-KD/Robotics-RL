"""Evaluate saved params_*.pkl checkpoints using their sibling config.json."""

import argparse
import json
import pickle
import re
from pathlib import Path

import flax
import jax
import numpy as np
from flax.core.frozen_dict import FrozenDict
from omegaconf import OmegaConf

from c_agent import agents as C_AGENTS
from c_datasets import HGCDataset_sample, dataset_size_jax, make_env_and_datasets, prepare_hgc_dataset_for_jax
from hsvl.agent import agents as OFFICIAL_AGENTS
from hsvl.utils.common import maybe_put_on_cpu, set_global_seeds
from hsvl.utils.evaluation import run_ogbench_eval

AGENT_REGISTRY = {**OFFICIAL_AGENTS, **C_AGENTS}


def infer_step(path: Path, agent) -> int:
    m = re.search(r"params_(\d+)\.pkl$", path.name)
    return int(m.group(1)) if m else int(agent.network.step) - 1


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate one or more saved checkpoints.")
    p.add_argument("ckpts", nargs="+", type=Path, help="Paths to params_*.pkl files.")
    p.add_argument("--eval-episodes", type=int, default=None, help="Override eval episodes per task.")
    p.add_argument("--out", type=Path, default=None, help="Output JSONL path (default: <ckpt_dir>/eval_results.jsonl).")
    args = p.parse_args()

    ckpts = [c.resolve() for c in args.ckpts]
    cfg_path = ckpts[0].parent / "config.json"
    cfg = OmegaConf.create(json.loads(cfg_path.read_text(encoding="utf-8")))
    if args.eval_episodes is not None:
        cfg.train.eval_episodes = int(args.eval_episodes)
    if str(cfg.get("matmul_precision", "default")) != "default":
        jax.config.update("jax_default_matmul_precision", str(cfg.matmul_precision))

    seed = int(cfg.seed) if cfg.seed is not None else 42
    set_global_seeds(seed)
    agent_cfg = FrozenDict(**cfg.agent)
    batch_size = int(agent_cfg["batch_size"])

    env, train_dataset, _ = make_env_and_datasets(cfg.env_name, frame_stack=agent_cfg["frame_stack"])
    train_dataset = prepare_hgc_dataset_for_jax(train_dataset, do_terminals=True)
    example_batch, _ = HGCDataset_sample(
        jax.random.PRNGKey(seed), train_dataset, batch_size, dataset_size_jax(train_dataset), agent_cfg
    )

    agent = AGENT_REGISTRY[agent_cfg["agent_name"]].create(
        seed=seed,
        ex_observations=example_batch["observations"],
        ex_actions=example_batch["actions"],
        ex_goals=example_batch["oracle_reps"] if "oracle_reps" in train_dataset.keys() else None,
        config=agent_cfg,
    )

    for ckpt in ckpts:
        with open(ckpt, "rb") as f:
            state = pickle.load(f)
        loaded = flax.serialization.from_state_dict(agent, state["agent"])
        step = infer_step(ckpt, loaded)
        metrics = run_ogbench_eval(cfg=cfg, agent_cfg=agent_cfg, env=env, eval_agent=maybe_put_on_cpu(loaded, bool(cfg.eval_on_cpu)))
        metrics = {k: float(v) for k, v in metrics.items()}
        record = {"ckpt": ckpt.name, "step": step, "type": "eval", **metrics}
        out_path = args.out or (ckpt.parent / "eval_results.jsonl")
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
            f.flush()
        print(f"[{ckpt.name} | step {step}] overall_success={metrics.get('evaluation/overall_success', float('nan')):.3f} -> {out_path}")


if __name__ == "__main__":
    main()
