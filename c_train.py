from __future__ import annotations

#### Isaac #### JSONL logger
import json  
import math 
import pickle  #### Isaac #### resume checkpoint

import time
from pathlib import Path

import flax  #### Isaac #### resume checkpoint
import hydra
import jax
import numpy as np
import tqdm
from flax.core.frozen_dict import FrozenDict
from omegaconf import DictConfig, OmegaConf

from hsvl.agent import agents as OFFICIAL_AGENTS  #### Isaac #### allow baseline hsvl
from c_agent import agents as C_AGENTS  #### Isaac #### use c_agent
AGENT_REGISTRY = {**OFFICIAL_AGENTS, **C_AGENTS}  #### Isaac #### merge registries

from hsvl.utils.common import (
    get_exp_name,
    maybe_put_on_cpu,
    set_global_seeds,
)

#### Isaac #### use c_datasets
from c_datasets import ( 
    HGCDataset_sample,
    dataset_size_jax,
    make_env_and_datasets,
    prepare_hgc_dataset_for_jax,
)
from hsvl.utils.evaluation import run_ogbench_eval
from hsvl.utils.flax_utils import save_agent

OmegaConf.register_new_resolver("eval", lambda s: eval(s, globals()), replace=True)


def _write_resolved_config(save_dir: Path, cfg: DictConfig, seed: int) -> None:  #### Isaac #### save seed + json
    save_dir.mkdir(parents=True, exist_ok=True)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved["seed"] = int(seed)
    (save_dir / "config.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(resolved)), encoding="utf-8")
    (save_dir / "config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")


#### Isaac #### JSONL local logger (close per write for Drive FUSE sync)
class JsonlLogger:
    """Append-only compact JSONL logger; closes after each write so Drive FUSE syncs live."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @staticmethod
    def _clean(v):
        val = float(v)
        return val if math.isfinite(val) else None

    def log(self, step: int, kind: str, metrics: dict) -> None:
        record = {"step": int(step), "type": kind}
        for k, v in metrics.items():
            record[k] = self._clean(v)
        line = json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()

    def close(self) -> None:
        pass


@hydra.main(config_path=".", config_name="main", version_base=None)  #### Isaac #### root main.yaml
def main(cfg: DictConfig):
    if str(cfg.matmul_precision) != "default":  #### Isaac #### optional TF32/BF16 speedup
        jax.config.update("jax_default_matmul_precision", str(cfg.matmul_precision))
    seed = cfg.seed if cfg.seed is not None else np.random.randint(2**31)
    set_global_seeds(int(seed))

    run_name = get_exp_name(cfg, seed)
    save_dir = Path(cfg.save_dir) / f"{run_name}_{time.strftime('%Y%m%d_%H%M%S')}"  #### Isaac #### local save_dir
    _write_resolved_config(save_dir, cfg, int(seed))
    logger = JsonlLogger(save_dir / "metrics.jsonl")  #### Isaac #### init JSONL

    agent_cfg = FrozenDict(**cfg.agent)
    batch_size = int(agent_cfg["batch_size"])

    env, train_dataset, val_dataset = make_env_and_datasets(
        cfg.env_name,
        frame_stack=agent_cfg["frame_stack"],
    )
    train_dataset = prepare_hgc_dataset_for_jax(train_dataset, do_terminals=True)

    train_size = dataset_size_jax(train_dataset)

    rng_init = jax.random.PRNGKey(int(seed))
    example_batch, _ = HGCDataset_sample(rng_init, train_dataset, batch_size, train_size, agent_cfg)

    agent_class = AGENT_REGISTRY[agent_cfg["agent_name"]]
    agent = agent_class.create(
        seed=int(seed),
        ex_observations=example_batch["observations"],
        ex_actions=example_batch["actions"],
        ex_goals=example_batch["oracle_reps"] if "oracle_reps" in train_dataset.keys() else None,
        config=agent_cfg,
    )

    start_step = 0  #### Isaac #### resume support
    if cfg.get("resume_from"):
        ckpt_path = Path(str(cfg.resume_from))
        with open(ckpt_path, "rb") as f:
            state = pickle.load(f)
        agent = flax.serialization.from_state_dict(agent, state["agent"])
        start_step = int(agent.network.step) - 1
        print(f"Resumed from {ckpt_path} at step {start_step}")

    train_steps = int(cfg.train.train_steps)
    log_interval = int(cfg.train.log_interval)
    eval_interval = int(cfg.train.eval_interval)
    save_interval = int(cfg.train.save_interval)

    print("Warming up JIT compilation...")
    warmup_start = time.time()
    _warm_agent, _ = agent.sample_and_update(train_dataset, batch_size, train_size)  #### Isaac #### keep restored step
    jax.block_until_ready(_warm_agent)
    del _warm_agent
    warmup_time = time.time() - warmup_start
    print(f"✓ Compilation complete in {warmup_time:.2f}s. Starting training...")

    try:
        print(f"JAX backend: {jax.default_backend()}")
        print(f"Available devices: {jax.devices()}")
    except Exception:
        pass

    first_time = time.time()
    last_log_time = first_time
    last_log_step = start_step

    final_overall_successes: list[float] = []
    last_eval_step: int | None = None

    tqdm_update_interval = log_interval
    sync_interval = log_interval

    step = start_step
    steps_since_last_log = 0

    try:  #### Isaac #### close logger safely
        with tqdm.tqdm(total=train_steps, initial=start_step, smoothing=0.1, dynamic_ncols=True) as pbar:
            while step < train_steps:
                for _ in range(sync_interval - (step % sync_interval)):  #### Isaac #### align after resume
                    if step >= train_steps:
                        break
                    agent, update_info = agent.sample_and_update(train_dataset, batch_size, train_size)
                    step += 1
                    steps_since_last_log += 1

                if step % tqdm_update_interval == 0 or step >= train_steps:
                    pbar.update(step - pbar.n)

                if step % log_interval == 0 or step >= train_steps:
                    now = time.time()

                    steps_since = step - last_log_step
                    dt = now - last_log_time
                    sps = (steps_since / dt) if dt > 0 else float("inf")

                    train_metrics = {f"training/{k}": float(v) for k, v in update_info.items()}
                    train_metrics["time/total_time"] = now - first_time
                    train_metrics["time/steps_per_second"] = sps
                    train_metrics["time/interval_seconds"] = dt
                    train_metrics["time/interval_steps"] = steps_since

                    logger.log(step, "train", train_metrics)  #### Isaac #### log train

                    last_log_time = now
                    last_log_step = step

                do_eval = (
                    (step % eval_interval == 0 and not bool(cfg.train.only_eval_three_lasts))
                    or step >= train_steps
                    or (
                        bool(cfg.train.only_eval_three_lasts)
                        and step
                        in {
                            int(cfg.train.train_steps) - 200_000,
                            int(cfg.train.train_steps) - 100_000,
                            int(cfg.train.train_steps),
                        }
                    )
                )
                if do_eval:
                    eval_agent = maybe_put_on_cpu(agent, bool(cfg.eval_on_cpu))
                    eval_metrics = run_ogbench_eval(
                        cfg=cfg,
                        agent_cfg=agent_cfg,
                        env=env,
                        eval_agent=eval_agent,
                    )

                    if "evaluation/overall_success" in eval_metrics:
                        if bool(cfg.train.only_eval_three_lasts):
                            final_overall_successes.append(float(eval_metrics["evaluation/overall_success"]))
                            if step >= int(cfg.train.train_steps):
                                eval_metrics["evaluation/final_overall_success"] = float(
                                    np.mean(final_overall_successes)
                                )

                    logger.log(step, "eval", eval_metrics)  #### Isaac #### log eval
                    if "evaluation/overall_success" in eval_metrics:
                        tqdm.tqdm.write(
                            f"[step {step}] eval overall_success={eval_metrics['evaluation/overall_success']:.3f}"
                        )
                    last_eval_step = step

                if step % save_interval == 0:
                    save_agent(agent, save_dir, step)

        if last_eval_step != step:
            eval_agent = maybe_put_on_cpu(agent, bool(cfg.eval_on_cpu))
            eval_metrics = run_ogbench_eval(
                cfg=cfg,
                agent_cfg=agent_cfg,
                env=env,
                eval_agent=eval_agent,
            )
            if "evaluation/overall_success" in eval_metrics and bool(cfg.train.only_eval_three_lasts):
                final_overall_successes.append(float(eval_metrics["evaluation/overall_success"]))
                eval_metrics["evaluation/final_overall_success"] = float(np.mean(final_overall_successes))
            logger.log(step, "eval", eval_metrics)  #### Isaac #### log final eval
            if "evaluation/overall_success" in eval_metrics:
                print(f"[step {step}] eval overall_success={eval_metrics['evaluation/overall_success']:.3f}")

        (save_dir / "done.txt").write_text("done\n", encoding="utf-8")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
