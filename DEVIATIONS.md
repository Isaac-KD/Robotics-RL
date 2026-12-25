# Écarts par rapport au papier SVL (`arXiv:2604.17551`) et à `official-hsvl/`

Ce fichier liste **toutes** les différences entre nos expériences (lancées via `run_experiments_Isaac.py` / `c_train.py`) et la configuration de référence d’`official-hsvl/` (`Simple-Robotics/hierarchical-survival-value-learning`). Le dossier `official-hsvl/` reste strictement **non modifié**.

---

## 1. Différences de calcul (appliquées à l’identique à `hsvl` et `hsvl-c`)

| Paramètre | Papier / `official-hsvl/` | Nos runs (`run_experiments_Isaac.py`) | Raison & impact attendu |
| :--- | :--- | :--- | :--- |
| `matmul_precision` | `"default"` (FP32 strict sur GPU) | `"bfloat16"` par défaut *(Tensor Cores A100 ; accumulateur FP32 ; override possible via `--precision default` ou `tensorfloat32`)* | Accélère fortement les `Dense` et l’`einsum` de la tête critique sur A100. Les paramètres, `log_sigmoid`, `cumsum`, `jnp.interp`, `optax.adam` et `value_from_logits` restent en FP32. Équité préservée car identique pour `hsvl`, `mean` et `exp`. **À mentionner explicitement dans le rapport.** |

---

## 2. Différences d’infrastructure (zéro impact algorithmique)

| Élément | `official-hsvl/` | Notre wrapper (`c_train.py` / `run_experiments_Isaac.py`) |
| :--- | :--- | :--- |
| Config Hydra | `override hydra/launcher: our_slurm` (fichier SLURM privé absent du repo) | Retiré dans `main.yaml` + `hydra.output_subdir=null hydra.run.dir=.` |
| Tracking | W&B (`online`, `log_interval=10`) | Désactivé → `JsonlLogger` local (`metrics.jsonl` + `config.json` avec `seed` résolu et `matmul_precision`), `log_interval=500` |
| Fréquence éval / sauvegarde | `eval_interval=500k`, `save_interval=1M` | `eval_interval=250k`, `save_interval=250k` (plus de points sur la courbe + sécurité anti-coupure Colab) |
| Variables d’env GPU | Non fixées | `MUJOCO_GL=egl` (Linux) et `XLA_PYTHON_CLIENT_PREALLOCATE=false` |
| Dossier des smoke tests | — | `f"{name}_smoke_s{seed}"` pour ne jamais bloquer un vrai run via `done.txt` |

---

## 3. Ajout algorithmique (`hsvl-c` uniquement)

La baseline `variant=hsvl` exécute **exactement** la classe `HSVL` non modifiée d’`official-hsvl/hsvl/agent.py`.

La variante `hsvl-c` (`c_datasets.py`, `c_survival.py`, `c_agent.py`) ajoute uniquement :
- **`final_observations`** ($s_{\text{fin}}$) dans le batch (`c_datasets.py`).
- **Critique cible EMA** (`target_params`, mise à jour Polyak `c_step_tau=0.005`, `c_agent.py`).
- **Loss `c-step`** (`c_survival.py`) : décalage en temps de $+c$ sur les log-bins non uniformes par interpolation log-linéaire (`jnp.interp`), BCE pondérée par $\tilde S$, et pondération expectile optionnelle (`c_step_expectile=0.5` Mean, `0.75` Exp.).

---

## 4. Paramètres conservés 100 % identiques au papier / `official-hsvl/`

- **Budget & horizon** : `train_steps=1_000_000`, `surv_horizon=10000`, `num_log_bins=800` (→ 499 bins distincts).
- **Architecture** : `value_hidden_dims = actor_hidden_dims = [512, 512, 512]`, `layer_norm=true`, `activation_fn=gelu`, `k_basis=256`, `num_basis_sets=16`, `rep_dim=256`, `residual_actor=true`, `residual_critic=false`, `ensemble=true`, `add_tail=true`.
- **Optimisation** : `lr=3e-4` (Adam), `batch_size=1024`, `critic_agg="min"`.
- **Hiérarchie & AWR** : `subgoal_steps=25` (`antmaze`), `low_alpha=high_alpha=3.0`, `low_actor_rep_grad=false`, `const_std=true`, `frame_stack=1`.
- **RL** : `discount=0.995` (`large`), `0.99` (`medium`).
- **Sampling** : `value_p=(0.08, 0.6, 0.32)` (`geom=true`), `actor_p=(0.0, 0.5, 0.5)` sur `-stitch` (Table 3), `(0.0, 1.0, 0.0)` sur `-navigate`.
- **Évaluation** : `eval_episodes=50` par tâche (5 tâches = 250 épisodes), `eval_temperature=0.0`.
