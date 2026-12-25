# TODO — Projet MVA Robotics (SVL + `c-step` Survival Bootstrapping)

**Règle :** ne pas modifier `official-hsvl/` (tout notre code va dans `cstep_hsvl/` en important les modules officiels).  
**Deadline rapport :** 8 janvier 2027 (5–8 pages, max strict 8 pages).

---

## 1. Implémentation (`cstep_hsvl/`)

- [ ] **`cstep_hsvl/config.py`**
  - Créer `@dataclass AgentConfig` (mêmes défauts que `official-hsvl/hsvl/config/agent/hsvl.yaml` + paramètres `c_step_enabled`, `c_step_weight`, `c_step_tau`, `c_step_expectile`, `c_step_target_agg`, `c_step_warmup_steps`).
  - Créer `@dataclass TrainConfig` (`env_name`, `seed`, `train_steps`, `log_interval`, `eval_interval`, `save_interval`, `eval_episodes`, `save_dir`, `resume_from`).
  - Ajouter `PRESETS` conformes à la Table 3 du papier SVL :
    - `antmaze-medium-stitch-v0` : `discount=0.99`, `actor_p_trajgoal=0.5`, `actor_p_randomgoal=0.5`
    - `antmaze-large-stitch-v0` : `discount=0.995`, `actor_p_trajgoal=0.5`, `actor_p_randomgoal=0.5`
    - `antmaze-giant-stitch-v0` : `discount=0.995`, `actor_p_trajgoal=0.5`, `actor_p_randomgoal=0.5`
    - `antmaze-large-navigate-v0` : `discount=0.995`, `actor_p_trajgoal=1.0`, `actor_p_randomgoal=0.0`
    - `humanoidmaze-large-stitch-v0` : `discount=0.995`, `subgoal_steps=100`, `num_log_bins=500`, `actor_p_trajgoal=0.5`, `actor_p_randomgoal=0.5`

- [ ] **`cstep_hsvl/datasets_cstep.py`**
  - Importer les helpers de `hsvl.utils.datasets`.
  - Écrire `HGCDataset_sample_cstep(...)` : même sampler que `HGCDataset_sample`, en ajoutant `"final_observations": Dataset_get_observations(final_state_idxs, dataset, config["frame_stack"])` dans le batch.

- [ ] **`cstep_hsvl/survival_cstep.py`**
  - `create_perbin_cstep_loss_fn(bins, gamma, add_tail=True)` :
    - Reconstruire $\log S_{\bar\theta}(b_m \mid s_{\text{fin}}, g)$ (`stop_gradient`).
    - Décaler de $+c$ sur les log-bins non uniformes par interpolation log-linéaire pour $j \ge \text{edge}$ (`edge = searchsorted(bins, c, 'left')`).
    - Calculer $\tilde{h}_j = -\mathrm{expm1}(\min(0, \log\tilde{S}(b_{j+1}) - \log\tilde{S}(b_j)))$ et la BCE pondérée par $\tilde{S}(b_j)$ en espace logit (`jax.nn.log_sigmoid`).
    - Pondération Expectile ($\tau_{\text{exp}} = 0.5$ → Mean ; $\tau_{\text{exp}} = 0.75$ → Exp.) avec $\tilde{V} = -\frac{1-\gamma^{c+1}}{1-\gamma} + \gamma^{c+1} V_{\bar\theta}(s_{\text{fin}}, g)$.
    - Masquer avec $(1 - \delta) \cdot \text{valid} \cdot \mathbb{1}[\text{edge} < K]$.
  - `create_perbin_risk_fn(bins, alpha=0.9, lam=0.5)` :
    - Calculer $\mathbb{E}[T]$, $\mathrm{VaR}_\alpha(T)$, $\mathrm{CVaR}_\alpha(T)$ et $\mathbb{E}[T] + \lambda\,\mathrm{CVaR}_\alpha(T)$ depuis `(logit0, logits)`.

- [ ] **`cstep_hsvl/agent_cstep.py`**
  - Implémenter `CStepHSVL` (en réutilisant `GCSurvivalValue`, `GCActor`, `GCEncoder`, `ModuleDict`, `TrainState`, `create_log_bins`, `create_perbin_value_fn`, `create_perbin_nll_fn` de `hsvl`).
  - Stocker `target_params` séparément (uniquement `goal_rep` + `value`, hors Optax Adam) quand `c_step_enabled=True` ; `None` sinon (comportement identique à la baseline).
  - Dans `value_loss` : ajouter `warmup_gate * c_step_weight * cstep_loss` et logger `svl_loss`, `cstep_loss`, `cstep_rate`, `cstep_v_tilde_mean`, `cstep_adv_pos_frac`.
  - Dans `sample_and_update` : mise à jour EMA Polyak (`optax.incremental_update`) de `target_params` avec `c_step_tau`.

- [ ] **`cstep_hsvl/train_cstep.py`**
  - CLI `argparse` (choix `--preset`, flags `--c-step`, `--expectile`, `--seed`, `--train-steps`, `--resume`, etc.).
  - Zéro Hydra / zéro `our_slurm` / zéro W&B.
  - Logs locaux dans `save_dir/metrics.jsonl` + affichage console (`tqdm.write`).
  - Sauvegarde périodique des checkpoints (`params_{step}.pkl`) et reprise `--resume`.
  - Évaluation via `evaluate()` de `hsvl.utils.evaluation` (avec `eval_gaussian=None`).

- [ ] **`cstep_hsvl/eval_risk.py`**
  - Charger un checkpoint `.pkl` entraîné.
  - Évaluer la courbe $S_\theta(t)$ et comparer $V_\theta$, $\mathbb{E}[T]$, $\mathrm{CVaR}_{90\%}(T)$ et $\mathbb{E}[T] + \lambda\,\mathrm{CVaR}_{90\%}(T)$ sans réentraînement.

- [ ] **`LLM_USAGE.md`** (racine)
  - Noter au fil de l’eau l’aide LLM utilisée (analyse d’`official-hsvl/`, contournement `our_slurm`/W&B via `cstep_hsvl/`, vérification math/code, rédaction) pour la *Declaration of LLM Use* du rapport.

---

## 2. Expérimentations GPU (Colab L4 / Kaggle 2×T4)

- [ ] **Smoke test** (`antmaze-large-stitch-v0`, `20k` steps, `eval_episodes=10`) :
  - Vérifier `steps/s`, VRAM, absence de `NaN`, `value/cstep_rate ≈ 0.32`, `metrics.jsonl` et reprise `--resume`.
- [ ] **Runs principaux (1M steps, 3 seeds chacun)** :
  - `antmaze-large-stitch-v0` : `HSVL` vs `HSVL+c-step (Mean, 0.5)` vs `HSVL+c-step (Exp., 0.75)`
  - `antmaze-medium-stitch-v0` : `HSVL` vs `HSVL+c-step (Mean, 0.5)` vs `HSVL+c-step (Exp., 0.75)`
  - `antmaze-large-navigate-v0` : `HSVL` vs `HSVL+c-step (Exp., 0.75)` (non-régression, 2–3 seeds)
- [ ] **Ablations & bonus (selon budget GPU restant)** :
  - `c_step_expectile ∈ {0.5, 0.75, 0.9}` et `c_step_warmup_steps ∈ {0, 50000}` sur `antmaze-large-stitch-v0`
  - Effet de `actor_p_randomgoal` (`0.0` vs `0.5`) sur `antmaze-large-stitch-v0`
  - `antmaze-giant-stitch-v0` ou `humanoidmaze-large-stitch-v0` (1–2 seeds si temps L4 dispo)
  - Évaluation *risk-sensitive* (`eval_risk.py`) sur les checkpoints entraînés
- [ ] *(Optionnel, plus tard)* Tests unitaires `pytest` sur `survival_cstep.py` et `agent_cstep.py`.

---

## 3. Rapport MVA (deadline 8 janvier 2027)

- [ ] Copier le template `Context/mva-robotics-template/` dans `report/` et vérifier la compilation `latexmk -pdf main.tex`.
- [ ] Rédiger le rapport (**5–8 pages**, strict max 8 pages) :
  - Intro + Background SVL (Prop. 4.1, censure Lemma 4.2, bins géométriques, analyse du sampler)
  - Diagnostic de l’échec sur `stitch`
  - Méthode `c-step` survival bootstrapping (log-bins + Expectile)
  - Résultats OGBench + ablations + analyse *risk-sensitive*
  - Limites / Conclusion + **Declaration of LLM Use** + Bibliographie
- [ ] Relecture finale avec Samy et envoi par mail à :
  - `justin.carpentier@inria.fr`
  - `yann.dubois-de-mont-marin@inria.fr`
  - `theotime.le-hellard@inria.fr`
