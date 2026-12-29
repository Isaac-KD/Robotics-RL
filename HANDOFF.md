# HANDOFF — Projet MVA Robotics (SVL + `c-step` Survival Bootstrapping)

Dernière mise à jour : **28 décembre 2026**  
Dépôt : `https://github.com/Isaac-KD/Robotics-RL.git` (branche `main`, HEAD = `3e40119`, working tree clean)

---

## 1. Contexte & contraintes du rendu

- **Papier étudié** : *SVL: Goal-Conditioned Reinforcement Learning as Survival Learning*, F. Nguimatsia Tiofack, F. Schramm, T. Le Hellard, J. Carpentier, ICML 2026 (`arXiv:2604.17551`).
- **Auteurs du projet** : Samy Mancer & Isaac Kinane (Master MVA, ENS Paris-Saclay).
- **Deadline rapport** : **8 janvier 2027**.
- **Format** : **5 à 8 pages** (strict maximum 8 pages), à partir du template `Context/mva-robotics-template/` (`main.tex`, `mva-robotics.sty`, `icml2026.sty`, `references.bib`). Compile avec `latexmk -pdf main.tex`.
- **Obligatoire** : section **Declaration of LLM Use** (quels LLMs, pour quoi — code / analyse / rédaction — et comment les sorties ont été vérifiées).
- **Envoi par mail** aux 3 enseignants :
  - `justin.carpentier@inria.fr`
  - `yann.dubois-de-mont-marin@inria.fr`
  - `theotime.le-hellard@inria.fr`
- **Poster existant** : `Context/robotique.pdf` (théorie Prop. 4.1 / Lemma 4.2 / binning `500 → 337`, analyse du sampler, toy 2D continus : `Large-Stitch` 27% → 57% Mean / 74% Exp. vs HIQL 69% ; `Giant-Navigate` 50–51% vs HSVL 53%).
- **Note** : `Context/` est ignoré par `.gitignore`.

---

## 2. Architecture du dépôt (`official-hsvl/` est 100 % intact)

Le dossier `official-hsvl/` (clone de `Simple-Robotics/hierarchical-survival-value-learning`, Python 3.10 + `jax==0.4.23` + `flax==0.7.4` + `optax==0.2.2` + `mujoco==3.2.6` + `ogbench==1.2.1`) **n’a jamais été modifié** (`git diff official-hsvl/` vide). Son venv est dans `official-hsvl/.venv`.

Tout notre code vit à la racine (modifications marquées `#### Isaac ####`) :
- `c_datasets.py` — copie de `hsvl/utils/datasets.py` ajoutant `final_observations` ($s_{\text{fin}} = s_{t+c}$) dans le `batch`.
- `c_survival.py` — copie de `hsvl/utils/survival.py` ajoutant `create_perbin_cstep_loss_fn(bins, gamma, expectile=0.5, add_tail=True)` :
  - Décale la courbe log-survie cible $\log S_{\bar\theta}(b_m \mid s_{\text{fin}}, g)$ de $+c$ sur les log-bins non uniformes via `jnp.interp`.
  - Calcule $\tilde h_j = -\mathrm{expm1}(\min(0, \log\tilde S(b_{j+1}) - \log\tilde S(b_j)))$ et la BCE pondérée par $\tilde S(b_j)$ en espace logit (`jax.nn.log_sigmoid`).
  - Masque `j >= censor_edge` (`searchsorted(bins, censor, 'left')`) et `(1 - is_event)`.
  - Pondération Expectile style IQL : `w = 1.0` si `expectile == 0.5` (Mean), sinon `2*tau` si $\tilde V \ge V_{\text{cur}}$ else `2*(1-tau)`, avec $\tilde V = -\frac{1-\gamma^c}{1-\gamma} + \gamma^c V_{\bar\theta}(s_{\text{fin}}, g)$.
  - Vérifié numériquement sur `H=10000`, `499` bins : gradient max `3.9e-8` sur loi géométrique sans mémoire ; `is_event=1` → `0.0` ; `c=H` → `0.0` ; ratios expectile exacts `1.500 / 0.500`.
- `c_agent.py` — copie de `hsvl/agent.py` renommée `C_HSVL` (enregistrée sous `"hsvl-c"`), ajoutant `target_params` (copie EMA Polyak via `optax.incremental_update`, `c_step_tau=0.005`), appelant `cstep_loss` sur `(final_observations, value_goals)`, loggant `svl_loss` et `cstep_loss`. `low_actor_loss` et `high_actor_loss` sont inchangées.
- `c_train.py` — copie de `official-hsvl/train.py` avec :
  - `AGENT_REGISTRY` fusionnant `hsvl` (officiel non modifié) et `hsvl-c`.
  - Config racine `main.yaml` (sans `our_slurm`, sans W&B).
  - `JsonlLogger` local (écrit `metrics.jsonl`, **ouvre/écrit/ferme à chaque ligne** pour sync Google Drive FUSE en direct, `NaN`/`Inf` → `null`).
  - Sauvegarde du `seed` résolu dans `config.json` / `config.yaml`.
  - Option `matmul_precision` (`default` / `tensorfloat32` / `bfloat16`).
  - Option `resume_from` (round-trip vérifié pour `hsvl` et `hsvl-c`, warmup JIT jeté pour garder le step restauré, alignement `sync_interval - (step % sync_interval)`).
- `eval_ckpt.py` — script d’évaluation standalone de fichiers `params_*.pkl` via leur `config.json` voisin.
- `main.yaml`, `agent/hsvl.yaml`, `agent/hsvl-c.yaml` — configs Hydra (identiques à l’officiel + `c_step_tau: 0.005`, `c_step_expectile: 0.75`).
- `run_experiments_Isaac.py` — lanceur simple (~67 lignes), Google Drive auto (`/content/drive/MyDrive/Robotics-RL-runs`), skip auto via `done.txt`, dossiers smoke séparés (`exp_smoke_s42`).
- `colab.ipynb` — notebook Colab Pro (4 cellules).
- `DEVIATIONS.md` — liste exhaustive des écarts vs le papier (`matmul_precision=bfloat16` uniquement pour le calcul ; `1M` steps, `num_log_bins=800`, `actor_p=(0, 0.5, 0.5)` sur `-stitch` et `(0, 1, 0)` sur `-navigate` sont 100 % conformes à la Table 3).
- `TODO.md` — checklist initiale (en grande partie dépassée par ce handoff).

### Commits clés
- `456805f` : baseline `official-hsvl/` intacte.
- `1a02d2e` : implémentation `c-step` (`c_datasets`, `c_survival`, `c_agent`, `c_train`).
- `f23aa4e` / `5abda09` : `matmul_precision`, `run_experiments_Isaac.py`, `DEVIATIONS.md`.
- `016fab7` : `JsonlLogger` sync Drive en direct, `resume_from`, `eval_ckpt.py`.
- `3e40119` : fix alignement `sync_interval` après reprise.

---

## 3. Résultats complets vérifiés — 6 runs `1M` steps (`seed=42`, `bfloat16`, 250 eps/éval, `0 NaN`)

Tous les 6 runs ont `done.txt` et tous leurs checkpoints `params_{250k,500k,750k,1M}.pkl` sur Google Drive.

| Environnement | Méthode | Papier Table 1 (`n=4`) | `250k` | `500k` | `750k` | **`1M`** | T1–T5 @`1M` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`antmaze-large-stitch-v0`** | `HIQL` *(TD)* | `67.0 %` | — | — | — | — | — |
| **`antmaze-large-stitch-v0`** | **`HSVL` (baseline)** | `31.0 %` | — | — | — | **`30.8 %`** | `12 / 0 / 76 / 48 / 18` |
| **`antmaze-large-stitch-v0`** | **`c-step Mean (0.5)`** | — | `35.6 %` | `57.2 %` | `56.4 %` | **`67.2 %`** (**`+36.4`**) | `42 / 48 / 94 / 88 / 64` |
| **`antmaze-large-stitch-v0`** | **`c-step Exp. (0.75)`** | — | **`49.6 %`** | **`58.4 %`** | **`56.8 %`** | **`56.4 %`** (**`+25.6`**) | `62 / 22 / 96 / 72 / 30` |
| **`antmaze-large-navigate-v0`** | `HIQL` *(TD)* | `91.0 %` | — | — | — | — | — |
| **`antmaze-large-navigate-v0`** | `HSVL` *(baseline)* | `92.0 %` | — | — | — | — | — |
| **`antmaze-large-navigate-v0`** | **`c-step Mean (0.5)`** | — | `93.6 %` | **`94.4 %`** | `92.4 %` | **`92.4 %`** (**`+0.4`**) | `94 / 92 / 96 / 88 / 92` |
| **`antmaze-large-navigate-v0`** | **`c-step Exp. (0.75)`** | — | **`94.4 %`** | `91.6 %` | **`92.8 %`** | **`93.2 %`** (**`+1.2`**) | `96 / 86 / 92 / 96 / 96` |
| **`antmaze-giant-stitch-v0`** | `HIQL` *(TD)* | `2.0 %` | — | — | — | — | — |
| **`antmaze-giant-stitch-v0`** | `HSVL` *(baseline)* | `0.0 %` | — | — | — | — | — |
| **`antmaze-giant-stitch-v0`** | **`c-step Mean (0.5)`** | — | `0.0 %` | `0.0 %` | `1.2 %` *(T5=6%)* | **`0.0 %`** | `0 / 0 / 0 / 0 / 0` |

### Détails train finaux (`@1M`, `mean_event_rate ≈ 0.680` sur tous les runs)
- `large-stitch | hsvl_s42` : `val=1.579`, `v_mean=-74.28`, `v_min=-127.34`, `ha_mse=0.408`, `la_mse=0.0473`, `gn=7267`. *(Logs `250k→750k` perdus par l’ancien Drive FUSE ; `500→250k` et `750.5k→1M` disponibles. Checkpoints `250k/500k/750k` toujours sur Drive si besoin d’éval rétroactive.)*
- `large-stitch | mean_s42` : `val=4.061` (`svl=1.594`, `cstep=2.467`), `v_mean=-94.75`, `v_min=-200.00`, `ha_mse=0.389`, `la_mse=0.0441`, `gn=9752`.
- `large-stitch | exp_s42` : `val=3.979` (`svl=1.630`, `cstep=2.349`), `v_mean=-92.79`, `v_min=-199.97`, `ha_mse=0.392`, `la_mse=0.0472`, `gn=9078`.
- `large-navigate | mean_s42` : `val=6.713` (`svl=4.429`, `cstep=2.283`), `v_mean=-119.18`, `v_min=-200.00`, `ha_mse=0.125`, `la_mse=0.0377`, `gn=4833`.
- `large-navigate | exp_s42` : `val=5.935` (`svl=4.434`, `cstep=1.501`), `v_mean=-118.59`, `v_min=-200.00`, `ha_mse=0.127`, `la_mse=0.0364`, `gn=3888`.
- `giant-stitch | mean_s42` : `val=3.226` (`svl=1.549`, `cstep=1.677`), `v_mean=-95.36`, `v_min=-200.00`, `ha_mse=0.428`, `la_mse=0.0476`, `gn=8281`.

### Smoke tests & validation `bfloat16` vs `FP32` (`antmaze-large-stitch-v0`, `20k` steps, `10 eps/tâche`)
- `exp_s42_smoke20k` (L4 **FP32**) : `60.65 it/s`, `svl=4.119`, `cstep=2.635`, `v_mean=-92.32`, `ha_mse=0.463`, eval `0.24` (`T3=0.90`).
- `exp_smoke_s42` (A100 **BF16**) : `108.27 it/s`, `svl=4.141`, `cstep=2.478`, `v_mean=-91.65`, `ha_mse=0.463`, eval `0.20` (`T3=0.90`).
- `hsvl` FP32 (L4) vs BF16 (A100) @ `50k` : `val=2.984` vs `2.927`, `v_mean=-74.57` vs `-74.45`, `v_min=-127.340530` identique à 6 décimales.
- Conclusion pour le rapport : **aucune dérive numérique notable en `bfloat16`**. (Sur L4, BF16 ≈ FP32 en vitesse ~60–69 it/s ; sur A100, BF16 ≈ ×1.8 : 108–125 it/s.)

### Découvertes scientifiques clés (à mettre en avant dans le rapport)
1. **Plafond mathématique exact de `HSVL` sur `stitch`** : pour `γ = 0.995` et un segment max de `202` steps, $-\frac{1 - 0.995^{202}}{1 - 0.995} = -127.340517$. Or `v_min` de `hsvl_s42` reste figé dans `[-127.3418, -127.3390]` de `10k` à `1M` steps ! `c-step` débloque immédiatement la plage complète `[-200, 0]` dès le step `2 000`.
2. **Gain massif sur `large-stitch`** : `+36.4 pts` (**Mean `67.2 %`**, égale `HIQL = 67.0 %`) et `+25.6 pts` (**Exp. `56.4 %`**). `Exp.` apprend beaucoup plus vite au début (`49.6 %` vs `35.6 %` à `250k`), mais sur cette unique seed `s42`, `Mean` finit plus haut (`T2: 48% vs 22%`, `T5: 64% vs 30%`) — discussion intéressante sur le biais optimiste d’Expectile sur locomotion 3D bruitée vs toy 2D déterministe (toujours préciser `n=1` seed !).
3. **Non-régression totale sur `large-navigate`** : Mean `92.4 %` (moyenne 500k–1M : `93.1 %`), Exp. `93.2 %` (moyenne 500k–1M : `92.5 %`) vs `HSVL = 92.0 %` et `HIQL = 91.0 %` (Table 1).
4. **Limite claire sur `giant-stitch`** : `0.0 %` @ `1M` (pic `1.2 %` / `T5 = 6 %` @ `750k`, vs `HSVL = 0 %`, `HIQL = 2 %`). Avec `γ = 0.995` sur ~1000+ steps, $0.995^{1000} \approx 0.0067$ écrase le signal vers `-200` avant d’atteindre le départ même quand le critic converge (`svl=1.549`, `cstep=1.677`). Piste : tester `γ = 0.999` (comme `humanoidmaze-giant` Table 3).

---

## 4. Emplacement des logs & IDs Google Drive

### Copies locales déjà téléchargées (hors repo, dossier scratch de la conversation précédente)
`/Users/isaac/.gemini/antigravity/brain/7139395a-b64f-41d6-83d7-5c9d0065cee7/scratch/drive_runs/`
- `hsvl_a100_bf16_live_metrics.jsonl` (steps `500 → 250k`) + `hsvl_s42_1M_metrics.jsonl` (steps `750.5k → 1M` + eval `1M`)
- `mean_s42_crash_metrics.jsonl` (steps `500 → 832k` + evals `250k/500k/750k`) + `mean_s42_1M_metrics.jsonl` (steps `750.5k → 1M` + eval `1M`)
- `exp_s42_1M_metrics.jsonl` (steps `500 → 1M` + 4 evals)
- `nav_mean_s42_1M_metrics.jsonl` (steps `500 → 1M` + 4 evals)
- `nav_exp_s42_live_metrics.jsonl` (steps `500 → 513.5k` + evals `250k/500k`) + `nav_exp_s42_1M_metrics.jsonl` (steps `500.5k → 1M` + evals `750k/1M`)
- `giant_mean_s42_1M_metrics.jsonl` (steps `500 → 1M` + 4 evals)
- Smokes : `exp_smoke_l4_fp32_{config.json,metrics.jsonl}`, `exp_smoke_a100_bf16_{config.json,metrics.jsonl}`

**Recommandation** : copier immédiatement ces `.jsonl` / `.json` dans un dossier `results/` du repo (hors `.gitignore`) pour ne pas dépendre du répertoire `scratch/` !

### Google Drive (`Robotics-RL-runs`, root ID : `14A6NL3q0O6qX2Sv0Y6O8uZ2we7Gga77Q`)
- `antmaze-large-stitch-v0` : `1XJxCHGWcbbh-jY-Z1Q5TBYNe4GyLqdDY`
  - `hsvl_s42` : `1SdSL0jksQrXNNLhTpW9DfJA5qKFSTyqY` (`230046` contient `params_{250k,500k,750k}.pkl` ; `100001` contient `params_1M.pkl`, `done.txt`, `metrics.jsonl` ID `1A5ttSWfnyGPzVaEy801DWDMpNPshXLcN`)
  - `mean_s42` : `1QY-WOZ_xitgLT56Lq8czsIHj21u2Mi8h` (`110915` = `metrics.jsonl` ID `1aRIvmpBMYPZVf_b7T29NVQvlAHnVC8Xa` + `params_{250k,500k,750k}.pkl` ; `152531` = `metrics.jsonl` ID `15Wwtp7ZCDfGj7HlPkPmf4KyrUw8AmfW7` + `params_1M.pkl` + `done.txt`)
  - `exp_s42` : `19hWOEpuLJ-8PIUNIK1P_L50O4x9t4rXc` (`164223` = `metrics.jsonl` ID `1Qa3blMeuQJapO6Ps3A9r-DnP7sQAWBEq` + 4 `.pkl` + `done.txt`)
  - `exp_s42_smoke20k` / `exp_smoke_s42` : smokes 20k
- `antmaze-large-navigate-v0` : `1jK2DWy2HcdWEWlyN2gz37_Yw4kF9ezQm`
  - `exp_s42` : `1p2LSMRx81dh6ctHxqQFwE9Qpcchd_Olk` (`215630` = `metrics.jsonl` ID `1HaCl2otc0JvE9S4jtr0Ua_BRevpZtaA9` + `params_{250k,500k}.pkl` ; `004005` = `metrics.jsonl` ID `1UBr8-xx7AUuBG97UjMnBUFFqGo0zVZea` + `params_{750k,1M}.pkl` + `done.txt`)
  - `mean_s42` : `1Eyq_dri2QWPZqngDJk7jqa5eZGGD40Sj` (`030430` = `metrics.jsonl` ID `18qT0BSTwGRD9TyeFJJkRNSL7SXGz_gJQ` + 4 `.pkl` + `done.txt`)
- `antmaze-giant-stitch-v0` : `1XY0vSbDXdcJXZ-bWMbXjqZAla-zXSpTe`
  - `mean_s42` : `1LGGgHF6zfdBLAWdt1EAt92UHxBZVS-_i` (`093447` = `metrics.jsonl` ID `1KRj4NycNJNjQ__xugZA8j8PuxRv7VHjx` + 4 `.pkl` + `done.txt`)

*(Note : le CLI `gdrive` subit parfois des `RATE_LIMIT_EXCEEDED` transitoires sur le projet partagé — privilégier des `ls` / `download` séquentiels et éviter `tree`.)*

---

## 5. Pièges connus (ne pas refaire)

- **T4** : pas de Tensor Cores `bfloat16`/`TF32` → utiliser `matmul_precision=default` sur T4 (sur L4/A100, garder `bfloat16`).
- **`official-hsvl/hsvl/config/main.yaml`** : contient `override hydra/launcher: our_slurm` (inexistant hors cluster Inria). Ne pas modifier `official-hsvl/` — utiliser notre `c_train.py` + `main.yaml`.
- **Reprise (`resume_from`)** : résolu par `3e40119` (`sync_interval - (step % sync_interval)`).
- **`stitch` dans `hsvl.yaml`** : par défaut `actor_p_trajgoal=1.0, actor_p_randomgoal=0.0` (valable pour `navigate` uniquement). Toujours passer `agent.actor_p_trajgoal=0.5 agent.actor_p_randomgoal=0.5` sur `-stitch` (Table 3 du papier).
- **W&B** : explicitement refusé par l’utilisateur — rester en `JsonlLogger` local.
- **Code** : l’utilisateur préfère garder les scripts simples/lisibles et `official-hsvl/` intact.

---

## 6. Prochaines étapes recommandées (d’ici le 8 janvier 2027)

### Priorité 1 — Rapport MVA (CPU Mac, 0 crédit GPU)
1. Copier les `.jsonl` de `scratch/drive_runs/` dans `results/` (et vérifier `git status`).
2. Écrire un petit script `plot_results.py` qui génère les figures PDF vectorielles :
   - Courbes de succès (`250k → 1M`) : `large-stitch` (`HSVL` ligne horizontale `30.8%` vs `Mean` vs `Exp.`) et `large-navigate` (vs `HSVL 92%` / `HIQL 91%`).
   - Barplot par tâche `T1–T5` @ `1M` sur `large-stitch` (montre `T2: 0% → 48%`, `T4: 48% → 88%`, `T5: 18% → 64%`).
   - Courbe **`v_min`** (`HSVL` bloqué à `-127.34` vs `c-step` à `-200.00` dès `2k` steps) + `svl_loss` / `cstep_loss` + validation `BF16 vs FP32`.
3. Copier `Context/mva-robotics-template/` dans `report/` et rédiger **5–8 pages** (strict max 8 pages) :
   - Intro & problématique GCRL long horizon
   - Rappel SVL (Prop. 4.1, censoring MLE / Lemma 4.2, bins géométriques `800→499` / `500→337`, analyse du sampler du poster)
   - Diagnostic de l’échec sur `stitch` (`v_min = -127.34` exact, `32%` random goals censurés, `actor_p=(0, 0.5, 0.5)`)
   - Méthode `c-step` survival bootstrapping (log-bins via `jnp.interp`, BCE pondérée par $\tilde S$, Mean vs Expectile, EMA $\bar\theta$)
   - Résultats OGBench (tableau 6 runs `1M`, discussion `Mean` vs `Exp.`, non-régression `navigate`, limite `giant-stitch` `γ=0.995`, synthèse 2D poster) + mention explicite de `DEVIATIONS.md` (`bfloat16`, `n=1` seed)
   - Limites & perspectives (`γ=0.999` sur `giant`, multi-seeds, *competing risks*, *risk-sensitive* $\mathbb{E}[T] + \lambda\,\mathrm{CVaR}_{90\%}(T)$)
   - **Declaration of LLM Use** (obligatoire — inclure assistance code `c_*` / `run_experiments_Isaac` / `eval_ckpt`, analyse logs Drive, `DEVIATIONS.md`, rédaction/figures, + comment tout a été vérifié) + bibliographie.

### Priorité 2 — Bonus optionnels (si temps / budget GPU restant)
- `eval_ckpt.py` sur `hsvl_s42` (`params_{250k,500k,750k}.pkl`) pour compléter la courbe `250k→1M` de la baseline.
- `eval_risk.py` ($\mathbb{E}[T] + \lambda\,\mathrm{CVaR}_{90\%}(T)$ sur les `.pkl` déjà sauvés — coût minime).
- Multi-seeds (`seed=0, 1`) sur `antmaze-large-stitch-v0` (`mean` vs `exp`, via **Kaggle 2×T4 gratuit**, `matmul_precision=default`) pour confirmer statistiquement `Mean` vs `Exp.`.
- `antmaze-giant-stitch-v0` avec `agent.discount=0.999` (tester l’hypothèse du discount).
