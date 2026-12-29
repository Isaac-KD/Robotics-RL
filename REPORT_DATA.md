# REPORT_DATA — Factsheet brut (Projet MVA Robotics)

Contrainte source : tous les chiffres ci-dessous sont vérifiés (`results/summary.json`, `metrics.jsonl`, `DEVIATIONS.md`, `c_*.py`, `Context/2604.17551v1.pdf`, `Context/robotique.pdf`, `Context/mail.md`). Zéro extrapolation.

---

## 1. Cadre administratif & Template

- **Auteurs** : 1. Isaac Kinane (`kinane.isaac@gmail.com`), 2. Samy Mancer (`samymancer21@gmail.com`) — Master MVA, ENS Paris-Saclay
- **Cours / Enseignants** : MVA Robotics 2026–27 ; envoyer à `justin.carpentier@inria.fr`, `yann.dubois-de-mont-marin@inria.fr`, `theotime.le-hellard@inria.fr`
- **Deadline** : `2027-01-08` (étendue depuis `2026-12-18`)
- **Format strict** : **5 à 8 pages max** ; template officiel `Context/mva-robotics-template/main.tex` (`mva-robotics.sty`, `icml2026.sty`, `icml2026.bst`, compile `latexmk -pdf`)
- **Sections du template** : `Abstract`, `Introduction`, `Problem Statement` (`Problématique`), `Methodology` (`Méthodologie`), `Results` (`Résultats`), `Conclusion`, **`Declaration of LLM Use` (obligatoire)**, `References`
- **Règle de style critique (utilisateur)** : prose simple et directe d'étudiant M2 / chercheur, peu de chiffres dans l'Abstract, ne pas citer les noms de fichiers/fonctions de code (`.py`, `searchsorted`, etc.), ne pas sur-citer la 2D quand on a la 3D, ne pas répéter les suffixes `-v0` en boucle.
- **Bibliographie vérifiée (`report/references.bib`, 6 clés)** :
  - `nguimatsiatiofack2026svl` (SVL, ICML 2026 / `arXiv:2604.17551`)
  - `park2025ogbench` (OGBench, ICLR 2025)
  - `park2023hiql` (HIQL, NeurIPS 2023)
  - `eysenbach2022crl` (CRL, NeurIPS 2022)
  - `kostrikov2022iql` (IQL, ICLR 2022)
  - `peng2019awr` (AWR, `arXiv:1910.00177`, 2019)

---

## 2. Théorie SVL & Audit préalable

### Formulation SVL
- MDP GCRL : $r = -1$/pas jusqu'à $g$ (fin d'épisode). Premier temps d'atteinte $T^\pi(s,g)$ ($\infty$ si jamais atteint).
- Survie $S^\pi(t|s,g) = \Pr(T^\pi > t)$ ; risque discret $h^\pi(t|s,g) = \Pr(T^\pi = t \mid T^\pi \ge t)$ ; $S^\pi(t) = \prod_{k=0}^t (1 - h^\pi(k))$.
- **Prop. 4.1** : $V^\pi(s,g) = -\sum_{t=0}^\infty \gamma^t S^\pi(t|s,g)$.
- Tuple $(s,g,\tau,c,\delta)$ : succès $\tau \le c$ ($\delta=1$), censure à droite en $c$ ($\delta=0$).
- **MLE censuré ($\mathcal{L}_{\mathrm{SVL}}$)** : $-\mathbb{E}[\delta(\log h_\theta(\tau) + \sum_{k<\tau}\log(1-h_\theta(k))) + (1-\delta)\sum_{k\le c}\log(1-h_\theta(k))]$. Sous $T \perp C$ : consistance et convergence $O(n^{-1/2})$ (Lemme 4.2), sans bootstrapping.
- **Implémentation officielle** (`official-hsvl/`, conservée 100 % intacte, `git diff` vide) : $H=10\,000$, bins géométriques dédupliqués (`500` bornes $\to K=337$ ; `800` bornes [défaut code vs `500` Table 3] $\to K=499$), survie constante par intervalle (PCS) + queue $-\gamma^H S(H)/(1-\gamma)$ ; tête critique = backbone MLP + base temporelle conditionnée de rang faible $\Psi \in \mathbb{R}^{16 \times K \times 256}$ ($w(z)^\top \Psi c(z)$) + `time_bias` partagé par bin ; deux acteurs AWR (haut niveau sous-objectif + bas niveau action, $\beta=3$) identiques à HIQL.

### Audit 1 — Grilles exactes (géométrie OGBench, $2\times 2$ états/cellule, $\gamma=0.95$, $100\text{k}$ trans., 5 graines ; `robotique.pdf`)
- **Prop. 4.1** : identité exacte à la précision machine.
- **Coupures aléatoires (RMSE sur $V$, en pas)** :
  - coupure = jamais atteint : biais `-1.31` pas
  - rejet des trajectoires coupées : biais `+0.89` pas
  - coupure = arrivée : biais `+0.84` pas
  - MLE censuré (SVL) : non biaisé, pente `-0.51` ($\propto n^{-0.51}$, conforme à $n^{-0.5}$ Lemme 4.2)
- **Discrétisation (`500` $\to$ `337` bins)** : variation sur $V < 0.4\%$.

### Audit 2 — Loi d'échelle données sur HumanoidMaze (`robotique.pdf`, code officiel, 1 graine, 250 éval eps, `0.6–0.7M` pas)
- `antmaze-large-navigate` : repro `89%` (papier `92 ± 1%`) ; `antmaze-giant-navigate` : repro `44%` (papier `74 ± 1%`).
- `humanoidmaze-giant-navigate` (1000 éps, `4M` transitions) : repro **`82%`** (papier `81 ± 1%`).
- `humanoidmaze-giant-navigate` réduit à moitié d'épisodes (500 éps, `2M` transitions) : **`68%`** (`-14 pts`), proche de `humanoidmaze-large-navigate` (`66 ± 1%`, `2M` trans.) $\implies$ **confirme la conjecture de Sec. 5.1 du papier**.

### Audit 3 — Équilibre du sampler hindsight (`c_datasets.py`, vérifié sur $40\text{M}$ tuples ; `robotique.pdf`)
- Depuis $s_i$ (fin de trajectoire en $f$) : `0.08` $g=s_i$ ($\tau=0$) ; `0.60` $g=s_{i+G}$, $G\sim\mathrm{Geom}(1-\gamma)$ borné à $f$ ; `0.32` état aléatoire du dataset (censuré $c=f-i$).
- Limite longues trajectoires :
  $$\hat P(\tau=t \mid s,g) \approx \frac{0.6(1-\gamma)\gamma^{t-1}\nu_t(s\to g)}{0.6\,m_\gamma(s,g)+0.32\,\rho(g)}, \qquad \hat P(\text{never} \mid s,g) \approx \frac{0.32\,\rho(g)}{0.6\,m_\gamma(s,g)+0.32\,\rho(g)}$$
  ($\nu_t$ = prob. de visite, pas 1er passage ; $m_\gamma(s,g)=\sum_{t\ge 1}(1-\gamma)\gamma^{t-1}\nu_t$ ; $\rho(g)$ = densité marginale).
- Giant-Navigate, $2\,386$ paires à $12$ pas (plus court chemin) : politique des données moyen `37` pas (`75%` jamais atteint) vs loi apprise par SVL moyen `22` pas (`27%` "never"). En dynamique déterministe : $\hat V \le V^*$ ; ratio de densité identique à CRL (`eysenbach2022crl`).

---

## 3. Diagnostic du blocage sur Stitch & Méthode C-HSVL

### Structure des datasets OGBench (`~/.ogbench/data/*.npz`)
- `antmaze-large-navigate-v0` : `1,001,000` transitions, `1,000` épisodes, longueur exacte `1,001` états = **`1,000` pas** (`48×36` m, grille $9\times 12$).
- `antmaze-large-stitch-v0` : `1,005,000` transitions, `5,000` épisodes, longueur exacte `201` états = **`200` pas** (0 trajectoire directe T1 `(0,0)→(36,24)` ou T2).
- `antmaze-giant-stitch-v0` : `64×48` m, grille $12\times 16$, T1 `(0,0)→(52,36)` (~1000+ pas / 5+ segments).
- Robots : Ant (état 29D, action couple 8D) ; Humanoid (état 69D, action couple 21D).

### Plancher analytique exact de SVL sur Large-Stitch
- Avec $K=499$ bins géométriques (`num_log_bins=800`) : bin 158 = $[197, 200)$, **bin 159 = $[200, 202)$**, bin 160 = $[202, 204)$.
- Sur Large-Stitch ($c \le 200$) : l'indice d'arrêt de censure vaut $\le 159$, donc aucune pénalité $\log(1-h_j)$ sur $j \ge 159$. À l'inverse, les hits $\tau=200$ tombent dans bin 159 (gradient positif). Via le `time_bias` et la base $\Psi$ partagés, $h_{159} \to 1$ se propage aux paires inatteignables $\implies S(t)\to 1$ sur $t\le 201$, $0$ dès $b_{160}=202$.
- **Plancher exact ($\gamma=0.995$)** :
  $$V_{\min}^{\mathrm{SVL}} = -\sum_{t=0}^{201} 0.995^t = -\frac{1 - 0.995^{202}}{1 - 0.995} = -127.340517$$
- **Observé (`hsvl_s42`, pas `10k..1M`)** : `[-127.3418, -127.3390]`, final `-127.3408` (accord $< 3\times 10^{-4}$). Plancher théorique plein horizon : $-1/(1-0.995) = -200.0$.

### Extension C-HSVL ($c$-step survival bootstrapping)
- Conserve $\mathcal{L}_{\mathrm{SVL}}$ pur sur $\delta=1$ et le préfixe $k \le c$ ; ne bootstrap que la queue censurée ($k>c$) depuis la fin du segment $s_{\mathrm{fin}} = s_{t+c}$ via critique cible EMA $\bar\theta$ ($\rho_{\mathrm{EMA}} = 0.005$).
- Décalage de $+c$ pas de $\log S_{\bar\theta}(\cdot \mid s_{\mathrm{fin}}, g)$ par interpolation linéaire par morceaux en espace log-survie sur les bornes de bins $\implies \tilde S(b_j) = S_{\bar\theta}(b_j - c \mid s_{\mathrm{fin}}, g)$, $\tilde h_j = 1 - \tilde S(b_{j+1})/\tilde S(b_j)$.
- Perte :
  $$\mathcal{L}(\theta) = \mathcal{L}_{\mathrm{SVL}}(\theta) - \mathbb{E}\!\left[(1-\delta)\,w(\tilde V, V_\theta)\sum_{b_j \ge c}\tilde S(b_j)\big(\tilde h_j\log h_\theta(j)+(1-\tilde h_j)\log(1-h_\theta(j))\big)\right]$$
  (= entropie croisée / KL exacte en temps discret entre la loi cible décalée $\tilde p(T|T>c)$ et $p_\theta(T|T>c)$).
- Valeur cible $\tilde V = -\frac{1-\gamma^c}{1-\gamma} + \gamma^c V_{\bar\theta}(s_{\mathrm{fin}}, g)$, $V_\theta$ stop-grad.
- Pondérations : **Mean** ($\tau_{\mathrm{exp}}=0.5 \implies w=1$) ; **Expectile** IQL ($\tau_{\mathrm{exp}}=0.75 \implies w=1.5$ si $\tilde V \ge V_\theta$, sinon $w=0.5$).
- Acteurs AWR : strictement inchangés.
- **Tests unitaires analytiques** ($H=10\,000$, $499$ bins, loi géométrique $p=0.02$) : gradient max au point fixe $= 3.14\times 10^{-8}$ ; perte nulle si $\delta=1$ (`0.0`) ou $c=H$ (`0.0`) ; ratios de poids expectile exacts $= 1.5000 / 0.5000$.

---

## 4. Protocole & Écarts documentés (`DEVIATIONS.md`)

- **Identique au papier (Table 3 + défaut code)** : `train_steps=1M`, `lr=3e-4` (Adam), `batch_size=1024`, $\gamma=0.995$, $H=10\,000$, `num_log_bins=800` ($K=499$, vs `500` écrit Table 3), MLP `3×512` (critique & acteurs), GELU, LayerNorm, `k_basis=256`, `num_basis_sets=16`, `rep_dim=256`, `residual_actor=true`, `residual_critic=false`, `critic_agg=min` (ensemble 2 têtes), `add_tail=true`, `subgoal_steps=25` (antmaze), $\beta=3$, `value_p=(0.08, 0.6, 0.32)`, `actor_p=(0, 0.5, 0.5)` sur stitch / `(0, 1, 0)` sur navigate, éval `250` éps (`50 × 5` tâches, `temp=0`).
- **Écarts documentés** :
  1. `matmul_precision=bfloat16` sur Colab A100/L4 (identique pour HSVL, Mean, Exp ; paramètres, pertes survie, interpolation, Adam restent en FP32).
  2. `seed=42` unique (`n=1`) en 3D : `>15h` de GPU Colab Pro, crédits épuisés (vs `n=4` papier et `n=3` 2D).
  3. Infra : sans `our_slurm`/W&B ; `eval_interval=250k`, `save_interval=250k` ; JSONL local + `resume_from`.
  4. Trou de log Drive FUSE sur `hsvl_s42` entre `250k` et `750.5k` (avant écriture atomique par ligne ; checkpoints `250k/500k/750k` sauvés, `0 NaN` partout).

---

## 5. Résultats quantitatifs complets

### A. Benchmark principal 3D OGBench (`1M` steps, `250` eps/eval, `bfloat16`, `seed=42`, `0 NaN` sur 6M steps)

| Env | Méthode | Papier ($n=4$) [T1–T5] | 250k | 500k | 750k | **1M** | **T1 / T2 / T3 / T4 / T5 @1M** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `large-stitch` | HIQL (TD 1-step) | `67.0 ± 5` [`85/24/94/70/60`] | — | — | — | — | — |
| `large-stitch` | HSVL (repro `s42`) | `31.0 ± 2` [`13/4/69/55/13`] | — | — | — | **`30.8`** | `12 / 0 / 76 / 48 / 18` |
| `large-stitch` | **C-HSVL Mean** (`0.5`) | — | `35.6` | `57.2` | `56.4` | **`67.2`** | `42 / 48 / 94 / 88 / 64` |
| `large-stitch` | **C-HSVL Exp.** (`0.75`) | — | `49.6` | `58.4` | `56.8` | **`56.4`** | `62 / 22 / 96 / 72 / 30` |
| `large-navigate` | HIQL (TD 1-step) | `91.0 ± 2` [`93/78/96/94/94`] | — | — | — | — | — |
| `large-navigate` | HSVL (papier) | `92.0 ± 1` [`92/87/95/93/92`] | — | — | — | — | — |
| `large-navigate` | **C-HSVL Mean** (`0.5`) | — | `93.6` | `94.4` | `92.4` | **`92.4`** | `94 / 92 / 96 / 88 / 92` |
| `large-navigate` | **C-HSVL Exp.** (`0.75`) | — | `94.4` | `91.6` | `92.8` | **`93.2`** | `96 / 86 / 92 / 96 / 96` |
| `giant-stitch` | HIQL (TD 1-step) | `2.0 ± 2` [`0/5/0/3/0`] | — | — | — | — | — |
| `giant-stitch` | HSVL (papier) | `0.0 ± 0` [`0/0/0/0/1`] | — | — | — | — | — |
| `giant-stitch` | **C-HSVL Mean** (`0.5`) | — | `0.0` | `0.0` | `1.2` *(T5=6%)* | **`0.0`** | `0 / 0 / 0 / 0 / 0` |

### B. Diagnostics d'entraînement @`1M` (tous runs `mean_event_rate = 0.680–0.681`, `0 NaN`)

| Run | $\mathcal{L}_{\mathrm{tot}}$ | $\mathcal{L}_{\mathrm{SVL}}$ | $\mathcal{L}_{c\text{-step}}$ | $v_{\min}$ (@2k) | $v_{\min}$ (@1M) | $v_{\mathrm{mean}}$ (@1M) | HA MSE | LA MSE | Grad norm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `large-stitch \| hsvl_s42` | `1.579` | `1.579` | `0.000` | `-127.10` | **`-127.3408`** | `-74.28` | `0.408` | `0.0473` | `7267` |
| `large-stitch \| mean_s42` | `4.061` | `1.594` | `2.467` | `-195.84` | **`-199.9993`** | `-94.75` | `0.389` | `0.0441` | `9752` |
| `large-stitch \| exp_s42` | `3.979` | `1.630` | `2.349` | `-191.44` | **`-199.9739`** | `-92.79` | `0.392` | `0.0472` | `9078` |
| `large-navigate \| mean_s42` | `6.713` | `4.429` | `2.283` | — | `-200.0001` | `-119.18` | `0.125` | `0.0377` | `4833` |
| `large-navigate \| exp_s42` | `5.935` | `4.434` | `1.501` | — | `-200.0001` | `-118.59` | `0.127` | `0.0364` | `3888` |
| `giant-stitch \| mean_s42` | `3.226` | `1.549` | `1.677` | — | `-200.0001` | `-95.36` | `0.428` | `0.0476` | `8281` |

*(Progression `v_min` early on `mean_s42` : `500:-127.60`, `1k:-168.11`, `2k:-195.84`, `4k:-199.62`, `10k:-199.93` ; `hsvl_s42` : `10k:-127.3390`, `10k..1M ∈ [-127.3418, -127.3390]`.)*

### C. Parité FP32 (L4) vs BF16 (A100) sur `antmaze-large-stitch`

- **C-HSVL Exp (`0–20k`, eval `10 eps/tâche = 50 eps`)** :
  - L4 FP32 : `60.74 it/s`, `svl=4.119`, `cstep=2.635`, `v_min=-199.835`, `v_mean=-92.32`, `ha_mse=0.463`, eval **`24%`** (`0/0/90/10/20`)
  - A100 BF16 : `108.27 it/s` (`×1.78`), `svl=4.141`, `cstep=2.478`, `v_min=-199.818`, `v_mean=-91.65`, `ha_mse=0.463`, eval **`20%`** (`0/0/90/0/10`)
- **HSVL (`@50k` sur `0–81k` L4 / `0–55.5k` A100)** :
  - L4 FP32 : `68.62 it/s`, `loss=2.984`, `v_mean=-74.57`, **`v_min=-127.340530`**
  - A100 BF16 : `125.21 it/s` (`×1.82`), `loss=2.927`, `v_mean=-74.45`, **`v_min=-127.340508`**

### D. Labyrinthes 2D continus antérieurs (`n=3` graines, état `(x,y,vx,vy)`, AWR `β=3`, `robotique.pdf`)

| Env 2D | HIQL | HSVL | C-HSVL Mean | C-HSVL Exp. (`0.75`) |
| :--- | :---: | :---: | :---: | :---: |
| 2D Large-Stitch ($9\times 12$, `1500×30` pas, `0%` direct) | `69 ± 20` | `27 ± 19` | `57 ± 7` | **`74 ± 8`** |
| 2D Giant-Navigate (`150–350` pas) | `46 ± 10` | **`53 ± 9`** | `51 ± 28` | `50 ± 15` |

- **Observation 2D vs 3D** : Exp. > Mean en 2D déterministe (`74` vs `57`), inverse en 3D bruité (`56.4` vs `67.2`, malgré meilleur départ `49.6%` vs `35.6%` @ `250k` et `T1=62%`, `T3=96%`). Hypothèse : légère surestimation optimiste d'Expectile amplifiée par AWR $\exp(\beta\Delta V)$ sur dynamique stochastique 3D ; `n=1` en 3D (~`±5%` bruit) nécessite multi-graines.
- **Giant-Stitch** : fait prouvé = critique stable (`svl=1.549`, `cstep=1.677`, `v_min=-200`, `v_mean=-95.36`) ; hypothèse probable du `0%` = atténuation $\gamma=0.995 \implies 0.995^{1000} \approx 0.0067$ (vs $\gamma=0.999 \implies 0.999^{1000} \approx 0.368$) + erreur multi-segments / limite AWR.

---

## 6. Figures déjà générées (`report/figures/` & `figures/`)

1. `fig1_ogbench_3d_antmaze.pdf` — Rendus MuJoCo 3D : Ant (8 DDL), Humanoid (21 DDL), AntMaze-Large (`48×36` m), AntMaze-Giant (`64×48` m).
2. `fig2_navigate_vs_stitch_trajectories.pdf` — Vraies trajectoires Large-Navigate (`1000` pas) vs Large-Stitch (`200` pas) + fraction d'épisodes.
3. `fig3_stitch_results.pdf` — Courbes `250k–1M` & scores T1–T5 sur Large-Stitch (`30.8%` HSVL, `67.2%` Mean, `56.4%` Exp., baselines 4 graines).
4. `fig4_mechanism_diagnostics.pdf` — Plancher `-127.34` vs `-200` (trou FUSE blanc), pertes lissées MA-15, parité FP32/BF16.
5. `fig5_navigate_and_giant.pdf` — Non-régression Large-Navigate (`92.4%`, `93.2%`) & bilan comparatif @ `1M`.
6. *(Hors rapport actuel : `fig6_giant_and_value_diagnostics.pdf`.)*

---

## 7. Déclaration LLM & Limites

- **Limites** : budget Colab Pro épuisé (`>15h` A100/L4, 1 graine 3D, pas encore de multi-graines `n=4`, ni Giant-Stitch `γ=0.999`, ni Humanoid-Stitch) ; méthode limitée aux récompenses rares `-1` et à la censure non informative $T \perp C$ (violée sur chute robot $\implies$ perspectives : risques concurrents $h_{\mathrm{goal}} / h_{\mathrm{fail}}$ et contrôle $\mathrm{CVaR}_{90\%}(T)$ depuis $S_\theta(t)$).
- **Usage LLM à déclarer** : **Gemini** via **Antigravity** pour (1) prise en main JAX/Flax/Hydra et débogage C-HSVL sans toucher à `official-hsvl/`, (2) journalisation atomique Drive remplaçant W&B + reprise `resume_from` + alertes/emails de suivi et coupures sur `>15h` Colab, (3) plan/clarté rédactionnelle et scripts Matplotlib/MuJoCo. **Vérifications** : tests unitaires analytiques (`3.14e-8`, `1.500/0.500`, reprise checkpoint), essais parité FP32/BF16, vérification `0 NaN` sur tous logs, relecture humaine de toutes équations/tables/figures/pages.
