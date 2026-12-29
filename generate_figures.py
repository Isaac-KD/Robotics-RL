from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import mujoco
import numpy as np
import ogbench

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RENDERS = FIGURES / "renders"

FIGURES.mkdir(parents=True, exist_ok=True)
RENDERS.mkdir(parents=True, exist_ok=True)

# Publication styling
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "legend.fontsize": 9.2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
    }
)

# Colorblind-safe palette
C_HSVL = "#3B5B92"   # steel blue
C_MEAN = "#009E73"   # emerald / teal
C_EXP = "#D95F02"    # burnt orange
C_HIQL = "#555555"   # charcoal
C_LIGHT_GRAY = "#888888"


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = FIGURES / f"{name}.pdf"
    png_path = FIGURES / f"{name}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path.name} & {png_path.name}")


def load_metrics(rel_path: str) -> tuple[list[dict], list[dict]]:
    p = RESULTS / rel_path / "metrics.jsonl"
    train, evals = [], []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("type") == "eval":
                evals.append(r)
            else:
                train.append(r)
    return train, evals


def series(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for r in rows:
        if key in r and r[key] is not None:
            xs.append(float(r["step"]))
            ys.append(float(r[key]))
    return np.asarray(xs), np.asarray(ys)


def rolling_mean(y: np.ndarray, window: int = 15) -> np.ndarray:
    if len(y) < window or window <= 1:
        return y.copy()
    kernel = np.ones(window) / window
    pad_l = window // 2
    pad_r = window - 1 - pad_l
    yp = np.pad(y, (pad_l, pad_r), mode="edge")
    return np.convolve(yp, kernel, mode="valid")


def trim_uniform_border(img: np.ndarray, pad: int = 16, tol: float = 10.0) -> np.ndarray:
    """Trim uniform sky/background margins around a rendered maze."""
    corners = np.concatenate(
        [
            img[:8, :8].reshape(-1, 3),
            img[:8, -8:].reshape(-1, 3),
            img[-8:, :8].reshape(-1, 3),
            img[-8:, -8:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(img.astype(np.float32) - bg[None, None, :], axis=-1)
    mask = dist > tol
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return img
    r0 = max(0, int(rows[0]) - pad)
    r1 = min(img.shape[0], int(rows[-1]) + 1 + pad)
    c0 = max(0, int(cols[0]) - pad)
    c1 = min(img.shape[1], int(cols[-1]) + 1 + pad)
    return img[r0:r1, c0:c1]


def render_scene(model, data, lookat, distance, azimuth, elevation, width, height) -> np.ndarray:
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=cam)
        img = renderer.render().copy()
    finally:
        renderer.close()
    return img


def make_fig1_ogbench_3d() -> None:
    print("Rendering Figure 1 (3D OGBench MuJoCo)...")
    env_l = ogbench.make_env_and_datasets("antmaze-large-stitch-v0", env_only=True)
    env_l.reset(options=dict(task_id=1, render_goal=True))
    ul = env_l.unwrapped

    # 1a: Overview of antmaze-large (Task 1: Ant at (0,0), green goal at (36,24))
    # azimuth=90 places camera on -y side looking +y so (0,0) is bottom-left & (36,24) top-right, matching Fig. 2
    img_large = render_scene(
        ul.model,
        ul.data,
        lookat=[18.0, 12.2, 0.4],
        distance=45.0,
        azimuth=90.0,
        elevation=-63.0,
        width=1400,
        height=1050,
    )
    img_large = trim_uniform_border(img_large, pad=14, tol=30.0)

    # 1b: Close-up of 8-DoF Ant in open corridor intersection (ij=(3,4) -> xy=(12,8))
    ul.data.qpos[0] = 12.0
    ul.data.qpos[1] = 8.0
    ul.data.qpos[2] = 0.78
    ul.data.qvel[:] = 0.0
    mujoco.mj_forward(ul.model, ul.data)
    for _ in range(8):
        mujoco.mj_step(ul.model, ul.data)
    ant_pos = ul.data.qpos[:3].copy()
    # azimuth=90 places camera at (12, 8 - d*cos(26°), ...) in open corridor ij=(2,4) with zero occlusion
    img_ant = render_scene(
        ul.model,
        ul.data,
        lookat=[ant_pos[0], ant_pos[1], 0.50],
        distance=3.8,
        azimuth=90.0,
        elevation=-26.0,
        width=1200,
        height=900,
    )
    env_l.close()

    # 1c: Close-up of 21-DoF Humanoid in open corridor intersection (ij=(3,4) -> xy=(12,8))
    env_h = ogbench.make_env_and_datasets("humanoidmaze-large-stitch-v0", env_only=True)
    env_h.reset(options=dict(task_id=1, render_goal=True))
    uh = env_h.unwrapped
    uh.data.qpos[:] = uh.init_qpos
    uh.data.qpos[0] = 12.0
    uh.data.qpos[1] = 8.0
    uh.data.qpos[2] = 1.40
    # Humanoid forward is +x; azimuth=90 places camera on -y side looking +y.
    # Yaw -65 deg around z faces the humanoid 3/4 toward the camera.
    theta = np.deg2rad(-65.0)
    uh.data.qpos[3:7] = [np.cos(theta / 2.0), 0.0, 0.0, np.sin(theta / 2.0)]
    uh.data.qvel[:] = 0.0
    mujoco.mj_forward(uh.model, uh.data)
    # Ground the feet precisely onto the floor (z = 0)
    foot_ids = [
        i
        for i in range(uh.model.ngeom)
        if "foot" in (uh.model.geom(i).name or "")
    ]
    if foot_ids:
        min_z = min(
            float(uh.data.geom_xpos[i, 2] - uh.model.geom_size[i, 0])
            for i in foot_ids
        )
        uh.data.qpos[2] -= min_z
        mujoco.mj_forward(uh.model, uh.data)
    img_humanoid = render_scene(
        uh.model,
        uh.data,
        lookat=[12.0, 8.0, 0.80],
        distance=3.9,
        azimuth=90.0,
        elevation=-26.0,
        width=1200,
        height=900,
    )
    env_h.close()

    # 1d: Overview of antmaze-giant (Task 1: Ant at (0,0), goal at (52,36))
    env_g = ogbench.make_env_and_datasets("antmaze-giant-stitch-v0", env_only=True)
    env_g.reset(options=dict(task_id=1, render_goal=True))
    ug = env_g.unwrapped
    img_giant = render_scene(
        ug.model,
        ug.data,
        lookat=[26.0, 18.2, 0.4],
        distance=60.5,
        azimuth=90.0,
        elevation=-63.0,
        width=1400,
        height=1050,
    )
    img_giant = trim_uniform_border(img_giant, pad=14, tol=30.0)
    env_g.close()

    # Save standalone HD renders
    plt.imsave(RENDERS / "render_ant_closeup.png", img_ant)
    plt.imsave(RENDERS / "render_humanoid_closeup.png", img_humanoid)
    plt.imsave(RENDERS / "render_antmaze_large_3d.png", img_large)
    plt.imsave(RENDERS / "render_antmaze_giant_3d.png", img_giant)

    # Compose 2x2 figure
    fig = plt.figure(figsize=(12.4, 8.6))
    gs = GridSpec(2, 2, wspace=0.08, hspace=0.18)
    panels = [
        (img_ant, "(a) 8-DoF Ant Robot (Close-Up)\n29-D state · 8-D torque action"),
        (img_humanoid, "(b) 21-DoF Humanoid Robot (Close-Up)\n69-D state · 21-D torque action"),
        (img_large, "(c) antmaze-large (9×12 grid)\n48×36 m · T1 start (0,0) → goal (36,24)"),
        (img_giant, "(d) antmaze-giant (12×16 grid)\n64×48 m · T1 start (0,0) → goal (52,36)"),
    ]
    for i, (img, title) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.8)

    fig.suptitle(
        "OGBench 3D MuJoCo Locomotion-Maze Environments",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    save_fig(fig, "fig1_ogbench_3d_antmaze")


def extract_episodes(dataset: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valids = np.asarray(dataset["valids"])
    ends = np.nonzero(valids == 0)[0]
    if len(ends) == 0 or ends[-1] != len(valids) - 1:
        ends = np.append(ends, len(valids) - 1)
    starts = np.concatenate([[0], ends[:-1] + 1])
    lengths = ends - starts
    return starts, ends, lengths


def draw_maze(ax: plt.Axes, maze_map: np.ndarray, unit: float = 4.0, offset_x: float = 4.0, offset_y: float = 4.0) -> None:
    h, w = maze_map.shape
    ax.set_facecolor("#F5F6FA")
    for i in range(h):
        for j in range(w):
            if maze_map[i, j] == 1:
                rect = patches.Rectangle(
                    (j * unit - offset_x - unit / 2, i * unit - offset_y - unit / 2),
                    unit,
                    unit,
                    facecolor="#2F3640",
                    edgecolor="#232830",
                    linewidth=0.35,
                    zorder=2,
                )
                ax.add_patch(rect)
    ax.set_xlim(-offset_x - unit / 2, (w - 1) * unit - offset_x + unit / 2)
    ax.set_ylim(-offset_y - unit / 2, (h - 1) * unit - offset_y + unit / 2)
    ax.set_aspect("equal")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#2F3640")
        sp.set_linewidth(0.8)


def make_fig2_trajectories() -> None:
    print("Loading real OGBench datasets for Figure 2 (navigate vs stitch)...")
    env_nav, nav_ds, _ = ogbench.make_env_and_datasets("antmaze-large-navigate-v0", compact_dataset=True)
    env_st, st_ds, _ = ogbench.make_env_and_datasets("antmaze-large-stitch-v0", compact_dataset=True)
    u = env_st.unwrapped
    maze_map = np.array(u.maze_map)
    task_infos = list(u.task_infos)
    env_nav.close()
    env_st.close()

    nav_xy = np.asarray(nav_ds["observations"][:, :2])
    st_xy = np.asarray(st_ds["observations"][:, :2])
    nav_starts, nav_ends, nav_lens = extract_episodes(nav_ds)
    st_starts, st_ends, st_lens = extract_episodes(st_ds)

    print(
        f"navigate episodes: n={len(nav_lens)}, min={nav_lens.min()}, "
        f"median={np.median(nav_lens):.1f}, mean={nav_lens.mean():.1f}, max={nav_lens.max()}"
    )
    print(
        f"stitch   episodes: n={len(st_lens)}, min={st_lens.min()}, "
        f"median={np.median(st_lens):.1f}, mean={st_lens.mean():.1f}, max={st_lens.max()}"
    )

    gamma = 0.995
    v_ceil_stitch = -(1.0 - gamma ** float(st_lens.max())) / (1.0 - gamma)
    print(f"Analytical SVL ceiling from stitch max len {st_lens.max()}: {v_ceil_stitch:.4f}")

    # Verify wall bounds cleanly
    rng = np.random.default_rng(42)

    fig = plt.figure(figsize=(11.8, 4.9))
    gs = GridSpec(1, 2, wspace=0.18)

    # Panel (a): navigate-v0
    ax_nav = fig.add_subplot(gs[0])
    draw_maze(ax_nav, maze_map)
    # Thin background trajectories covering the maze
    bg_nav_idx = rng.choice(len(nav_starts), size=min(18, len(nav_starts)), replace=False)
    for k in bg_nav_idx:
        seg = nav_xy[nav_starts[k] : nav_ends[k] + 1]
        ax_nav.plot(seg[:, 0], seg[:, 1], color="#6C85A8", alpha=0.25, lw=0.9, zorder=3)

    # Pick 3 diverse long trajectories (large bounding-box span)
    spans = np.array(
        [
            np.linalg.norm(
                nav_xy[s : e + 1].max(axis=0) - nav_xy[s : e + 1].min(axis=0)
            )
            for s, e in zip(nav_starts, nav_ends)
        ]
    )
    top_pool = np.argsort(spans)[-60:]
    chosen_nav = []
    for idx in reversed(top_pool):
        end_pt = nav_xy[nav_ends[idx]]
        if all(np.linalg.norm(end_pt - nav_xy[nav_ends[c]]) > 12.0 for c in chosen_nav):
            chosen_nav.append(idx)
        if len(chosen_nav) == 3:
            break
    hl_colors = ["#1D6FA5", "#009E73", "#8B4AA8"]
    for c_idx, k in enumerate(chosen_nav):
        seg = nav_xy[nav_starts[k] : nav_ends[k] + 1]
        ax_nav.plot(
            seg[:, 0],
            seg[:, 1],
            color=hl_colors[c_idx],
            lw=2.0,
            alpha=0.92,
            zorder=4,
            label=f"Traj {c_idx + 1} ({nav_lens[k]} steps)",
        )
        ax_nav.scatter(seg[0, 0], seg[0, 1], s=28, color=hl_colors[c_idx], edgecolor="white", lw=0.7, zorder=5)
        ax_nav.scatter(seg[-1, 0], seg[-1, 1], s=36, marker="^", color=hl_colors[c_idx], edgecolor="white", lw=0.6, zorder=5)

    # Task 1 start & goal
    t1 = task_infos[0]
    ax_nav.scatter(*t1["init_xy"], s=110, marker="s", color="#222222", edgecolor="white", lw=1.2, zorder=6)
    ax_nav.scatter(*t1["goal_xy"], s=160, marker="*", color="#F0B400", edgecolor="#222222", lw=0.8, zorder=6)
    ax_nav.text(t1["init_xy"][0] + 1.0, t1["init_xy"][1] + 1.0, "S1", fontsize=8.5, fontweight="bold", color="#111111", zorder=7)
    ax_nav.text(t1["goal_xy"][0] - 3.6, t1["goal_xy"][1] + 0.9, "G1", fontsize=8.5, fontweight="bold", color="#111111", zorder=7)
    ax_nav.set_title("(a) antmaze-large-navigate-v0\nLong continuous trajectories (~1000 steps)")
    ax_nav.set_xlabel("x (m)")
    ax_nav.set_ylabel("y (m)")
    ax_nav.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.2)

    # Panel (b): stitch-v0
    ax_st = fig.add_subplot(gs[1])
    draw_maze(ax_st, maze_map)
    # Stratified spatial sampling so short segments cover the whole maze cleanly
    n_plot = 55
    cand_indices = rng.permutation(len(st_starts))
    picked = []
    centers = []
    for k in cand_indices:
        seg = st_xy[st_starts[k] : st_ends[k] + 1]
        mid = seg.mean(axis=0)
        if len(picked) < 35 and any(np.linalg.norm(mid - c) < 4.5 for c in centers):
            continue
        picked.append(k)
        centers.append(mid)
        if len(picked) >= n_plot:
            break
    if len(picked) < n_plot:
        for k in cand_indices:
            if k not in picked:
                picked.append(k)
            if len(picked) >= n_plot:
                break

    cmap = mpl.colormaps["tab20"]
    for i, k in enumerate(picked):
        seg = st_xy[st_starts[k] : st_ends[k] + 1]
        col = cmap(i % 20)
        ax_st.plot(seg[:, 0], seg[:, 1], color=col, lw=1.45, alpha=0.82, zorder=3)
        ax_st.scatter(seg[0, 0], seg[0, 1], s=14, color=col, edgecolor="white", lw=0.35, zorder=4)

    # Overlay T1–T5 goals subtly and highlight T1 start/goal strongly
    for t in task_infos[1:]:
        ax_st.scatter(*t["goal_xy"], s=48, marker="*", color="#FFD700", edgecolor="#444444", lw=0.5, alpha=0.75, zorder=5)
    ax_st.scatter(*t1["init_xy"], s=110, marker="s", color="#222222", edgecolor="white", lw=1.2, zorder=6, label="T1 start (S1)")
    ax_st.scatter(*t1["goal_xy"], s=160, marker="*", color="#F0B400", edgecolor="#222222", lw=0.8, zorder=6, label="T1 goal (G1)")
    ax_st.text(t1["init_xy"][0] + 1.0, t1["init_xy"][1] + 1.0, "S1", fontsize=8.5, fontweight="bold", color="#111111", zorder=7)
    ax_st.text(t1["goal_xy"][0] - 3.6, t1["goal_xy"][1] + 0.9, "G1", fontsize=8.5, fontweight="bold", color="#111111", zorder=7)
    ax_st.set_title(f"(b) antmaze-large-stitch-v0\n55 sampled local segments (max {st_lens.max()} steps)")
    ax_st.set_xlabel("x (m)")
    ax_st.set_ylabel("y (m)")
    ax_st.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.2)

    fig.suptitle(
        "Real OGBench Dataset Structure: Continuous Navigation vs. Fragmented Stitching",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, "fig2_navigate_vs_stitch_trajectories")


def make_fig3_stitch_results() -> None:
    print("Generating Figure 3 (antmaze-large-stitch-v0 results)...")
    _, ev_hsvl = load_metrics("antmaze-large-stitch-v0/hsvl_s42")
    _, ev_mean = load_metrics("antmaze-large-stitch-v0/mean_s42")
    _, ev_exp = load_metrics("antmaze-large-stitch-v0/exp_s42")

    steps_m = np.array([e["step"] / 1e3 for e in ev_mean])
    ov_m = np.array([e["evaluation/overall_success"] * 100 for e in ev_mean])
    steps_e = np.array([e["step"] / 1e3 for e in ev_exp])
    ov_e = np.array([e["evaluation/overall_success"] * 100 for e in ev_exp])
    hsvl_1m = ev_hsvl[-1]["evaluation/overall_success"] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # (a) Learning curve
    ax1.axhline(67.0, color=C_HIQL, ls="--", lw=1.4, label="HIQL (paper, 4 seeds): 67.0%")
    ax1.axhline(31.0, color=C_HSVL, ls="--", lw=1.4, alpha=0.85, label="HSVL (paper, 4 seeds): 31.0%")
    ax1.plot(steps_m, ov_m, "-o", color=C_MEAN, lw=2.4, ms=7.2, label=r"C-HSVL Mean ($\tau_{\mathrm{exp}}=0.5$, s42)", zorder=4)
    ax1.plot(steps_e, ov_e, "-s", color=C_EXP, lw=2.2, ms=6.8, label=r"C-HSVL Exp. ($\tau_{\mathrm{exp}}=0.75$, s42)", zorder=4)
    ax1.scatter([1000], [hsvl_1m], s=145, marker="D", color=C_HSVL, edgecolor="white", lw=1.2, zorder=6, label=f"HSVL (repro, s42): {hsvl_1m:.1f}%")
    ax1.annotate(
        f"{hsvl_1m:.1f}%",
        (1000, hsvl_1m),
        xytext=(-6, -16),
        textcoords="offset points",
        ha="center",
        fontsize=8.4,
        color=C_HSVL,
        fontweight="bold",
    )

    for x, y in zip(steps_m, ov_m):
        dy = -16 if x in (250, 500, 750) else 10
        ax1.annotate(f"{y:.1f}%", (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.3, color="#006B4E", fontweight="bold")
    for x, y in zip(steps_e, ov_e):
        dy = 10 if x in (250, 500, 750) else -16
        ax1.annotate(f"{y:.1f}%", (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.3, color="#A84600", fontweight="bold")

    ax1.annotate(
        "+36.4 pts\nvs. HSVL",
        xy=(1000, 67.2),
        xytext=(815, 76.5),
        fontsize=8.6,
        fontweight="bold",
        color="#006B4E",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_MEAN, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F7F2", ec=C_MEAN, lw=0.8),
    )

    ax1.set_title("(a) Overall Success Rate vs. Gradient Steps")
    ax1.set_xlabel("Gradient steps (×1,000)")
    ax1.set_ylabel("Success rate (%) [50 eps × 5 tasks]")
    ax1.set_xticks([250, 500, 750, 1000])
    ax1.set_xticklabels(["250k", "500k", "750k", "1M"])
    ax1.set_xlim(190, 1080)
    ax1.set_ylim(20, 86)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=7.8)

    # (b) Per-task grouped bars at 1M
    labels = ["T1", "T2", "T3", "T4", "T5", "Overall"]
    t_hsvl = [ev_hsvl[-1][f"evaluation/task{i}_success"] * 100 for i in range(1, 6)] + [hsvl_1m]
    t_mean = [ev_mean[-1][f"evaluation/task{i}_success"] * 100 for i in range(1, 6)] + [ev_mean[-1]["evaluation/overall_success"] * 100]
    t_exp = [ev_exp[-1][f"evaluation/task{i}_success"] * 100 for i in range(1, 6)] + [ev_exp[-1]["evaluation/overall_success"] * 100]

    x = np.arange(len(labels))
    w = 0.255
    b1 = ax2.bar(x - w, t_hsvl, w, color=C_HSVL, edgecolor="white", lw=0.5, label="HSVL (repro, s42)")
    b2 = ax2.bar(x, t_mean, w, color=C_MEAN, edgecolor="white", lw=0.5, label=r"C-HSVL Mean ($\tau_{\mathrm{exp}}=0.5$)")
    b3 = ax2.bar(x + w, t_exp, w, color=C_EXP, edgecolor="white", lw=0.5, label=r"C-HSVL Exp. ($\tau_{\mathrm{exp}}=0.75$)")

    for idx, bars in enumerate([b1, b2, b3]):
        for j, bar in enumerate(bars):
            val = bar.get_height()
            txt = f"{val:.1f}" if j == 5 else f"{val:.0f}"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.4,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.3 if j == 5 else 7.7,
                fontweight="bold" if j == 5 else "normal",
                color="#222222",
            )

    ax2.axvline(4.5, color="#AAAAAA", ls=":", lw=1.0)
    ax2.set_title("(b) Per-Task Success Rate at 1M Steps")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Success rate (%)")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.6)

    fig.suptitle(
        "antmaze-large-stitch-v0: c-step Survival Bootstrapping Unlocks Multi-Segment Stitching (bfloat16, seed=42)",
        fontsize=12.8,
        fontweight="bold",
        y=1.03,
    )
    save_fig(fig, "fig3_stitch_results")


def _split_hsvl_gap(x: np.ndarray, y: np.ndarray):
    mask1 = x <= 250_000
    mask2 = x >= 750_000
    return (x[mask1], y[mask1]), (x[mask2], y[mask2])


def make_fig4_mechanism_diagnostics() -> None:
    print("Generating Figure 4 (mechanism diagnostics)...")
    tr_hsvl, _ = load_metrics("antmaze-large-stitch-v0/hsvl_s42")
    tr_mean, _ = load_metrics("antmaze-large-stitch-v0/mean_s42")
    tr_exp, _ = load_metrics("antmaze-large-stitch-v0/exp_s42")

    tr_s_fp32, ev_s_fp32 = load_metrics("validation_fp32_vs_bf16/exp_smoke_l4_fp32")
    tr_s_bf16, ev_s_bf16 = load_metrics("validation_fp32_vs_bf16/exp_smoke_a100_bf16")
    tr_h_fp32, _ = load_metrics("validation_fp32_vs_bf16/hsvl_l4_fp32_partial")
    tr_h_bf16, _ = load_metrics("validation_fp32_vs_bf16/hsvl_a100_bf16_partial")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.75), gridspec_kw={"wspace": 0.27})

    # (a) v_min ceiling unlocking
    xh, yh = series(tr_hsvl, "training/value/v_min")
    xm, ym = series(tr_mean, "training/value/v_min")
    xe, ye = series(tr_exp, "training/value/v_min")
    (xh1, yh1), (xh2, yh2) = _split_hsvl_gap(xh, yh)

    ax1.axhline(-127.3405, color="#8C2E00", ls="--", lw=1.2, alpha=0.8, label="SVL floor: −127.34 (bin 202)")
    ax1.axhline(-200.0, color="#444444", ls=":", lw=1.2, alpha=0.85, label="Geom. floor: −1/(1−γ) = −200")
    ax1.plot(xh1 / 1e3, yh1, color=C_HSVL, lw=2.0, label="HSVL (repro)")
    ax1.plot(xh2 / 1e3, yh2, color=C_HSVL, lw=2.0)
    ax1.axvspan(250, 750, color="#D8E0EE", alpha=0.22, zorder=0)
    ax1.plot([xh1[-1] / 1e3, xh2[0] / 1e3], [yh1[-1], yh2[0]], color=C_HSVL, ls=":", lw=1.1, alpha=0.7)
    ax1.text(500, -114.5, "FUSE log gap\n(250k–750k)", ha="center", va="bottom", fontsize=7.6, color="#3B5B92", style="italic")

    ax1.plot(xm / 1e3, ym, color=C_MEAN, lw=1.6, alpha=0.92, label=r"C-HSVL Mean ($\tau_{\mathrm{exp}}=0.5$)")
    ax1.plot(xe / 1e3, ye, color=C_EXP, lw=1.4, alpha=0.88, label=r"C-HSVL Exp. ($\tau_{\mathrm{exp}}=0.75$)")

    # Inset zoomed on 0..12k steps
    ax_in = ax1.inset_axes([0.39, 0.25, 0.56, 0.34])
    m_in_h = xh1 <= 12_000
    m_in_m = xm <= 12_000
    m_in_e = xe <= 12_000
    ax_in.axhline(-127.3405, color="#8C2E00", ls="--", lw=0.9)
    ax_in.axhline(-200.0, color="#444444", ls=":", lw=0.9)
    ax_in.plot(xh1[m_in_h] / 1e3, yh1[m_in_h], color=C_HSVL, lw=1.6)
    ax_in.plot(xm[m_in_m] / 1e3, ym[m_in_m], color=C_MEAN, lw=1.5)
    ax_in.plot(xe[m_in_e] / 1e3, ye[m_in_e], color=C_EXP, lw=1.5)
    ax_in.set_xlim(0, 12)
    ax_in.set_ylim(-208, -95)
    ax_in.set_xticks([0, 4, 8, 12])
    ax_in.set_yticks([-200, -127])
    ax_in.tick_params(labelsize=7.5)
    ax_in.set_title("Zoom: 0–12k steps", fontsize=7.8, fontweight="bold", pad=2)
    ax_in.set_facecolor("#FFFFFF")
    for sp in ax_in.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#AAAAAA")

    ax1.set_title("(a) Critic Value Floor ($v_{\\min}$)")
    ax1.set_xlabel("Gradient steps (×1,000)")
    ax1.set_ylabel("Minimum predicted value $v_{\\min}$")
    ax1.set_xticks([0, 250, 500, 750, 1000])
    ax1.set_xticklabels(["0", "250k", "500k", "750k", "1M"])
    ax1.set_ylim(-212, -96)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=2, fontsize=7.9)

    # (b) Loss stability (svl_loss & cstep_loss vs HSVL value_loss)
    xh, yhv = series(tr_hsvl, "training/value/value_loss")
    (xh1, yh1v), (xh2, yh2v) = _split_hsvl_gap(xh, yhv)
    xm, yms = series(tr_mean, "training/value/svl_loss")
    _, ymc = series(tr_mean, "training/value/cstep_loss")
    xe, yes = series(tr_exp, "training/value/svl_loss")
    _, yec = series(tr_exp, "training/value/cstep_loss")

    w = 15
    ax2.plot(xh1 / 1e3, yh1v, color=C_HSVL, alpha=0.14, lw=0.6)
    ax2.plot(xh2 / 1e3, yh2v, color=C_HSVL, alpha=0.14, lw=0.6)
    ax2.plot(xh1 / 1e3, rolling_mean(yh1v, w), color=C_HSVL, lw=2.0, label="HSVL value loss")
    ax2.plot(xh2 / 1e3, rolling_mean(yh2v, w), color=C_HSVL, lw=2.0)
    ax2.axvspan(250, 750, color="#D8E0EE", alpha=0.16, zorder=0)

    ax2.plot(xm / 1e3, yms, color=C_MEAN, alpha=0.12, lw=0.5)
    ax2.plot(xm / 1e3, rolling_mean(yms, w), color=C_MEAN, lw=1.9, label=r"Mean: $\mathcal{L}_{\mathrm{SVL}}$")
    ax2.plot(xm / 1e3, rolling_mean(ymc, w), color=C_MEAN, lw=1.6, ls="--", label=r"Mean: $\mathcal{L}_{c\mathrm{-step}}$")

    ax2.plot(xe / 1e3, rolling_mean(yes, w), color=C_EXP, lw=1.9, label=r"Exp.: $\mathcal{L}_{\mathrm{SVL}}$")
    ax2.plot(xe / 1e3, rolling_mean(yec, w), color=C_EXP, lw=1.6, ls="--", label=r"Exp.: $\mathcal{L}_{c\mathrm{-step}}$")

    ax2.set_title("(b) Value Loss Stability (MA-15)")
    ax2.set_xlabel("Gradient steps (×1,000)")
    ax2.set_ylabel("Loss (nats)")
    ax2.set_xticks([0, 250, 500, 750, 1000])
    ax2.set_xticklabels(["0", "250k", "500k", "750k", "1M"])
    ax2.set_ylim(1.0, 5.2)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=2, fontsize=7.9)

    # (c) Mixed-precision parity: BF16 (A100) vs FP32 (L4)
    xf_h, yf_h = series(tr_h_fp32, "training/value/value_loss")
    xb_h, yb_h = series(tr_h_bf16, "training/value/value_loss")
    xf_es, yf_es = series(tr_s_fp32, "training/value/svl_loss")
    xb_es, yb_es = series(tr_s_bf16, "training/value/svl_loss")
    xf_ec, yf_ec = series(tr_s_fp32, "training/value/cstep_loss")
    xb_ec, yb_ec = series(tr_s_bf16, "training/value/cstep_loss")

    ax3.plot(xf_h / 1e3, yf_h, color=C_HSVL, lw=1.9, label="HSVL — L4 FP32")
    ax3.plot(xb_h / 1e3, yb_h, color="#7FB3E8", lw=1.8, ls="--", label="HSVL — A100 BF16")
    ax3.plot(xf_es / 1e3, yf_es, color=C_MEAN, lw=1.9, label=r"C-HSVL $\mathcal{L}_{\mathrm{SVL}}$ — L4 FP32")
    ax3.plot(xb_es / 1e3, yb_es, color="#66D9B8", lw=1.8, ls="--", label=r"C-HSVL $\mathcal{L}_{\mathrm{SVL}}$ — A100 BF16")
    ax3.plot(xf_ec / 1e3, yf_ec, color=C_EXP, lw=1.9, label=r"C-HSVL $\mathcal{L}_{c\mathrm{-step}}$ — L4 FP32")
    ax3.plot(xb_ec / 1e3, yb_ec, color="#F4A261", lw=1.8, ls="--", label=r"C-HSVL $\mathcal{L}_{c\mathrm{-step}}$ — A100 BF16")

    eval_fp32 = ev_s_fp32[-1]["evaluation/overall_success"] * 100
    eval_bf16 = ev_s_bf16[-1]["evaluation/overall_success"] * 100
    ax3.text(
        0.97,
        0.95,
        f"Exp 20k eval: {eval_fp32:.0f}% (FP32) vs {eval_bf16:.0f}% (BF16)\n"
        f"HSVL 50k loss: {yf_h[xf_h == 50000][0]:.2f} vs {yb_h[xb_h == 50000][0]:.2f}\n"
        f"HSVL $v_{{\\min}}$: −127.3405 (exact match)",
        transform=ax3.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FC", ec="#BBBBBB", lw=0.8),
    )

    ax3.set_title("(c) Precision Parity: BF16 vs. FP32")
    ax3.set_xlabel("Gradient steps (×1,000)")
    ax3.set_ylabel("Loss (nats)")
    ax3.set_xlim(0, 82)
    ax3.set_ylim(1.8, 6.6)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=2, fontsize=7.6)

    fig.suptitle(
        "Mechanistic Diagnostics on antmaze-large-stitch-v0: Value Range, Stability, and BF16 Parity",
        fontsize=12.8,
        fontweight="bold",
        y=1.03,
    )
    save_fig(fig, "fig4_mechanism_diagnostics")


def make_fig5_navigate_and_summary() -> None:
    print("Generating Figure 5 (navigate non-regression & cross-env summary)...")
    _, ev_nm = load_metrics("antmaze-large-navigate-v0/mean_s42")
    _, ev_ne = load_metrics("antmaze-large-navigate-v0/exp_s42")
    _, ev_lm = load_metrics("antmaze-large-stitch-v0/mean_s42")
    _, ev_le = load_metrics("antmaze-large-stitch-v0/exp_s42")
    _, ev_lh = load_metrics("antmaze-large-stitch-v0/hsvl_s42")
    _, ev_gm = load_metrics("antmaze-giant-stitch-v0/mean_s42")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.75), gridspec_kw={"width_ratios": [0.95, 1.25]})

    # (a) navigate learning curves
    sm = np.array([e["step"] / 1e3 for e in ev_nm])
    ym = np.array([e["evaluation/overall_success"] * 100 for e in ev_nm])
    se = np.array([e["step"] / 1e3 for e in ev_ne])
    ye = np.array([e["evaluation/overall_success"] * 100 for e in ev_ne])

    ax1.axhline(92.0, color=C_HSVL, ls="--", lw=1.4, label="HSVL (paper, 4 seeds): 92.0%")
    ax1.axhline(91.0, color=C_HIQL, ls="--", lw=1.4, label="HIQL (paper, 4 seeds): 91.0%")
    ax1.plot(sm, ym, "-o", color=C_MEAN, lw=2.3, ms=7.0, label=r"C-HSVL Mean ($\tau_{\mathrm{exp}}=0.5$, s42)")
    ax1.plot(se, ye, "-s", color=C_EXP, lw=2.2, ms=6.6, label=r"C-HSVL Exp. ($\tau_{\mathrm{exp}}=0.75$, s42)")

    for x, y in zip(sm, ym):
        dy = -14 if x in (250, 750, 1000) else 9
        ax1.annotate(f"{y:.1f}%", (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.1, color="#006B4E", fontweight="bold")
    for x, y in zip(se, ye):
        dy = 9 if x in (250, 750, 1000) else -14
        ax1.annotate(f"{y:.1f}%", (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.1, color="#A84600", fontweight="bold")

    ax1.set_title("(a) antmaze-large-navigate-v0 Non-Regression")
    ax1.set_xlabel("Gradient steps (×1,000)")
    ax1.set_ylabel("Success rate (%) [50 eps × 5 tasks]")
    ax1.set_xticks([250, 500, 750, 1000])
    ax1.set_xticklabels(["250k", "500k", "750k", "1M"])
    ax1.set_xlim(190, 1070)
    ax1.set_ylim(80, 100)
    ax1.legend(loc="lower right", fontsize=8.0)

    # (b) Cross-environment summary barplot at 1M steps
    envs = ["antmaze-large\nstitch", "antmaze-large\nnavigate", "antmaze-giant\nstitch"]
    hiql_p = [67.0, 91.0, 2.0]
    hsvl_p = [31.0, 92.0, 0.0]
    hsvl_r = [ev_lh[-1]["evaluation/overall_success"] * 100, np.nan, np.nan]
    mean_r = [
        ev_lm[-1]["evaluation/overall_success"] * 100,
        ev_nm[-1]["evaluation/overall_success"] * 100,
        ev_gm[-1]["evaluation/overall_success"] * 100,
    ]
    exp_r = [
        ev_le[-1]["evaluation/overall_success"] * 100,
        ev_ne[-1]["evaluation/overall_success"] * 100,
        np.nan,
    ]

    x = np.arange(len(envs))
    w = 0.165
    methods = [
        ("HIQL (paper, 4s)", hiql_p, "#777777", "//"),
        ("HSVL (paper, 4s)", hsvl_p, "#6C8EBF", "//"),
        ("HSVL (repro, s42)", hsvl_r, C_HSVL, ""),
        ("C-HSVL Mean (s42)", mean_r, C_MEAN, ""),
        ("C-HSVL Exp. (s42)", exp_r, C_EXP, ""),
    ]
    seen_labels = set()
    giant_mean_x = 2.0
    for i in range(len(envs)):
        present = [(lbl, vals[i], col, hatch) for (lbl, vals, col, hatch) in methods if not np.isnan(vals[i])]
        n_b = len(present)
        offs = (np.arange(n_b) - (n_b - 1) / 2.0) * w
        for (lbl, v, col, hatch), off in zip(present, offs):
            bar_x = x[i] + off
            if i == 2 and "Mean" in lbl:
                giant_mean_x = bar_x
            ax2.bar(
                bar_x,
                v,
                w,
                color=col,
                edgecolor="white",
                lw=0.6,
                hatch=hatch,
                label=lbl if lbl not in seen_labels else None,
            )
            seen_labels.add(lbl)
            ax2.text(
                bar_x,
                v + 1.5,
                f"{v:.1f}" if v % 1 != 0 else f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if "C-HSVL" in lbl else "normal",
                color="#222222",
            )

    ax2.annotate(
        "Peak 1.2% @ 750k\n(critic stable; γ=0.995)",
        xy=(giant_mean_x, 7.5),
        xytext=(2.0, 29),
        ha="center",
        fontsize=7.8,
        color="#444444",
        arrowprops=dict(arrowstyle="->", color="#777777", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="#F5F5F5", ec="#CCCCCC", lw=0.7),
    )

    ax2.set_title("(b) Cross-Environment Summary at 1M Steps")
    ax2.set_xticks(x)
    ax2.set_xticklabels(envs)
    ax2.set_ylabel("Overall success rate (%)")
    ax2.set_ylim(0, 118)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper center", fontsize=7.5, ncol=3)

    fig.suptitle(
        "Non-Regression on Navigation and Horizon Limit on Giant Maze",
        fontsize=12.8,
        fontweight="bold",
        y=1.03,
    )
    save_fig(fig, "fig5_navigate_and_giant")


def make_fig6_giant_diagnostics() -> None:
    print("Generating Figure 6 (giant-stitch critic convergence & discount attenuation)...")
    tr_g, ev_g = load_metrics("antmaze-giant-stitch-v0/mean_s42")
    x, v_min = series(tr_g, "training/value/v_min")
    _, v_mean = series(tr_g, "training/value/v_mean")
    _, v_max = series(tr_g, "training/value/v_max")
    _, svl_l = series(tr_g, "training/value/svl_loss")
    _, cstep_l = series(tr_g, "training/value/cstep_loss")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={"wspace": 0.27})

    # (a) Giant-stitch value range + losses on twin axis
    l1 = ax1.plot(x / 1e3, v_min, color=C_MEAN, lw=1.8, label="$v_{\\min}$ (→ −200.00)")
    l2 = ax1.plot(x / 1e3, v_mean, color="#2E8B57", lw=1.7, ls="-.", label="$v_{\\mathrm{mean}}$")
    l3 = ax1.plot(x / 1e3, v_max, color="#99C2A2", lw=1.5, ls=":", label="$v_{\\max}$ (≈ 0)")
    ax1.axhline(-200.0, color="#444444", ls=":", lw=0.9, alpha=0.6)
    ax1.set_xlabel("Gradient steps (×1,000)")
    ax1.set_ylabel("Predicted value $V(s, g)$", color="#1A5C45")
    ax1.tick_params(axis="y", labelcolor="#1A5C45")
    ax1.set_xticks([0, 250, 500, 750, 1000])
    ax1.set_xticklabels(["0", "250k", "500k", "750k", "1M"])
    ax1.set_ylim(-215, 12)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.grid(False)
    w = 15
    l4 = ax1r.plot(x / 1e3, rolling_mean(svl_l, w), color=C_HSVL, lw=1.9, label="svl_loss (→ 1.55)")
    l5 = ax1r.plot(x / 1e3, rolling_mean(cstep_l, w), color=C_EXP, lw=1.8, ls="--", label="cstep_loss (→ 1.68)")
    ax1r.set_ylabel("Critic loss (nats)", color="#3B5B92")
    ax1r.tick_params(axis="y", labelcolor="#3B5B92")
    ax1r.set_ylim(0.5, 6.0)

    lines = l1 + l2 + l3 + l4 + l5
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", bbox_to_anchor=(0.98, 0.34), fontsize=7.9)
    ax1.set_title("(a) giant-stitch Critic Training (Healthy Convergence)")

    # (b) Geometric discount attenuation 0.995^t vs 0.999^t
    t = np.linspace(0, 1200, 600)
    ax2.plot(t, 0.995 ** t, color=C_EXP, lw=2.4, label="γ = 0.995 (antmaze default)")
    ax2.plot(t, 0.999 ** t, color=C_MEAN, lw=2.1, ls="--", label="γ = 0.999 (used in paper on humanoid-giant)")
    ax2.axvspan(180, 420, color=C_HSVL, alpha=0.10, label="Approx. large-stitch horizon")
    ax2.axvspan(700, 1100, color=C_EXP, alpha=0.10, label="Approx. giant-stitch horizon")

    val_1000 = 0.995 ** 1000
    val_1000_hi = 0.999 ** 1000
    ax2.scatter([1000], [val_1000], s=60, color=C_EXP, zorder=5)
    ax2.scatter([1000], [val_1000_hi], s=60, color=C_MEAN, zorder=5)
    ax2.annotate(
        f"$0.995^{{1000}} = {val_1000:.4f}$",
        xy=(1000, val_1000),
        xytext=(770, 0.16),
        fontsize=8.6,
        fontweight="bold",
        color="#A84600",
        arrowprops=dict(arrowstyle="->", color=C_EXP, lw=1.2),
    )
    ax2.annotate(
        f"$0.999^{{1000}} = {val_1000_hi:.2f}$",
        xy=(1000, val_1000_hi),
        xytext=(840, 0.56),
        fontsize=8.6,
        fontweight="bold",
        color="#006B4E",
        arrowprops=dict(arrowstyle="->", color=C_MEAN, lw=1.2),
    )
    ax2.set_title("(b) Discount Signal Attenuation $\\gamma^t$")
    ax2.set_xlabel("Horizon $t$ (environment steps)")
    ax2.set_ylabel("Remaining signal $\\gamma^t$")
    ax2.set_xlim(0, 1200)
    ax2.set_ylim(-0.02, 1.03)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "Why antmaze-giant-stitch-v0 Stays at 0% (Peak 1.2% @ 750k): Discount Horizon Bottleneck",
        fontsize=12.8,
        fontweight="bold",
        y=1.03,
    )
    save_fig(fig, "fig6_giant_and_value_diagnostics")


def main() -> None:
    import sys

    if "--only-fig1" in sys.argv:
        make_fig1_ogbench_3d()
        print("\nFigure 1 regenerated successfully.")
        return

    make_fig1_ogbench_3d()
    make_fig2_trajectories()
    make_fig3_stitch_results()
    make_fig4_mechanism_diagnostics()
    make_fig5_navigate_and_summary()
    make_fig6_giant_diagnostics()
    print("\nAll figures generated successfully.")


if __name__ == "__main__":
    main()
