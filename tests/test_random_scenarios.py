"""
tests/test_random_scenarios.py
Random-scenario check for the three global planners: A*, RRT and RRT*.

For every trial a random start / goal pair is drawn (on a random map, or on your real SLAM map),
all three planners solve it, and each path is validated cell-by-cell. With --navigate the robot also
drives the planned path with DWA + Pure Pursuit while a random "unexpected obstacle" sits on it.

Usage (from the project root):
    python tests/test_random_scenarios.py                    # 20 random maps, planner comparison
    python tests/test_random_scenarios.py --trials 50 --seed 7
    python tests/test_random_scenarios.py --navigate         # also drive every path (slower) and draw the robot's driven path
    python tests/test_random_scenarios.py --map real         # your SLAM map (needs data/cost_map_cache.npz,
                                                             # saved by tests/test_autonomous_navigation.py)
    python tests/test_random_scenarios.py --no-plot          # no matplotlib window
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import argparse
import contextlib
import io
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import label, binary_dilation

from src.autonomous_navigator import AutonomousNavigator, AutonomousState
from src.rrt_planner import segment_is_free, path_length

RESOLUTION = 0.05
PLANNERS = ("astar", "rrt", "rrt_star")
LABELS = {"astar": "A*", "rrt": "RRT", "rrt_star": "RRT*"}
COLORS = {"astar": "black", "rrt": "tab:blue", "rrt_star": "tab:green"}
CACHE_FILE = os.path.join("data", "cost_map_cache.npz")

DWA_CONFIG = {
    'max_speed': 0.12, 'min_speed': 0.0, 'max_yawrate': 45.0, 'max_accel': 0.4,
    'max_deltayawrate': 60.0, 'v_resolution': 0.01, 'yaw_resolution': 5.0, 'dt': 0.1,
    'predict_time': 2.0, 'to_goal_cost_gain': 1.5, 'dist_cost_gain': 2.0,
    'obstacle_cost_gain': 0.2, 'speed_cost_gain': 0.2, 'robot_radius': 0.15,
    'obstacle_radius': 0.12, 'safety_margin': 0.05, 'progress_cost_gain': 5.0,
}
PP_CONFIG = {'lookahead_distance': 0.2, 'max_v': 0.1, 'max_w': 0.8, 'goal_tolerance': 0.1}


# ----------------------------------------------------------------------
# Maps
# ----------------------------------------------------------------------
def make_random_map(rng, height=45, width=65, inflate_cells=3):
    """Random rooms-and-obstacles map. 1 = occupied. Obstacles are inflated like the real cost map."""
    occ = np.zeros((height, width), dtype=bool)
    for _ in range(rng.integers(5, 10)):                      # random rectangles
        h, w = rng.integers(4, 14), rng.integers(4, 18)
        z, x = rng.integers(0, height - h), rng.integers(0, width - w)
        occ[z:z + h, x:x + w] = True
    zz, xx = np.mgrid[0:height, 0:width]
    for _ in range(rng.integers(3, 7)):                       # random discs
        cz, cx, r = rng.integers(0, height), rng.integers(0, width), rng.integers(3, 8)
        occ |= (zz - cz) ** 2 + (xx - cx) ** 2 <= r * r
    if inflate_cells > 0:
        d = np.mgrid[-inflate_cells:inflate_cells + 1, -inflate_cells:inflate_cells + 1]
        occ = binary_dilation(occ, structure=(d[0] ** 2 + d[1] ** 2 <= inflate_cells ** 2))
    return occ.astype(np.uint8)


def load_real_map():
    if not os.path.exists(CACHE_FILE):
        sys.exit(f"{CACHE_FILE} not found. Run tests/test_autonomous_navigation.py once first "
                 f"(it saves your SLAM cost map there), or use --map random.")
    data = np.load(CACHE_FILE)
    return data["cost_map"].astype(np.uint8), [float(v) for v in data["extents"]]


def random_start_goal(cost_map, rng, min_dist_cells):
    """Random start/goal inside the largest connected free region, at least min_dist_cells apart."""
    labeled, n = label(cost_map == 0, structure=np.ones((3, 3)))
    if n == 0:
        return None
    sizes = np.bincount(labeled.ravel())[1:]
    cells = np.argwhere(labeled == (1 + int(np.argmax(sizes))))[:, ::-1]   # (x, z)
    if len(cells) < 50:
        return None
    for _ in range(200):
        a, b = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
        if np.hypot(*(a - b)) >= min_dist_cells:
            return (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
    return None


# ----------------------------------------------------------------------
# Running one planner / one navigation
# ----------------------------------------------------------------------
def make_navigator(cost_map, extents, planner, seed):
    nav = AutonomousNavigator(RESOLUTION, DWA_CONFIG, PP_CONFIG, planner=planner, seed=seed)
    nav.cost_map = cost_map
    nav.map_extents = extents
    return nav


def to_metric(extents, cell):
    return [extents[0] + cell[0] * RESOLUTION, extents[2] + cell[1] * RESOLUTION]


def run_planner(cost_map, extents, planner, start, goal, seed):
    """Plan with ONE planner (no fallback, so real failures show up) and validate the path."""
    nav = make_navigator(cost_map, extents, planner, seed)
    nav.planner_fallback = False
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        path = nav._plan_on(cost_map, start, goal)
    secs = time.perf_counter() - t0
    if not path:
        return dict(ok=False, path=None, length_m=np.nan, secs=secs, nodes=0)
    pts = [np.asarray(p, float) for p in path]
    valid = (np.allclose(pts[0], start, atol=1e-6) and np.allclose(pts[-1], goal, atol=1e-6)
             and all(segment_is_free(cost_map, a, b, step=0.02, margin=0.0)
                     for a, b in zip(pts[:-1], pts[1:])))
    return dict(ok=valid, path=np.array(pts), length_m=path_length(pts) * RESOLUTION, secs=secs,
                nodes=nav.last_planner_stats.get("nodes", len(pts)))


def to_grid(extents, pts):
    """metric (x, z) points -> grid coordinates (so they can be drawn on the cost map image)."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    return np.column_stack([(pts[:, 0] - extents[0]) / RESOLUTION, (pts[:, 1] - extents[2]) / RESOLUTION])


def pick_shared_obstacle(cost_map, extents, start, goal, rng):
    """ONE unexpected obstacle per scenario (on the A* path, where a detour exists), so every planner
    is tested against the same obstacle. Returns an empty array if no such spot exists."""
    nav = make_navigator(cost_map, extents, "astar", 0)
    with contextlib.redirect_stdout(io.StringIO()):
        path = nav.plan_global_path(to_metric(extents, start), to_metric(extents, goal))
        idx = nav.find_bypassable_waypoint(path, rng=rng) if path else None
    return np.array([path[idx]]) if idx is not None else np.empty((0, 2))


def navigate(cost_map, extents, planner, start, goal, seed, rng, max_steps=2500, obstacle_xy=None):
    """Drive the planned path with DWA + Pure Pursuit; a random unexpected obstacle sits on it.
    Also returns everything needed to draw the run (planned path, detour, driven path, obstacle).
    obstacle_xy: optional fixed obstacle (metric x, z; an empty array = no obstacle) so that several
    planners can be compared against the SAME obstacle. None = pick a random bypassable spot."""
    nav = make_navigator(cost_map, extents, planner, seed)
    s, g = to_metric(extents, start), to_metric(extents, goal)
    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet):
        path = nav.plan_global_path(s, g)
        if path is None:
            return dict(reached=False, steps=0, obstacle=False, replans=0)
        planned = to_grid(extents, path)
        if obstacle_xy is not None:
            obstacle = np.asarray(obstacle_xy, dtype=float).reshape(-1, 2)
        else:
            idx = nav.find_bypassable_waypoint(path, rng=rng)  # random spot that CAN be bypassed
            obstacle = np.array([path[idx]]) if idx is not None else np.empty((0, 2))
        state = [s[0], s[1], 0.0, 0.0, 0.0]
        driven = [state[:2][:]]
        dt = DWA_CONFIG["dt"]
        reached = False
        for step in range(max_steps):
            v, w = nav.navigate_step(state, obstacle)
            if nav.state == AutonomousState.GOAL_REACHED:
                reached = True
                break
            th = state[2]
            if abs(w) < 1e-8:
                state[0] += v * np.cos(th) * dt
                state[1] += v * np.sin(th) * dt
            else:
                state[0] += v / w * (np.sin(th + w * dt) - np.sin(th))
                state[1] += v / w * (-np.cos(th + w * dt) + np.cos(th))
            state[2] = np.arctan2(np.sin(th + w * dt), np.cos(th + w * dt))
            state[3], state[4] = v, w
            driven.append(state[:2][:])
    return dict(
        reached=reached, steps=step, obstacle=len(obstacle) > 0, replans=nav.replan_count,
        planned=planned,
        detour=to_grid(extents, nav.global_path_metric) if nav.replan_count > 0 else None,
        driven=to_grid(extents, driven),
        obstacle_xy=to_grid(extents, obstacle)[0] if len(obstacle) else None,
        keepout_cells=nav._required_clearance() / RESOLUTION,
        recoveries=nav.recovery_count,
    )


def plot_navigation(cases, show_planners=PLANNERS):
    """Presentation-style figure: one row per trial, one column per planner.
    Planned path (grey dashed), re-planned detour (orange dotted), robot's driven path (blue),
    unexpected obstacle with its keep-out zone (red). Saved as random_navigation.png (200 dpi)."""
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    cmap = ListedColormap(["#ffffff", "#37474f"])                       # free = white, wall = slate
    name_col = {"astar": "#455a64", "rrt": "#1e88e5", "rrt_star": "#2e7d32"}
    dt = DWA_CONFIG["dt"]
    rows = len(cases)
    fig, axes = plt.subplots(rows, len(show_planners), figsize=(5.4 * len(show_planners), 4.3 * rows),
                             squeeze=False, constrained_layout=True)
    for r, (cm, start, goal, navs) in enumerate(cases):
        for c, p in enumerate(show_planners):
            ax = axes[r][c]
            ax.imshow(cm > 0, cmap=cmap, origin="lower", interpolation="nearest", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#90a4ae")
            res = navs.get(p)
            if res and res.get("planned") is not None:
                pl = res["planned"]
                ax.plot(pl[:, 0], pl[:, 1], color="#9e9e9e", ls="--", lw=2, zorder=3)
                if res["detour"] is not None:
                    ax.plot(res["detour"][:, 0], res["detour"][:, 1], color="#fb8c00", ls=":", lw=3.2, zorder=5)
                ax.plot(res["driven"][:, 0], res["driven"][:, 1], color="#0d47a1", lw=3, zorder=6,
                        solid_capstyle="round")
                if res["obstacle_xy"] is not None:
                    ox, oz = res["obstacle_xy"]
                    ax.add_patch(plt.Circle((ox, oz), res["keepout_cells"], facecolor="#d32f2f", alpha=0.13,
                                            edgecolor="#d32f2f", ls="--", lw=1.2, zorder=4))
                    ax.scatter([ox], [oz], s=70, c="#d32f2f", edgecolor="white", linewidth=1.2, zorder=7)
                ok = res["reached"]
                ax.set_title(f"{LABELS[p]}   {'✓ reached' if ok else '✗ not reached'}"
                             + (f"  ({res['steps'] * dt:.0f} s, {res['replans']} re-plan)" if ok else ""),
                             fontsize=12, fontweight="bold", color=name_col[p] if ok else "#c62828")
            else:
                ax.set_title(f"{LABELS[p]}   ✗ no path", fontsize=12, fontweight="bold", color="#c62828")
            ax.scatter(*start, s=120, c="#43a047", edgecolor="white", linewidth=1.5, zorder=8)
            ax.text(start[0], start[1], "S", ha="center", va="center", fontsize=7, color="white",
                    fontweight="bold", zorder=9)
            ax.scatter(*goal, s=260, marker="*", c="#fdd835", edgecolor="#4e342e", linewidth=1, zorder=8)
        axes[r][0].set_ylabel(f"Scenario {r + 1}", fontsize=12, fontweight="bold")
    handles = [
        Line2D([], [], color="#43a047", marker="o", ls="", markersize=9, label="Start"),
        Line2D([], [], color="#fdd835", marker="*", ls="", markersize=13, markeredgecolor="#4e342e", label="Goal"),
        Line2D([], [], color="#9e9e9e", ls="--", lw=2, label="Planned path"),
        Line2D([], [], color="#d32f2f", marker="o", ls="", markersize=8, label="Unexpected obstacle (dashed = keep-out zone)"),
        Line2D([], [], color="#fb8c00", ls=":", lw=3, label="Re-planned detour"),
        Line2D([], [], color="#0d47a1", lw=3, label="Robot's driven path"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=10.5)
    fig.suptitle("Robot navigation with an unexpected obstacle (DWA + Pure Pursuit)", fontsize=15,
                 fontweight="bold")
    plt.savefig("random_navigation.png", dpi=200)
    print("Saved random_navigation.png")


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", choices=["random", "real"], default="random")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--navigate", action="store_true", help="also drive each path with DWA + obstacle")
    ap.add_argument("--show-trials", type=int, default=3,
                    help="with --navigate: how many trials to draw in the navigation figure (default 3)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    real_map = load_real_map() if args.map == "real" else None
    results = {p: [] for p in PLANNERS}
    nav_results = {p: [] for p in PLANNERS}
    plot_cases = []
    nav_cases = []

    print(f"=== RANDOM SCENARIO TEST | map={args.map} | trials={args.trials} | seed={args.seed} ===")
    header = f"{'trial':>5} {'start':>9} {'goal':>9} | " + " | ".join(f"{LABELS[p]:^17}" for p in PLANNERS)
    print(header)
    print("-" * len(header))

    done = 0
    attempts = 0
    while done < args.trials and attempts < args.trials * 20:
        attempts += 1
        if real_map is not None:
            cost_map, extents = real_map
        else:
            cost_map = make_random_map(rng)
            extents = [0.0, (cost_map.shape[1] - 1) * RESOLUTION + 0.04,
                       0.0, (cost_map.shape[0] - 1) * RESOLUTION + 0.04]
        sg = random_start_goal(cost_map, rng, min_dist_cells=0.35 * max(cost_map.shape))
        if sg is None:
            continue
        start, goal = sg
        row = []
        trial_paths = {}
        trial_nav = {}
        shared_obstacle = pick_shared_obstacle(cost_map, extents, start, goal, rng) if args.navigate else None
        for p in PLANNERS:
            r = run_planner(cost_map, extents, p, start, goal, seed=int(rng.integers(1_000_000)))
            results[p].append(r)
            trial_paths[p] = r["path"]
            row.append(f"{'OK ' if r['ok'] else 'FAIL'} {r['length_m']:5.2f}m {r['secs'] * 1000:5.0f}ms"
                       if r["ok"] else f"{'FAIL':^17}")
            if args.navigate and r["ok"]:
                nr = navigate(cost_map, extents, p, start, goal,
                              seed=int(rng.integers(1_000_000)), rng=rng, obstacle_xy=shared_obstacle)
                nav_results[p].append(nr)
                trial_nav[p] = nr
        done += 1
        print(f"{done:>5} {str(start):>9} {str(goal):>9} | " + " | ".join(f"{c:^17}" for c in row))
        if len(plot_cases) < 4:
            plot_cases.append((cost_map, extents, start, goal, trial_paths))
        if args.navigate and len(nav_cases) < args.show_trials:
            nav_cases.append((cost_map, start, goal, trial_nav))

    # ---------------- summary ----------------
    print("\n=== SUMMARY ===")
    print(f"{'planner':<8} {'success':>9} {'mean length':>12} {'vs A*':>8} {'mean time':>10} {'mean nodes':>11}")
    astar_len = {i: r["length_m"] for i, r in enumerate(results["astar"]) if r["ok"]}
    for p in PLANNERS:
        rs = results[p]
        ok = [r for r in rs if r["ok"]]
        ratio = [r["length_m"] / astar_len[i] for i, r in enumerate(rs) if r["ok"] and i in astar_len]
        print(f"{LABELS[p]:<8} {len(ok):>4}/{len(rs):<4} "
              f"{np.mean([r['length_m'] for r in ok]) if ok else float('nan'):>10.2f} m "
              f"{np.mean(ratio) if ratio else float('nan'):>7.2f}x "
              f"{np.mean([r['secs'] for r in ok]) * 1000 if ok else float('nan'):>8.0f} ms "
              f"{np.mean([r['nodes'] for r in ok]) if ok else float('nan'):>11.0f}")
    print("(length 'vs A*' < 1.0 means shorter than A*: RRT / RRT* paths are any-angle, A* follows grid cells)")

    if args.navigate:
        print("\n=== NAVIGATION (DWA + Pure Pursuit, random unexpected obstacle on the path) ===")
        for p in PLANNERS:
            ns = nav_results[p]
            if ns:
                reached = sum(n["reached"] for n in ns)
                steps = [n["steps"] for n in ns if n["reached"]]
                print(f"{LABELS[p]:<5}: reached goal {reached}/{len(ns)} | "
                      f"mean steps {np.mean(steps) if steps else float('nan'):.0f} | "
                      f"obstacle placed in {sum(n['obstacle'] for n in ns)}/{len(ns)} runs | "
                      f"re-plans {sum(n['replans'] for n in ns)}")
        print("(every planner gets the SAME obstacle in a scenario; if no spot leaves room for a detour, no obstacle is placed)")

    # ---------------- plot ----------------
    if plot_cases:
        n = len(plot_cases)
        fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4), squeeze=False)
        for ax, (cm, ext, s, g, paths) in zip(axes[0], plot_cases):
            ax.imshow(cm, cmap="Reds", origin="lower", vmin=0, vmax=1.5)
            for p in PLANNERS:
                if paths[p] is not None:
                    ax.plot(paths[p][:, 0], paths[p][:, 1], color=COLORS[p], lw=2, label=LABELS[p],
                            ls={"astar": "--", "rrt": "-", "rrt_star": "-"}[p])
            ax.scatter(*s, c="cyan", s=90, zorder=5, edgecolor="k", label="Start")
            ax.scatter(*g, c="lime", s=160, marker="*", zorder=5, edgecolor="k", label="Goal")
            ax.set_xticks([]); ax.set_yticks([])
        axes[0][0].legend(loc="upper right", fontsize=8)
        fig.suptitle(f"Random scenarios ({args.map} map): A* vs RRT vs RRT*")
        plt.tight_layout()
        plt.savefig("random_scenarios.png", dpi=110)
        print("\nSaved random_scenarios.png")
    if nav_cases:
        plot_navigation(nav_cases)
    if plot_cases and not args.no_plot:
        plt.show()


if __name__ == "__main__":
    main()