"""
COMET 战场实时可视化 demo。

用法（在项目根目录 comet/ 下运行）：
    python scripts/visualize.py --policy greedy
    python scripts/visualize.py --policy random --speed 3
    python scripts/visualize.py --policy trained --checkpoint checkpoints/comet_final.pt
"""

import argparse
import os
import sys
from collections import defaultdict, deque

import numpy as np
import yaml

import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception:
    pass
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---- 用 __file__ 定位项目根目录，与 CWD 解耦 ----
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "default.yaml")
DEFAULT_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "comet_final.pt")

from envs.comet_env import CometEnv


# ------------------------------------------------------------
# 动作辅助
# ------------------------------------------------------------
def wrap_angle(a):
    while a > np.pi:
        a -= 2.0 * np.pi
    while a < -np.pi:
        a += 2.0 * np.pi
    return a


def greedy_action(env, i, fire_range=250.0):
    """每个蓝方朝最近存活红方追踪，靠近则开火。返回论文定义的 4 维动作。"""
    e = env.bf.blue[i]
    ec = env.cfg["env"]
    if not e.alive:
        return np.zeros(4, dtype=float)

    best, best_d = None, np.inf
    for r in env.bf.red:
        if not r.alive:
            continue
        d = np.linalg.norm(r.pos - e.pos)
        if d < best_d:
            best_d, best = d, r
    if best is None:
        return np.zeros(4, dtype=float)

    dirv = best.pos - e.pos
    dist_xy = np.hypot(dirv[0], dirv[1]) + 1e-6
    target_heading = np.arctan2(dirv[1], dirv[0])
    target_gamma = np.arctan2(dirv[2], dist_xy)

    speed_h = np.hypot(e.vel[0], e.vel[1])
    if speed_h < 1e-6:
        cur_heading, cur_gamma = e.heading, e.gamma
    else:
        cur_heading = np.arctan2(e.vel[1], e.vel[0])
        cur_gamma = np.arctan2(e.vel[2], speed_h)

    dpsi = float(np.clip(wrap_angle(target_heading - cur_heading) / ec["blue_heading_max"], -1.0, 1.0))
    dgamma = float(np.clip((target_gamma - cur_gamma) / ec["blue_gamma_max"], -1.0, 1.0))

    fire = 1.0 if (best_d <= fire_range and e.ammo > 0) else 0.0
    return np.array([1.0, dpsi, dgamma, fire], dtype=float)


# ------------------------------------------------------------
# 可视化器
# ------------------------------------------------------------
class Visualizer:
    def __init__(self, cfg, policy="greedy", steps_per_frame=2, interval=0.05, seed=0):
        self.cfg = cfg
        self.policy = policy
        self.steps_per_frame = max(1, int(steps_per_frame))
        self.interval = interval
        self.seed = seed

        self.env = CometEnv(cfg, seed=seed)
        self.n_blue = cfg["env"]["n_blue"]

        self.trails = defaultdict(lambda: deque(maxlen=30))

        self.xy_limit = cfg["env"]["red_spawn_radius"] * 1.4
        self.z_limit = 400.0

        self.fig = plt.figure(figsize=(14, 7))
        self.fig.suptitle("COMET: Counter-Swarm Demo", fontsize=14)
        self.ax3d = self.fig.add_subplot(1, 2, 1, projection="3d")
        self.ax2d = self.fig.add_subplot(1, 2, 2)

        self.agent = None  # trained 模式下加载

    # ------------------------------
    def load_agent(self, ckpt_path):
        from algorithms.maddpg import MADDPG
        obs_dim = self.cfg["gat"]["out_dim"] + 3
        self.agent = MADDPG(self.cfg, self.n_blue, obs_dim, act_dim=4)
        self.agent.load(ckpt_path)
        self.agent.gat.eval()
        for a in self.agent.actors:
            a.eval()

    # ------------------------------
    def _random_actions(self):
        acts = []
        for _ in range(self.n_blue):
            a = np.random.uniform(-1, 1, 4)
            a[3] = np.random.uniform(0, 1)
            acts.append(a)
        return acts

    def _update_trails(self):
        for e in list(self.env.bf.blue) + list(self.env.bf.red):
            if e.alive:
                self.trails[e.id].append(e.pos.copy())

    def _edges(self):
        env = self.env
        ec = env.cfg["env"]

        blue_blue = []
        blues = [e for e in env.bf.blue if e.alive]
        thr = ec["blue_comm_range"]
        for i in range(len(blues)):
            for j in range(i + 1, len(blues)):
                if np.linalg.norm(blues[i].pos - blues[j].pos) <= thr:
                    blue_blue.append((blues[i].pos, blues[j].pos))

        blue_red = []
        thr = ec["blue_detect_range"]
        for b in blues:
            for r in env.bf.red:
                if not r.alive:
                    continue
                if np.linalg.norm(b.pos - r.pos) <= thr:
                    blue_red.append((b.pos, r.pos))

        red_red = []
        reds = [e for e in env.bf.red if e.alive and e.etype == 0]
        thr = ec["red_drone_comm_range"]
        for i in range(len(reds)):
            for j in range(i + 1, len(reds)):
                if np.linalg.norm(reds[i].pos - reds[j].pos) <= thr:
                    red_red.append((reds[i].pos, reds[j].pos))

        return blue_blue, blue_red, red_red

    # ------------------------------
    def render(self, info):
        # 保留用户旋转的视角
        try:
            elev, azim = self.ax3d.elev, self.ax3d.azim
        except Exception:
            elev, azim = 25.0, -60.0

        ax = self.ax3d
        ax.cla()
        ax.set_xlim(-self.xy_limit, self.xy_limit)
        ax.set_ylim(-self.xy_limit, self.xy_limit)
        ax.set_zlim(0, self.z_limit)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title("3D Battlefield", fontsize=11)

        ax2 = self.ax2d
        ax2.cla()
        ax2.set_xlim(-self.xy_limit, self.xy_limit)
        ax2.set_ylim(-self.xy_limit, self.xy_limit)
        ax2.set_aspect("equal")
        ax2.set_xlabel("X")
        ax2.set_ylabel("Y")
        ax2.set_title("Top View", fontsize=11)

        blue_blue, blue_red, red_red = self._edges()

        def draw(p, q, color, style, lw):
            ax.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]],
                    color=color, linestyle=style, linewidth=lw, alpha=0.55)
            ax2.plot([p[0], q[0]], [p[1], q[1]],
                     color=color, linestyle=style, linewidth=lw, alpha=0.55)

        for p, q in blue_blue:
            draw(p, q, "tab:cyan", "-", 0.8)
        for p, q in blue_red:
            draw(p, q, "gray", "--", 0.5)
        for p, q in red_red:
            draw(p, q, "tab:red", ":", 0.9)

        # 资产
        a = self.env.bf.asset_pos
        ax.scatter([a[0]], [a[1]], [a[2]], s=350, c="gold",
                   edgecolors="black", marker="o", zorder=5)
        ax2.scatter([a[0]], [a[1]], s=350, c="gold",
                    edgecolors="black", marker="o", zorder=5)

        # 轨迹
        blue_ids = {e.id for e in self.env.bf.blue}
        for tid, trail in self.trails.items():
            if len(trail) < 2:
                continue
            pts = np.array(trail)
            color = "tab:blue" if tid in blue_ids else "tab:red"
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                    color=color, alpha=0.22, linewidth=0.8)
            ax2.plot(pts[:, 0], pts[:, 1],
                     color=color, alpha=0.22, linewidth=0.8)

        # 红方
        for e in self.env.bf.red:
            if not e.alive:
                continue
            if e.etype == 1:  # 导弹
                ax.scatter([e.pos[0]], [e.pos[1]], [e.pos[2]], s=150, c="darkred",
                           marker="*", edgecolors="black", zorder=4)
                ax2.scatter([e.pos[0]], [e.pos[1]], s=150, c="darkred",
                            marker="*", edgecolors="black", zorder=4)
            else:             # 无人机
                ax.scatter([e.pos[0]], [e.pos[1]], [e.pos[2]], s=80, c="tab:red",
                           marker="^", edgecolors="black", zorder=3)
                ax2.scatter([e.pos[0]], [e.pos[1]], s=80, c="tab:red",
                            marker="^", edgecolors="black", zorder=3)

        # 蓝方 + 速度箭头
        for e in self.env.bf.blue:
            if not e.alive:
                continue
            c = "tab:blue" if e.ammo > 0 else "gray"
            ax.scatter([e.pos[0]], [e.pos[1]], [e.pos[2]], s=120, c=c,
                       marker="s", edgecolors="black", zorder=4)
            ax2.scatter([e.pos[0]], [e.pos[1]], s=120, c=c,
                        marker="s", edgecolors="black", zorder=4)

            v = e.vel
            n = np.linalg.norm(v)
            if n > 1e-6:
                vv = v / n * 80.0
                ax.quiver(e.pos[0], e.pos[1], e.pos[2],
                          vv[0], vv[1], vv[2],
                          color="tab:blue", linewidth=1.0, arrow_length_ratio=0.3)

            # 剩余弹药
            ax2.text(e.pos[0] + 25, e.pos[1] + 25, f"{e.ammo}",
                     fontsize=7, color="tab:blue")

        # HUD
        hud = (
            f"step : {self.env.step_count}/{self.env.max_steps}\n"
            f"asset: {'ALIVE' if self.env.asset_alive else 'LOST'}\n"
            f"blue : {sum(1 for e in self.env.bf.blue if e.alive)}/{self.n_blue}\n"
            f"red  : {sum(1 for e in self.env.bf.red if e.alive)}/{len(self.env.bf.red)}\n"
            f"red edges: {self.env.bf.red_comm_edge_count()}\n"
            f"policy  : {self.policy}\n"
        )
        if "kills_high" in info:
            hud += f"kill H/L: {info['kills_high']}/{info['kills_low']}\n"

        try:
            self.ax2d.text(
                0.02, 0.98, hud,
                transform=self.ax2d.transAxes,
                fontsize=9,
                family="monospace",
                va="top", ha="left",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
                zorder=10,
            )
        except Exception as e:
            print(f"[warn] HUD render failed: {e}")

        # 图例
        from matplotlib.lines import Line2D
        legend_handles = [
            Line2D([0], [0], marker="s", color="w", markerfacecolor="tab:blue",
                   markersize=9, label="Blue interceptor"),
            Line2D([0], [0], marker="^", color="w", markerfacecolor="tab:red",
                   markersize=9, label="Red drone"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="darkred",
                   markersize=11, label="Red missile"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="gold",
                   markersize=11, label="Asset"),
        ]
        self.ax2d.legend(handles=legend_handles, loc="lower right", fontsize=8)

    # ------------------------------
    def run(self, n_episodes=5):
        plt.ion()
        self.fig.show()

        for ep in range(n_episodes):
            if not plt.fignum_exists(self.fig.number):
                return
            obs = self.env.reset(seed=self.seed + ep)
            self.trails.clear()
            done = False
            info = {}

            while not done and plt.fignum_exists(self.fig.number):
                if self.policy == "trained" and self.agent is not None:
                    actions = self.agent.act(obs, add_noise=False)
                elif self.policy == "greedy":
                    actions = [greedy_action(self.env, i) for i in range(self.n_blue)]
                else:
                    actions = self._random_actions()

                for _ in range(self.steps_per_frame):
                    if done:
                        break
                    obs, reward, done, info = self.env.step(actions)
                    self._update_trails()

                self.render(info)
                self.fig.canvas.draw_idle()
                plt.pause(self.interval)

            # 本局结束，多停留一会儿显示结局
            self.render(info)
            plt.pause(0.6)

        plt.ioff()
        plt.show()


# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    parser.add_argument("--policy", type=str, default="greedy",
                        choices=["random", "greedy", "trained"])
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--speed", type=int, default=2,
                        help="每个渲染帧推进的 env step 数")
    parser.add_argument("--interval", type=float, default=0.05,
                        help="每帧暂停时间（秒）")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    viz = Visualizer(
        cfg,
        policy=args.policy,
        steps_per_frame=args.speed,
        interval=args.interval,
        seed=args.seed,
    )

    if args.policy == "trained":
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")
        viz.load_agent(args.checkpoint)

    viz.run(n_episodes=args.episodes)


if __name__ == "__main__":
    main()