import numpy as np
import matplotlib
from envs.battlefield import Battlefield, TYPE_RED_DRONE, TYPE_RED_MISSILE
from envs.graph_builder import build_local_graph
from rewards.reward import compute_reward


class CometEnv:
    def __init__(self, cfg, seed=0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.bf = Battlefield(cfg, self.rng)
        self.max_steps = cfg["env"]["max_steps"]
        self.n_blue = cfg["env"]["n_blue"]
        self.step_count = 0
        self.asset_alive = True
        self.sat_leak = 0
        self.sat_leak_threshold = 3
        self.init_red_edges = 1
        self.prev_red_edges = 1

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.bf.rng = self.rng
        self.bf.reset()
        self.step_count = 0
        self.asset_alive = True
        self.sat_leak = 0
        self.init_red_edges = max(1, self.bf.red_comm_edge_count())
        self.prev_red_edges = self.init_red_edges
        return self._get_obs()

    def _get_obs(self):
        blue_states = self.bf.blue_states()
        red_states = self.bf.red_states()
        aware = self.cfg["env"]["blue_aware_range"]
        pos_scale = self.cfg["env"]["pos_scale"]

        obs = []
        for i in range(self.n_blue):
            g = build_local_graph(i, blue_states, red_states, self.bf.asset_pos, self.cfg)
            rel = self.bf.asset_pos - blue_states[i]["pos"]
            if np.linalg.norm(rel) <= aware:
                asset_rel = rel / pos_scale
            else:
                asset_rel = np.zeros(3, dtype=np.float32)
            obs.append({
                "x": g["x"],
                "edge_index": g["edge_index"],
                "ego_index": g["ego_index"],
                "asset_rel": asset_rel.astype(np.float32),
            })
        return obs

    def step(self, actions):
        env = self.cfg["env"]
        self.step_count += 1

        self.bf.step_blue(actions)
        self.bf.step_red()

        # ---- 拦截判定 ----
        intercept_r = env["intercept_radius"]
        kill_p = env["kill_prob"]
        n_high, n_low = 0, 0

        for e, a in zip(self.bf.blue, actions):
            if not e.alive or e.ammo <= 0:
                continue
            if float(a[3]) <= 0.5:
                continue
            best, best_d = None, 1e18
            for r in self.bf.red:
                if not r.alive:
                    continue
                d = np.linalg.norm(r.pos - e.pos)
                if d < best_d:
                    best_d, best = d, r
            if best is not None and best_d <= intercept_r:
                e.ammo -= 1
                if self.rng.random() < kill_p:
                    best.alive = False
                    if best.etype == TYPE_RED_MISSILE:
                        n_high += 1
                    else:
                        n_low += 1

        # ---- 红方到达资产判定 ----
        asset_r = env["asset_radius"]
        for r in self.bf.red:
            if not r.alive:
                continue
            if np.linalg.norm(r.pos - self.bf.asset_pos) <= asset_r:
                if r.etype == TYPE_RED_MISSILE:
                    self.asset_alive = False
                else:
                    # 无人机漏网：消耗并累计饱和压力
                    r.alive = False
                    self.sat_leak += 1
                    if self.sat_leak >= self.sat_leak_threshold:
                        self.asset_alive = False

        # ---- 拓扑扰动 δ（论文 3.4 节）----
        curr_edges = self.bf.red_comm_edge_count()
        delta = (self.prev_red_edges - curr_edges) / self.init_red_edges
        self.prev_red_edges = curr_edges

        # ---- 终止判定 ----
        red_alive = any(r.alive for r in self.bf.red)
        blue_alive = any(e.alive for e in self.bf.blue)
        done = (not self.asset_alive) or (not red_alive) or (not blue_alive) \
            or (self.step_count >= self.max_steps)

        safe_flag = 1.0 if (done and self.asset_alive) else 0.0
        stats = {
            "safe": safe_flag,
            "n_high": n_high,
            "n_low": n_low,
            "k": 0.0,   # 本实现中蓝方不主动损失；保留字段以对齐式 (1)
            "c": 0.0,
            "delta": delta,
        }
        reward = compute_reward(stats, self.cfg)

        info = {
            "asset_alive": self.asset_alive,
            "red_alive": red_alive,
            "step": self.step_count,
            "kills_high": n_high,
            "kills_low": n_low,
        }
        return self._get_obs(), reward, done, info