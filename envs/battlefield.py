import numpy as np
from dataclasses import dataclass, field

TYPE_RED_DRONE = 0
TYPE_RED_MISSILE = 1
TYPE_BLUE = 2


@dataclass
class Entity:
    id: int
    etype: int
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    alive: bool = True
    fuel: float = 1.0
    ammo: int = 0
    heading: float = 0.0
    gamma: float = 0.0
    speed: float = 0.0

    def as_state(self):
        return {
            "id": self.id,
            "type": self.etype,
            "pos": self.pos.copy(),
            "vel": self.vel.copy(),
            "alive": self.alive,
            "fuel": float(self.fuel),
        }


class Battlefield:
    """管理红蓝实体、运动学更新与红方通信图推断。"""

    def __init__(self, cfg, rng: np.random.Generator):
        self.cfg = cfg
        env = cfg["env"]
        self.asset_pos = np.array(env["asset_position"], dtype=float)
        self.dt = env["dt"]
        self.n_red_drones = env["n_red_drones"]
        self.n_red_missiles = env["n_red_missiles"]
        self.n_blue = env["n_blue"]
        self.rng = rng
        self.red = []
        self.blue = []
        self._id = 0

    def _new_id(self):
        self._id += 1
        return self._id

    @staticmethod
    def _unit(v):
        n = np.linalg.norm(v)
        return v / n if n > 1e-8 else np.zeros_like(v)

    def reset(self):
        self.red = []
        self.blue = []
        env = self.cfg["env"]

        for _ in range(self.n_red_drones):
            ang = self.rng.uniform(0, 2 * np.pi)
            r = env["red_spawn_radius"] * self.rng.uniform(0.8, 1.2)
            z = self.rng.uniform(*env["red_spawn_z"])
            pos = np.array([r * np.cos(ang), r * np.sin(ang), z])
            speed = self.rng.uniform(*env["red_drone_speed"])
            dirv = self._unit(self.asset_pos - pos)
            self.red.append(Entity(
                self._new_id(), TYPE_RED_DRONE, pos, dirv * speed,
                fuel=1.0, speed=speed,
            ))

        for _ in range(self.n_red_missiles):
            ang = self.rng.uniform(0, 2 * np.pi)
            r = env["red_spawn_radius"] * self.rng.uniform(0.9, 1.2)
            z = self.rng.uniform(*env["red_spawn_z"])
            pos = np.array([r * np.cos(ang), r * np.sin(ang), z])
            speed = self.rng.uniform(*env["red_missile_speed"])
            dirv = self._unit(self.asset_pos - pos)
            self.red.append(Entity(
                self._new_id(), TYPE_RED_MISSILE, pos, dirv * speed,
                fuel=1.0, speed=speed,
            ))

        red_center = np.mean([e.pos for e in self.red], axis=0)
        for _ in range(self.n_blue):
            ang = self.rng.uniform(0, 2 * np.pi)
            r = env["blue_spawn_radius"] * self.rng.uniform(0.5, 1.0)
            z = self.rng.uniform(*env["blue_spawn_z"])
            pos = self.asset_pos + np.array([r * np.cos(ang), r * np.sin(ang), z])
            dirv = self._unit(red_center - pos)
            speed = 0.5 * (env["blue_speed_max"] + env["blue_speed_min"])
            heading = np.arctan2(dirv[1], dirv[0])
            gamma = np.arcsin(np.clip(dirv[2], -1.0, 1.0))
            self.blue.append(Entity(
                self._new_id(), TYPE_BLUE, pos, dirv * speed,
                ammo=env["blue_ammo"], heading=heading, gamma=gamma, speed=speed,
            ))

    def step_red(self):
        env = self.cfg["env"]
        for e in self.red:
            if not e.alive:
                continue
            if e.etype == TYPE_RED_DRONE:
                to_asset = self._unit(self.asset_pos - e.pos)
                noise = self.rng.normal(0, 1, size=3)
                noise[2] = 0.0
                noise = self._unit(noise)
                v = to_asset * e.speed + env["red_drone_evasion"] * noise
                e.vel = v
                e.pos = e.pos + v * self.dt
                e.fuel = max(0.0, e.fuel - self.dt / 200.0)
            else:
                v = self._unit(self.asset_pos - e.pos) * e.speed
                e.vel = v
                e.pos = e.pos + v * self.dt
                e.fuel = max(0.0, e.fuel - self.dt / 100.0)
            if e.fuel <= 0.0:
                e.alive = False

    def step_blue(self, actions):
        env = self.cfg["env"]
        s_max, s_min = env["blue_speed_max"], env["blue_speed_min"]
        dpsi_max, dphi_max = env["blue_heading_max"], env["blue_gamma_max"]
        for e, a in zip(self.blue, actions):
            if not e.alive:
                continue
            a = np.asarray(a, dtype=float)
            s = (a[0] + 1.0) * 0.5 * (s_max - s_min) + s_min
            e.heading += float(a[1]) * dpsi_max
            e.gamma = float(np.clip(e.gamma + float(a[2]) * dphi_max,
                                    -np.pi / 2.5, np.pi / 2.5))
            e.speed = float(np.clip(s, s_min, s_max))
            v = np.array([
                e.speed * np.cos(e.gamma) * np.cos(e.heading),
                e.speed * np.cos(e.gamma) * np.sin(e.heading),
                e.speed * np.sin(e.gamma),
            ])
            e.vel = v
            e.pos = e.pos + v * self.dt

    def red_comm_edge_count(self):
        """论文 3.4 节：由空间邻近推断红方编队通信图的边数。"""
        thr = self.cfg["env"]["red_drone_comm_range"]
        reds = [e for e in self.red if e.alive]
        cnt = 0
        for i in range(len(reds)):
            for j in range(i + 1, len(reds)):
                if np.linalg.norm(reds[i].pos - reds[j].pos) <= thr:
                    cnt += 1
        return cnt

    def blue_states(self):
        return [e.as_state() for e in self.blue]

    def red_states(self):
        return [e.as_state() for e in self.red]