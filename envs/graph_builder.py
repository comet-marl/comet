import numpy as np

FEATURE_DIM = 9  # p(3) + v(3) + fuel + alive + type


def build_local_graph(agent_idx, blue_states, red_states, asset_pos, cfg):
    env = cfg["env"]
    d_c = env["blue_comm_range"]
    d_d = env["blue_detect_range"]
    pos_scale = env["pos_scale"]
    vel_scale = env["vel_scale"]

    ego = blue_states[agent_idx]
    ego_pos = ego["pos"]

    node_feats = []
    node_pos = []
    node_kind = []  # "blue" / "red"

    def feat(state, rel_pos):
        p = rel_pos / pos_scale
        v = state["vel"] / vel_scale
        fuel = state["fuel"]
        alive = 1.0 if state["alive"] else 0.0
        z = state["type"] / 2.0
        return np.concatenate([p, v, [fuel, alive, z]]).astype(np.float32)

    # ego 固定放在 index 0
    node_feats.append(feat(ego, np.zeros(3)))
    node_pos.append(ego_pos.copy())
    node_kind.append("blue")
    ego_index = 0

    for j, b in enumerate(blue_states):
        if j == agent_idx or not b["alive"]:
            continue
        if np.linalg.norm(b["pos"] - ego_pos) <= d_c:
            node_feats.append(feat(b, b["pos"] - ego_pos))
            node_pos.append(b["pos"].copy())
            node_kind.append("blue")

    for r in red_states:
        if not r["alive"]:
            continue
        if np.linalg.norm(r["pos"] - ego_pos) <= d_d:
            node_feats.append(feat(r, r["pos"] - ego_pos))
            node_pos.append(r["pos"].copy())
            node_kind.append("red")

    x = np.stack(node_feats, axis=0)

    blue_indices = [i for i, k in enumerate(node_kind) if k == "blue"]
    red_indices = [i for i, k in enumerate(node_kind) if k == "red"]

    edges = []
    # 蓝-蓝通信边（无向，双向存储）
    for a_i in range(len(blue_indices)):
        for b_i in range(a_i + 1, len(blue_indices)):
            i, j = blue_indices[a_i], blue_indices[b_i]
            if np.linalg.norm(node_pos[i] - node_pos[j]) <= d_c:
                edges.append((i, j))
                edges.append((j, i))

    # 蓝→红检测边（有向，按论文 2.2 节）
    for i in blue_indices:
        for j in red_indices:
            if np.linalg.norm(node_pos[i] - node_pos[j]) <= d_d:
                edges.append((i, j))

    if not edges:
        edges = [(ego_index, ego_index)]

    edge_index = np.array(edges, dtype=np.int64).T  # (2, E)

    return {
        "x": x,
        "edge_index": edge_index,
        "ego_index": ego_index,
    }