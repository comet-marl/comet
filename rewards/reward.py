def compute_reward(stats, cfg):
    w = cfg["reward"]
    r = (
        w["w1_safe"] * stats["safe"]
        + w["w2_high_kill"] * stats["n_high"]
        + w["w3_low_kill"] * stats["n_low"]
        - w["w4_blue_loss"] * stats["k"]
        - w["w5_cost"] * stats["c"]
        + w["w6_topology"] * stats["delta"]
    )
    return float(r)