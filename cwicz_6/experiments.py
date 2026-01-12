from __future__ import annotations

import gymnasium as gym
import minigrid
import matplotlib.pyplot as plt
import numpy as np

from solver import TrainConfig, train_q_learning, evaluate_policy


def make_env(max_steps: int, goal_pos=None, agent_pos=None, render_mode=None):
    """
    Tworzy środowisko MiniGrid-FourRooms.
    Dla zgodności z różnymi wersjami minigrid/gymnasium próbuje przekazać goal_pos/agent_pos,
    a jeśli environment tego nie wspiera, tworzy env bez tych argumentów.
    """
    kwargs = dict(max_steps=max_steps, render_mode=render_mode)

    if goal_pos is not None:
        kwargs["goal_pos"] = goal_pos
    if agent_pos is not None:
        kwargs["agent_pos"] = agent_pos

    try:
        env = gym.make("MiniGrid-FourRooms-v0", **kwargs)
    except TypeError:
        kwargs.pop("goal_pos", None)
        kwargs.pop("agent_pos", None)
        env = gym.make("MiniGrid-FourRooms-v0", **kwargs)

    return env


def moving_avg(x, w: int):
    x = np.asarray(x, dtype=np.float32)
    w = int(min(w, len(x)))
    if w <= 1:
        return x
    return np.convolve(x, np.ones(w, dtype=np.float32) / w, mode="valid")


def plot_metrics(metrics: dict, title_prefix: str = "", window: int = 200):
    plt.figure()
    plt.plot(moving_avg(metrics["reward"], window))
    plt.title(f"{title_prefix}Średnia nagroda".strip())
    plt.xlabel("Epizod")
    plt.ylabel("Reward")
    plt.show()

    plt.figure()
    plt.plot(moving_avg(metrics["success"], window))
    plt.title(f"{title_prefix}Skuteczność".strip())
    plt.xlabel("Epizod")
    plt.ylabel("Success")
    plt.show()

    plt.figure()
    plt.plot(moving_avg(metrics["steps"], window))
    plt.title(f"{title_prefix}Liczba kroków".strip())
    plt.xlabel("Epizod")
    plt.ylabel("Steps")
    plt.show()


def print_results_table(results: list[dict]):
    results_sorted = sorted(
        results,
        key=lambda r: (-r["success_rate"], r["avg_steps"])
    )

    print("\n===== SUMMARY (sorted) =====")
    header = (
        f"{'name':18s} | {'succ':>7s} | {'avg_steps':>9s} | {'avg_reward':>10s} | "
        f"{'gamma':>5s} | {'beta':>4s} | {'eps_s':>5s} | {'eps_e':>5s} | {'decay':>7s}"
    )
    print(header)
    print("-" * len(header))

    for r in results_sorted:
        print(
            f"{r['name'][:18]:18s} | "
            f"{(100.0*r['success_rate']):6.2f}% | "
            f"{r['avg_steps']:9.2f} | "
            f"{r['avg_reward']:10.3f} | "
            f"{r['gamma']:5.3f} | "
            f"{r['beta']:4.2f} | "
            f"{r['eps_start']:5.2f} | "
            f"{r['eps_end']:5.2f} | "
            f"{r['eps_decay']:7.5f}"
        )

    best = results_sorted[0]
    print("\nBEST:", best["name"], "| success_rate=", best["success_rate"], "| avg_steps=", best["avg_steps"])
    return best, results_sorted


def main():
    EPISODES = 4000
    MAX_STEPS = 200

    GOAL_POS = (2, 2)
    AGENT_POS = (7, 8)

    EVAL_EPISODES = 200

    PLOT_ALL = False

    experiments = [
        dict(name="baseline", gamma=0.99, beta=0.20, eps_start=1.00, eps_end=0.05, eps_decay=0.999),

        dict(name="low_gamma", gamma=0.900, beta=0.20, eps_start=1.00, eps_end=0.05, eps_decay=0.999),
        dict(name="high_gamma", gamma=0.995, beta=0.20, eps_start=1.00, eps_end=0.05, eps_decay=0.999),

        dict(name="low_beta", gamma=0.99, beta=0.05, eps_start=1.00, eps_end=0.05, eps_decay=0.999),
        dict(name="high_beta", gamma=0.99, beta=0.50, eps_start=1.00, eps_end=0.05, eps_decay=0.999),

        dict(name="fast_eps_decay", gamma=0.99, beta=0.20, eps_start=1.00, eps_end=0.05, eps_decay=0.995),
        dict(name="slow_eps_decay", gamma=0.99, beta=0.20, eps_start=1.00, eps_end=0.05, eps_decay=0.9995),

        dict(name="constant_eps_0.2", gamma=0.99, beta=0.20, eps_start=0.20, eps_end=0.20, eps_decay=1.0),
        dict(name="too_low_eps_0.05", gamma=0.99, beta=0.20, eps_start=0.05, eps_end=0.05, eps_decay=1.0),
    ]

    results: list[dict] = []
    metrics_store: dict[str, dict] = {}
    q_store: dict[str, dict] = {}

    for exp in experiments:
        print(f"\n=== EXPERIMENT: {exp['name']} ===")

        cfg = TrainConfig(
            episodes=EPISODES,
            max_steps=MAX_STEPS,
            gamma=float(exp["gamma"]),
            beta=float(exp["beta"]),
            epsilon_start=float(exp["eps_start"]),
            epsilon_end=float(exp["eps_end"]),
            epsilon_decay=float(exp["eps_decay"]),
            log_every=500,
        )

        env = make_env(
            max_steps=cfg.max_steps,
            goal_pos=GOAL_POS,
            agent_pos=AGENT_POS,
            render_mode=None
        )
        q, metrics = train_q_learning(env, cfg)
        env.close()

        env_eval = make_env(
            max_steps=cfg.max_steps,
            goal_pos=GOAL_POS,
            agent_pos=AGENT_POS,
            render_mode=None
        )
        stats = evaluate_policy(env_eval, q, episodes=EVAL_EPISODES, render=False)
        env_eval.close()

        row = dict(
            name=exp["name"],
            gamma=cfg.gamma,
            beta=cfg.beta,
            eps_start=cfg.epsilon_start,
            eps_end=cfg.epsilon_end,
            eps_decay=cfg.epsilon_decay,
            avg_reward=stats["avg_reward"],
            avg_steps=stats["avg_steps"],
            success_rate=stats["success_rate"],
        )
        results.append(row)

        metrics_store[exp["name"]] = metrics
        q_store[exp["name"]] = q

        print("EVAL:", row)

        if PLOT_ALL:
            plot_metrics(metrics, title_prefix=f"[{exp['name']}] ", window=200)

    best, results_sorted = print_results_table(results)

    if "baseline" in metrics_store:
        plot_metrics(metrics_store["baseline"], title_prefix="[baseline] ", window=200)

    if best["name"] != "baseline":
        plot_metrics(metrics_store[best["name"]], title_prefix=f"[best: {best['name']}] ", window=200)

    env_vis = make_env(
        max_steps=MAX_STEPS,
        goal_pos=GOAL_POS,
        agent_pos=AGENT_POS,
        render_mode="human"
    )
    print("\nRendering BEST policy:", best["name"])
    _ = evaluate_policy(
        env_vis,
        q_store[best["name"]],
        episodes=3,
        render=True,
        render_sleep=0.05,
        reset_seed=None
    )
    env_vis.close()


if __name__ == "__main__":
    main()
