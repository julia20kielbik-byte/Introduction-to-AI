# main.py
import time
import gymnasium as gym
import minigrid
import matplotlib.pyplot as plt
import numpy as np

from solver import (
    TrainConfig,
    train_q_learning,
    evaluate_policy
)


def make_env(max_steps, goal_pos=None, agent_pos=None, render_mode=None):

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


def moving_avg(x, w):
    x = np.asarray(x, dtype=np.float32)
    w = int(min(w, len(x)))
    if w <= 1:
        return x
    return np.convolve(x, np.ones(w, dtype=np.float32) / w, mode="valid")


def plot_metrics(metrics, window=200):
    plt.figure()
    plt.plot(moving_avg(metrics["reward"], window))
    plt.title("Średnia nagroda")
    plt.xlabel("Epizod")
    plt.ylabel("Reward")
    plt.show()

    plt.figure()
    plt.plot(moving_avg(metrics["success"], window))
    plt.title("Skuteczność")
    plt.xlabel("Epizod")
    plt.ylabel("Success")
    plt.show()

    plt.figure()
    plt.plot(moving_avg(metrics["steps"], window))
    plt.title("Liczba kroków")
    plt.xlabel("Epizod")
    plt.ylabel("Steps")
    plt.show()


def main():
    cfg = TrainConfig(
        episodes=4000,
        max_steps=200,
        gamma=0.99,
        beta=0.2,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.999,
        log_every=500
    )

    env = make_env(
        max_steps=cfg.max_steps,
        goal_pos=(2, 2),
        agent_pos=(7, 8),
        render_mode=None
    )
    q, metrics = train_q_learning(env, cfg)
    env.close()

    env_eval = make_env(
        max_steps=cfg.max_steps,
        goal_pos=(2, 2),
        agent_pos=(7, 8),
        render_mode=None
    )
    stats = evaluate_policy(env_eval, q, episodes=200, render=False)
    env_eval.close()
    print("FINAL EVALUATION:", stats)

    plot_metrics(metrics)

    env_vis = make_env(
        max_steps=cfg.max_steps,
        goal_pos=(2, 2),
        agent_pos=(7, 8),
        render_mode="human"
    )

    _ = evaluate_policy(env_vis, q, episodes=3, render=True, render_sleep=0.05, reset_seed=15)
    env_vis.close()


if __name__ == "__main__":
    main()
