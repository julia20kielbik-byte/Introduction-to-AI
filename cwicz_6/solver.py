from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Tuple, Callable, Any

import numpy as np

State = Tuple[int, int, int]
QTable = Dict[State, np.ndarray]


def state_from_env(env) -> State:
    x, y = env.unwrapped.agent_pos
    d = int(env.unwrapped.agent_dir)
    return int(x), int(y), d


def allowed_actions(env) -> list[int]:
    acts = env.unwrapped.actions
    return [acts.left, acts.right, acts.forward]


def epsilon_greedy(q_values: np.ndarray, epsilon: float, action_ids: list[int]) -> int:
    if random.random() < epsilon:
        return random.choice(action_ids)

    sub_q = q_values[action_ids]
    max_q = np.max(sub_q)
    best_local = np.flatnonzero(sub_q == max_q)
    chosen_local = int(np.random.choice(best_local))
    return int(action_ids[chosen_local])


def get_q(q: QTable, s: State, n_actions: int) -> np.ndarray:
    if s not in q:
        q[s] = np.zeros(n_actions, dtype=np.float32)
    return q[s]


@dataclass
class TrainConfig:
    episodes: int
    max_steps: int

    gamma: float
    beta: float

    epsilon_start: float
    epsilon_end: float
    epsilon_decay: float

    log_every: int = 200


def train_q_learning(
    env,
    config: TrainConfig,
    state_fn: Callable[[Any], State] = state_from_env
) -> tuple[QTable, dict]:

    n_actions = env.action_space.n
    q: QTable = {}

    action_ids = allowed_actions(env)

    epsilon = float(config.epsilon_start)
    rewards, steps, successes = [], [], []

    for ep in range(1, config.episodes + 1):
        env.reset()
        s = state_fn(env)

        total_r = 0.0
        step_count = 0
        success = 0

        for _ in range(config.max_steps):
            step_count += 1

            q_s = get_q(q, s, n_actions)
            a = epsilon_greedy(q_s, epsilon, action_ids)

            _, r, terminated, truncated, _ = env.step(a)
            s2 = state_fn(env)

            q_s2 = get_q(q, s2, n_actions)
            target = float(r) + (0.0 if terminated else config.gamma * float(np.max(q_s2)))
            q_s[a] += config.beta * (target - q_s[a])

            s = s2
            total_r += float(r)

            if terminated or truncated:
                if terminated and r > 0:
                    success = 1
                break

        rewards.append(total_r)
        steps.append(step_count)
        successes.append(success)

        epsilon = max(config.epsilon_end, epsilon * config.epsilon_decay)

        if ep % config.log_every == 0:
            print(
                f"[EP {ep}] "
                f"eps={epsilon:.3f} "
                f"avgR={np.mean(rewards[-config.log_every:]):.3f} "
                f"succ={np.mean(successes[-config.log_every:]):.2%}"
            )

    metrics = {"reward": rewards, "steps": steps, "success": successes}
    return q, metrics


def evaluate_policy(
    env,
    q: QTable,
    episodes: int,
    state_fn: Callable[[Any], State] = state_from_env,
    render: bool = False,
    render_sleep: float = 0.0,
    reset_seed: int | None = None,
) -> dict:

    n_actions = env.action_space.n
    action_ids = allowed_actions(env)

    rewards, steps, successes = [], [], []

    for ep in range(episodes):
        if reset_seed is None:
            env.reset()
        else:
            env.reset(seed=reset_seed)

        s = state_fn(env)

        total_r = 0.0
        step_count = 0
        success = 0

        max_steps = getattr(env.unwrapped, "max_steps", 10_000)

        for _ in range(max_steps):
            step_count += 1

            q_s = q.get(s, np.zeros(n_actions, dtype=np.float32))
            sub_q = q_s[action_ids]
            a = int(action_ids[int(np.argmax(sub_q))])

            _, r, terminated, truncated, _ = env.step(a)
            s = state_fn(env)
            total_r += float(r)

            if render and render_sleep > 0:
                import time
                time.sleep(render_sleep)

            if terminated or truncated:
                if terminated and r > 0:
                    success = 1
                break

        rewards.append(total_r)
        steps.append(step_count)
        successes.append(success)

    return {
        "avg_reward": float(np.mean(rewards)),
        "avg_steps": float(np.mean(steps)),
        "success_rate": float(np.mean(successes)),
    }
