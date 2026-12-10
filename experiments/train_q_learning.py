import csv
import os
import random
import time

from agents.greedy_agent import GreedyAgent
from agents.q_learning_agent import QLearningAgent, extract_feature_key
from agents.random_agent import RandomAgent
from env.board import BASE, FINISHED, PLAYERS
from env.ludo_env import LudoEnv


def compute_shaped_reward(
    prev_positions: list[list[int]],
    next_env: LudoEnv,
    player: int,
    done: bool,
    terminal_reward: float,
) -> float:
    """Compute dense intermediate reward from board transitions."""
    if done and next_env.winner == player:
        return 10.0 * terminal_reward  # +10.0 for winning

    reward = -0.01  # Small step penalty to encourage decisive progress

    # Progress, spawning, and goal completion bonuses
    for t in range(len(prev_positions[player])):
        old_p = prev_positions[player][t]
        new_p = next_env.positions[player][t]
        if old_p == BASE and new_p == 0:
            reward += 0.35
        elif old_p < FINISHED and new_p == FINISHED:
            reward += 1.50
        elif new_p > old_p and old_p >= 0:
            reward += 0.01 * (new_p - old_p)

    # Capture bonus (opponent token sent back to BASE)
    for opp in range(PLAYERS):
        if opp == player:
            continue
        for t in range(len(prev_positions[opp])):
            if prev_positions[opp][t] >= 0 and next_env.positions[opp][t] == BASE:
                reward += 1.20

    # Extra-turn bonus
    if not done and next_env.current_player == player:
        reward += 0.15

    return reward


def train_q_learning(
    episodes: int = 4000,
    seed: int = 42,
    model_path: str = "models/q_table.pkl",
    log_path: str = "experiments/results/q_learning_training.csv",
) -> QLearningAgent:
    rng = random.Random(seed)
    env = LudoEnv(seed=seed)

    agent = QLearningAgent(
        alpha=0.15,
        gamma=0.95,
        epsilon=0.40,
        seed=seed,
        name="QLearning",
    )

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    start_time = time.perf_counter()

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "epsilon", "won", "episode_reward", "turns", "q_table_size"])

        recent_wins: list[int] = []

        for ep in range(1, episodes + 1):
            progress = min(1.0, ep / (0.8 * episodes))
            agent.epsilon = max(0.05, 0.40 - 0.35 * progress)

            ql_seat = (ep - 1) % PLAYERS
            opponents = [
                GreedyAgent(seed=rng.randint(0, 10**6))
                if rng.random() < 0.35
                else RandomAgent(seed=rng.randint(0, 10**6))
                for _ in range(PLAYERS)
            ]
            seats = [agent if p == ql_seat else opponents[p] for p in range(PLAYERS)]

            env.reset(seed=rng.randint(0, 10**6))
            ep_reward = 0.0

            while not env.done:
                p = env.current_player
                dice = env.roll_dice()
                valid = env.get_valid_actions(dice=dice)
                action = seats[p].select_action(env, valid)

                if p == ql_seat and action is not None:
                    feature_key = extract_feature_key(env, p, action)
                    prev_positions = [row[:] for row in env.positions]
                    _, term_r, done = env.step(action, dice=dice)
                    shaped_r = compute_shaped_reward(prev_positions, env, p, done, term_r)
                    agent.update(feature_key, shaped_r, env, p, done)
                    ep_reward += shaped_r
                else:
                    env.step(action, dice=dice)

            won = int(env.winner == ql_seat)
            recent_wins.append(won)
            if len(recent_wins) > 200:
                recent_wins.pop(0)

            writer.writerow(
                [ep, round(agent.epsilon, 4), won, round(ep_reward, 3), env.turn_count, len(agent.q_table)]
            )

            if ep % 500 == 0:
                win_rate = 100.0 * sum(recent_wins) / len(recent_wins)
                elapsed = time.perf_counter() - start_time
                print(
                    f"Episode {ep:4d}/{episodes} | "
                    f"WinRate(last 200): {win_rate:5.1f}% | "
                    f"Eps: {agent.epsilon:.3f} | "
                    f"Q-states: {len(agent.q_table):4d} | "
                    f"Time: {elapsed:5.1f}s"
                )

    agent.epsilon = 0.0
    agent.save(model_path)
    print(f"\nSaved trained Q-table ({len(agent.q_table)} entries) to {model_path}")
    return agent


if __name__ == "__main__":
    train_q_learning()