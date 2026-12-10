import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_win_rates(
    summary_path: str = "experiments/results/benchmark_summary.csv",
    out_path: str = "report/win_rates.png",
) -> None:
    if not os.path.exists(summary_path):
        print(f"Skipping win-rate plot: {summary_path} not found.")
        return

    agents, win_rates = [], []
    with open(summary_path, "r") as f:
        for row in csv.DictReader(f):
            agents.append(row["agent"])
            win_rates.append(float(row["win_rate_pct"]))

    if not agents:
        return

    colors = ["#7f8c8d", "#2980b9", "#8e44ad", "#27ae60"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(agents, win_rates, color=colors[: len(agents)], width=0.55, edgecolor="black")
    ax.axhline(25.0, color="#c0392b", linestyle="--", linewidth=1.2, label="Random Baseline (25%)")

    for bar, wr in zip(bars, win_rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{wr:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_ylabel("Win Rate (%)")
    ax.set_title("4-Player Ludo Tournament Win Rates (Rotating Seats)")
    ax.set_ylim(0, max(win_rates + [30.0]) + 10)
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_training_curve(
    log_path: str = "experiments/results/q_learning_training.csv",
    out_path: str = "report/q_learning_curve.png",
    window: int = 200,
) -> None:
    if not os.path.exists(log_path):
        print(f"Skipping training plot: {log_path} not found.")
        return

    episodes, wins, rewards = [], [], []
    with open(log_path, "r") as f:
        for row in csv.DictReader(f):
            episodes.append(int(row["episode"]))
            wins.append(int(row["won"]))
            rewards.append(float(row["episode_reward"]))

    if len(episodes) < window:
        return

    kernel = np.ones(window) / window
    rolling_win = 100.0 * np.convolve(wins, kernel, mode="valid")
    rolling_rew = np.convolve(rewards, kernel, mode="valid")
    x_vals = episodes[window - 1 :]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    ax1.plot(x_vals, rolling_win, color="#27ae60", linewidth=2, label=f"{window}-Ep Moving Win Rate")
    ax1.axhline(25.0, color="#c0392b", linestyle="--", linewidth=1, label="Random Chance (25%)")
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_title("Tabular Q-Learning Training Progression")
    ax1.legend()
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(x_vals, rolling_rew, color="#2980b9", linewidth=2, label=f"{window}-Ep Moving Shaped Reward")
    ax2.set_xlabel("Training Episode")
    ax2.set_ylabel("Episode Shaped Reward")
    ax2.legend()
    ax2.grid(True, linestyle=":", alpha=0.6)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_game_lengths(
    games_path: str = "experiments/results/benchmark_games.csv",
    out_path: str = "report/game_lengths.png",
) -> None:
    if not os.path.exists(games_path):
        print(f"Skipping game-length plot: {games_path} not found.")
        return

    by_agent: dict[str, list[int]] = {}
    with open(games_path, "r") as f:
        for row in csv.DictReader(f):
            winner = row["winner_agent"]
            if winner == "Truncated":
                continue
            by_agent.setdefault(winner, []).append(int(row["turns"]))

    if not by_agent:
        return

    labels = list(by_agent.keys())
    data = [by_agent[k] for k in labels]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data, tick_labels=labels, patch_artist=True, boxprops=dict(facecolor="#d6eaf8"))
    ax.set_ylabel("Total Game Turns to Victory")
    ax.set_title("Game Length Distribution by Winning Agent")
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_all_plots() -> None:
    plot_win_rates()
    plot_training_curve()
    plot_game_lengths()


if __name__ == "__main__":
    generate_all_plots()