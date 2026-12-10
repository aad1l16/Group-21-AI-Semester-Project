import csv
import os
import time

from agents.base_agent import BaseAgent
from agents.expectimax_agent import ExpectimaxAgent
from agents.greedy_agent import GreedyAgent
from agents.q_learning_agent import QLearningAgent
from agents.random_agent import RandomAgent
from env.board import PLAYERS
from env.ludo_env import LudoEnv


def load_agents(seed: int = 100, model_path: str = "models/q_table.pkl") -> dict[str, BaseAgent]:
    ql = QLearningAgent(epsilon=0.0, seed=seed + 3, name="QLearning")
    if os.path.exists(model_path):
        ql.load(model_path)
    else:
        print(f"Warning: {model_path} not found; evaluating untrained QLearning agent.")

    return {
        "Random": RandomAgent(seed=seed, name="Random"),
        "Greedy": GreedyAgent(seed=seed + 1, name="Greedy"),
        "Expectimax(d=1)": ExpectimaxAgent(depth=1, seed=seed + 2, name="Expectimax(d=1)"),
        "QLearning": ql,
    }


def run_benchmark(
    num_games: int = 400,
    seed: int = 2026,
    summary_path: str = "experiments/results/benchmark_summary.csv",
    games_path: str = "experiments/results/benchmark_games.csv",
) -> None:
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    agent_pool = load_agents(seed=seed)
    agent_names = list(agent_pool.keys())

    wins = {name: 0 for name in agent_names}
    total_turns_when_won = {name: 0 for name in agent_names}
    decision_time = {name: 0.0 for name in agent_names}
    decision_count = {name: 0 for name in agent_names}
    truncated_games = 0

    env = LudoEnv(seed=seed)

    with open(games_path, "w", newline="") as gf:
        game_writer = csv.writer(gf)
        game_writer.writerow(["game_id", "winner_agent", "winner_seat", "turns"])

        print(f"Running {num_games}-game 4-way tournament (rotating seats)...")
        t_start = time.perf_counter()

        for g in range(num_games):
            seat_names = [agent_names[(g + s) % PLAYERS] for s in range(PLAYERS)]
            seats = [agent_pool[name] for name in seat_names]

            env.reset(seed=seed + g)
            while not env.done:
                p = env.current_player
                dice = env.roll_dice()
                valid = env.get_valid_actions(dice=dice)

                t0 = time.perf_counter()
                action = seats[p].select_action(env, valid)
                decision_time[seat_names[p]] += time.perf_counter() - t0
                decision_count[seat_names[p]] += 1

                env.step(action, dice=dice)

            if env.winner is not None:
                winner_name = seat_names[env.winner]
                wins[winner_name] += 1
                total_turns_when_won[winner_name] += env.turn_count
                game_writer.writerow([g + 1, winner_name, env.winner, env.turn_count])
            else:
                truncated_games += 1
                game_writer.writerow([g + 1, "Truncated", -1, env.turn_count])

            if (g + 1) % 100 == 0:
                print(f"  Completed {g + 1}/{num_games} games ({time.perf_counter() - t_start:.1f}s)")

    print("\n=== 4-WAY TOURNAMENT RESULTS ===")
    print(f"{'Agent':<18} {'Wins':>6} {'WinRate':>9} {'AvgWinTurns':>13} {'AvgMove(ms)':>13}")
    print("-" * 63)

    with open(summary_path, "w", newline="") as sf:
        sum_writer = csv.writer(sf)
        sum_writer.writerow(["agent", "games", "wins", "win_rate_pct", "avg_win_turns", "avg_move_ms"])

        for name in agent_names:
            w = wins[name]
            wr = 100.0 * w / num_games
            avg_turns = (total_turns_when_won[name] / w) if w > 0 else 0.0
            avg_ms = (1000.0 * decision_time[name] / decision_count[name]) if decision_count[name] > 0 else 0.0

            print(f"{name:<18} {w:>6} {wr:>8.2f}% {avg_turns:>13.1f} {avg_ms:>13.3f}")
            sum_writer.writerow([name, num_games, w, round(wr, 2), round(avg_turns, 1), round(avg_ms, 4)])

    if truncated_games > 0:
        print(f"Truncated games: {truncated_games}")
    print(f"\nSaved benchmark logs to {summary_path} and {games_path}")


if __name__ == "__main__":
    run_benchmark(num_games=400)