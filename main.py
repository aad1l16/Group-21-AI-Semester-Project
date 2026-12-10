import argparse

from experiments.benchmark import run_benchmark
from experiments.plot_results import generate_all_plots
from experiments.train_q_learning import train_q_learning
from ui.gui import LudoGUI, build_default_seats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS220 4-Player Ludo AI Terminal")
    parser.add_argument(
        "mode",
        nargs="?",
        default="menu",
        choices=["menu", "gui", "play", "train", "benchmark", "plot"],
        help="Mode: 'menu' (start screen), 'gui' (AI vs AI), 'play' (Human vs AI), 'train', 'benchmark', or 'plot'.",
    )
    parser.add_argument("--episodes", type=int, default=4000, help="Training episodes for Q-Learning.")
    parser.add_argument("--games", type=int, default=400, help="Number of tournament games for benchmark.")
    parser.add_argument("--delay", type=int, default=320, help="Initial milliseconds between AI moves.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "menu":
        LudoGUI(initial_screen="menu", step_delay_ms=args.delay, seed=args.seed).run()
    elif args.mode == "gui":
        seats = build_default_seats(human_seat=None)
        LudoGUI(initial_screen="game", seats=seats, step_delay_ms=args.delay, seed=args.seed).run()
    elif args.mode == "play":
        seats = build_default_seats(human_seat=0)
        LudoGUI(initial_screen="game", seats=seats, step_delay_ms=args.delay, seed=args.seed).run()
    elif args.mode == "train":
        train_q_learning(episodes=args.episodes, seed=args.seed)
    elif args.mode == "benchmark":
        run_benchmark(num_games=args.games, seed=args.seed)
    elif args.mode == "plot":
        generate_all_plots()


if __name__ == "__main__":
    main()