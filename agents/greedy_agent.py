import random
from agents.base_agent import BaseAgent
from agents.heuristics import evaluate_state
from env.ludo_env import LudoEnv


class GreedyAgent(BaseAgent):
    """1-step lookahead agent that maximizes immediate board evaluation."""

    def __init__(self, seed: int | None = None, name: str = "Greedy") -> None:
        super().__init__(name=name)
        self.rng = random.Random(seed)

    def select_action(self, env: LudoEnv, valid_actions: list[int]) -> int | None:
        if not valid_actions:
            return None
        if len(valid_actions) == 1:
            return valid_actions[0]

        player = env.current_player
        dice = env.current_dice
        best_score = float("-inf")
        best_actions: list[int] = []

        for action in valid_actions:
            sim = env.clone()
            sim.step(action, dice=dice)
            score = evaluate_state(sim, player)
            if not sim.done and sim.current_player == player:
                score += 10.0  # Bonus for earning an immediate extra turn

            if score > best_score + 1e-9:
                best_score = score
                best_actions = [action]
            elif abs(score - best_score) <= 1e-9:
                best_actions.append(action)

        return self.rng.choice(best_actions)