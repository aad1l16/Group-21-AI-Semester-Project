import random
from agents.base_agent import BaseAgent
from agents.heuristics import evaluate_state
from env.ludo_env import LudoEnv


class ExpectimaxAgent(BaseAgent):
    """Stochastic Expectimax search agent over dice chance nodes (1..6)."""

    def __init__(
        self,
        depth: int = 1,
        seed: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or f"Expectimax(d={depth})")
        if depth < 1:
            raise ValueError("Expectimax depth must be >= 1")
        self.depth = depth
        self.rng = random.Random(seed)

    def select_action(self, env: LudoEnv, valid_actions: list[int]) -> int | None:
        if not valid_actions:
            return None
        if len(valid_actions) == 1:
            return valid_actions[0]

        root_player = env.current_player
        dice = env.current_dice
        best_score = float("-inf")
        best_actions: list[int] = []

        for action in valid_actions:
            sim = env.clone()
            sim.step(action, dice=dice)
            score = self._chance_node(sim, root_player, remaining_depth=self.depth)

            if score > best_score + 1e-9:
                best_score = score
                best_actions = [action]
            elif abs(score - best_score) <= 1e-9:
                best_actions.append(action)

        return self.rng.choice(best_actions)

    def _chance_node(self, env: LudoEnv, root_player: int, remaining_depth: int) -> float:
        """Expected value over all 6 equally likely dice rolls."""
        if env.done or remaining_depth <= 0:
            return evaluate_state(env, root_player)

        expected_value = 0.0
        for roll in range(1, 7):
            sim = env.clone()
            sim.current_dice = roll
            valid = sim.get_valid_actions(dice=roll)

            if not valid:
                # Forfeit (3rd 6) or pass
                sim.step(None, dice=roll)
                val = evaluate_state(sim, root_player)
            elif sim.current_player == root_player:
                # Extra turn for root_player -> MAX node
                val = self._max_node(sim, root_player, valid, remaining_depth - 1)
            else:
                # Next opponent's turn -> adversarial MIN node (worst-case counter-move)
                val = self._min_node(sim, root_player, valid, remaining_depth - 1)

            expected_value += val / 6.0

        return expected_value

    def _max_node(
        self,
        env: LudoEnv,
        root_player: int,
        valid_actions: list[int],
        remaining_depth: int,
    ) -> float:
        best = float("-inf")
        dice = env.current_dice
        for action in valid_actions:
            sim = env.clone()
            sim.step(action, dice=dice)
            if remaining_depth > 0 and not sim.done:
                score = self._chance_node(sim, root_player, remaining_depth)
            else:
                score = evaluate_state(sim, root_player)
            if score > best:
                best = score
        return best

    def _min_node(
        self,
        env: LudoEnv,
        root_player: int,
        valid_actions: list[int],
        remaining_depth: int,
    ) -> float:
        worst = float("inf")
        dice = env.current_dice
        for action in valid_actions:
            sim = env.clone()
            sim.step(action, dice=dice)
            if remaining_depth > 0 and not sim.done:
                score = self._chance_node(sim, root_player, remaining_depth)
            else:
                score = evaluate_state(sim, root_player)
            if score < worst:
                worst = score
        return worst