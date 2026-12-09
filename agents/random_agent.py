import random
from agents.base_agent import BaseAgent
from env.ludo_env import LudoEnv


class RandomAgent(BaseAgent):
    """Baseline agent that selects uniformly at random from valid actions."""

    def __init__(self, seed: int | None = None, name: str = "Random") -> None:
        super().__init__(name=name)
        self.rng = random.Random(seed)

    def select_action(self, env: LudoEnv, valid_actions: list[int]) -> int | None:
        if not valid_actions:
            return None
        return self.rng.choice(valid_actions)