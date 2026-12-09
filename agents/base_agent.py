from abc import ABC, abstractmethod
from env.ludo_env import LudoEnv


class BaseAgent(ABC):
    """Common interface for all Ludo AI agents."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def select_action(self, env: LudoEnv, valid_actions: list[int]) -> int | None:
        """Return a legal action from valid_actions, or None if no moves exist."""
        raise NotImplementedError