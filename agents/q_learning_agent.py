import os
import pickle
import random
from agents.base_agent import BaseAgent
from agents.heuristics import _opponent_capture_threats
from env.board import (
    BASE,
    END_OF_TRACK,
    FINISHED,
    PLAYERS,
    is_safe,
    to_global_pos,
)
from env.ludo_env import BLOCK_ACTION_OFFSET, LudoEnv


def _zone_bucket(pos: int) -> int:
    if pos == BASE:
        return 0
    if pos <= 17:
        return 1
    if pos <= 35:
        return 2
    if pos <= END_OF_TRACK:
        return 3
    return 4


def _is_tile_threatened(env: LudoEnv, player: int, rel_pos: int) -> bool:
    if rel_pos == BASE or rel_pos > END_OF_TRACK:
        return False
    g = to_global_pos(player, rel_pos)
    if g is None or is_safe(g):
        return False
    if env.allow_blocks:
        same_tile = sum(1 for p_pos in env.positions[player] if to_global_pos(player, p_pos) == g)
        if same_tile >= 2:
            return False
    return _opponent_capture_threats(env, player, g) > 0


def extract_feature_key(env: LudoEnv, player: int, action: int) -> tuple:
    """Compact tactical feature tuple for (state, action) Q-table indexing."""
    dice = env.current_dice or 0
    is_block = int(action >= BLOCK_ACTION_OFFSET)
    tok = action - BLOCK_ACTION_OFFSET if is_block else action
    old_pos = env.positions[player][tok]
    was_threatened = int(_is_tile_threatened(env, player, old_pos))

    sim = env.clone()
    prev_opp_base = sum(
        1 for opp in range(PLAYERS) if opp != player for p_pos in sim.positions[opp] if p_pos == BASE
    )
    sim.step(action, dice=dice)
    new_opp_base = sum(
        1 for opp in range(PLAYERS) if opp != player for p_pos in sim.positions[opp] if p_pos == BASE
    )

    new_pos = sim.positions[player][tok]
    caused_capture = int(new_opp_base > prev_opp_base)
    reached_home = int(new_pos == FINISHED)
    earned_extra_turn = int(not sim.done and sim.current_player == player)

    if new_pos == FINISHED or new_pos > END_OF_TRACK:
        landing_safety = 2  # Immune in home stretch / finished
    else:
        g_new = to_global_pos(player, new_pos)
        same_tile = sum(1 for p_pos in sim.positions[player] if to_global_pos(player, p_pos) == g_new)
        if is_safe(g_new) or (sim.allow_blocks and same_tile >= 2):
            landing_safety = 2
        elif _is_tile_threatened(sim, player, new_pos):
            landing_safety = 0
        else:
            landing_safety = 1

    escaped_danger = int(was_threatened == 1 and landing_safety >= 1)
    finished_count = sum(1 for p_pos in env.positions[player] if p_pos == FINISHED)
    base_count = sum(1 for p_pos in env.positions[player] if p_pos == BASE)

    return (
        _zone_bucket(old_pos),
        is_block,
        caused_capture,
        reached_home,
        earned_extra_turn,
        landing_safety,
        escaped_danger,
        finished_count,
        base_count,
    )


class QLearningAgent(BaseAgent):
    """Tabular Q-Learning agent over tactical state-action abstractions."""

    def __init__(
        self,
        alpha: float = 0.15,
        gamma: float = 0.95,
        epsilon: float = 0.0,
        seed: int | None = None,
        name: str = "QLearning",
    ) -> None:
        super().__init__(name=name)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q_table: dict[tuple, float] = {}

    def get_q(self, key: tuple) -> float:
        return self.q_table.get(key, 0.0)

    def select_action(self, env: LudoEnv, valid_actions: list[int]) -> int | None:
        if not valid_actions:
            return None
        if len(valid_actions) == 1:
            return valid_actions[0]

        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            return self.rng.choice(valid_actions)

        player = env.current_player
        best_q = float("-inf")
        best_actions: list[int] = []

        for action in valid_actions:
            key = extract_feature_key(env, player, action)
            q_val = self.get_q(key)
            if q_val > best_q + 1e-9:
                best_q = q_val
                best_actions = [action]
            elif abs(q_val - best_q) <= 1e-9:
                best_actions.append(action)

        return self.rng.choice(best_actions)

    def update(
        self,
        feature_key: tuple,
        reward: float,
        next_env: LudoEnv,
        player: int,
        done: bool,
    ) -> None:
        """Tabular Q-Learning TD update using expected max-Q over next dice roll."""
        current_q = self.get_q(feature_key)

        if done:
            target = reward
        elif next_env.current_player == player:
            # Player earned an extra turn -> average max-Q across next roll 1..6
            expected_next_q = 0.0
            for roll in range(1, 7):
                valid_next = next_env.get_valid_actions(player=player, dice=roll)
                if valid_next:
                    sim = next_env.clone()
                    sim.current_dice = roll
                    max_q = max(
                        self.get_q(extract_feature_key(sim, player, a))
                        for a in valid_next
                    )
                    expected_next_q += max_q / 6.0
            target = reward + self.gamma * expected_next_q
        else:
            # Turn passed to opponents -> bootstrap from next roll expectation
            expected_next_q = 0.0
            for roll in range(1, 7):
                valid_next = next_env.get_valid_actions(player=player, dice=roll)
                if valid_next:
                    sim = next_env.clone()
                    sim.current_player = player
                    sim.current_dice = roll
                    max_q = max(
                        self.get_q(extract_feature_key(sim, player, a))
                        for a in valid_next
                    )
                    expected_next_q += max_q / 6.0
            target = reward + (self.gamma ** 2) * expected_next_q

        self.q_table[feature_key] = current_q + self.alpha * (target - current_q)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self.q_table, f)

    def load(self, filepath: str) -> None:
        with open(filepath, "rb") as f:
            self.q_table = pickle.load(f)