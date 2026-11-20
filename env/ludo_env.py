# env/ludo_env.py
"""Headless 4-player Ludo environment.

Turn protocol (the caller owns the dice):
    env.roll_dice()                      # or pass dice= to step()
    actions = env.get_valid_actions()    # see "Actions" below
    state, reward, done, info = env.step(action)   # action=None if no moves

Actions (8 in total):
    0..3   move token t alone by the full roll
    4..7   move token (a - 4) TOGETHER with another token on its square, as a
           block: each moves half the roll, only on even rolls. The partner is
           whichever other token shares the square (they are interchangeable).
    Tokens on the same square are interchangeable, so get_valid_actions() lists
    only one action per (square, single/block). Passing an equivalent token index
    to step() is accepted and mapped to the listed action.

Standard rules:
    * A 6 is needed to leave base.
    * Exact roll needed to land on FINISHED.
    * Capture on the shared track unless the tile is safe (start/star tiles).
    * Extra turn on: a 6, a capture (optional), reaching home (optional).
    * Third consecutive 6 forfeits the turn.

House rules (OFF by default; enable in the constructor):
    * require_capture_to_enter_home: a player must have captured at least one
      opponent token before any of their tokens may enter the home column.
    * allow_blocks (captures apply on shared-track tiles only; safe tiles have
      no captures; the home column is private, so nothing is captured there):
        - A block is exactly 2 tokens of one player on the same square. Any such
          pair, including one in the home column, may move together (even roll,
          half each) or its tokens may move independently - the player chooses.
        - Opponents may land on or pass through a block but cannot capture it.
        - Tokens capture tokens, blocks capture blocks: a loose token
          (odd one out) is captured by any arriving opponent token; blocks are
          captured only by an opponent who arrives and ends up with a block
          on that tile (including a block moving there as a pair).
        - If a block is broken while an opponent shares the tile, the token
          left behind is captured (the opponent gets capture credit).

Reward: +1 for the winner, 0 otherwise. Shape rewards in agents/wrappers
using the richer `info` dict.
"""

import random

from .board import (
    PLAYERS,
    GITIYAN_PER_PLAYER,
    BASE,
    START_OF_TRACK,
    END_OF_TRACK,
    FINISHED,
    to_global_pos,
    is_safe,
)

BLOCK_ACTION_OFFSET = GITIYAN_PER_PLAYER
NUM_ACTIONS = 2 * GITIYAN_PER_PLAYER      # 4 single-token + 4 block actions


def block_action(token: int) -> int:
    """Action number that moves `token` together with another token on its square."""
    return BLOCK_ACTION_OFFSET + token


class LudoEnv:
    def __init__(
        self,
        seed: int | None = None,
        extra_turn_on_capture: bool = True,
        extra_turn_on_home: bool = True,
        require_capture_to_enter_home: bool = False,
        allow_blocks: bool = False,
        max_turns: int = 20000,
    ) -> None:
        self.rng = random.Random(seed)
        self.extra_turn_on_capture = extra_turn_on_capture
        self.extra_turn_on_home = extra_turn_on_home
        self.require_capture_to_enter_home = require_capture_to_enter_home
        self.allow_blocks = allow_blocks
        self.max_turns = max_turns
        self.reset()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng.seed(seed)
        self.positions: list[list[int]] = [
            [BASE] * GITIYAN_PER_PLAYER for _ in range(PLAYERS)
        ]
        self.has_captured: list[bool] = [False] * PLAYERS
        self.current_player: int = 0
        self.consecutive_sixes: int = 0
        self.current_dice: int | None = None
        self.done: bool = False
        self.winner: int | None = None
        self.turn_count: int = 0
        return self.get_state()

    # ------------------------------------------------------------------
    # Dice and legal moves
    # ------------------------------------------------------------------
    def roll_dice(self) -> int:
        self.current_dice = self.rng.randint(1, 6)
        return self.current_dice

    def _forfeits(self, dice: int) -> bool:
        """Third 6 in a row loses the turn."""
        return dice == 6 and self.consecutive_sixes >= 2

    def _tokens_on(self, global_tile: int) -> dict[int, list[int]]:
        """player -> token indices currently on a shared-track tile."""
        here: dict[int, list[int]] = {}
        for p in range(PLAYERS):
            toks = [t for t, pos in enumerate(self.positions[p])
                    if to_global_pos(p, pos) == global_tile]
            if toks:
                here[p] = toks
        return here

    def _illegal_home_entry(self, player: int, old: int, new: int) -> bool:
        """House rule: no entering the home column before making a capture."""
        return (self.require_capture_to_enter_home and not self.has_captured[player] and old != BASE and old <= END_OF_TRACK < new)

    def _target(self, player: int, token: int, dice: int) -> int | None:
        """Relative position after a single-token move, or None if illegal."""
        pos = self.positions[player][token]
        if pos == BASE:
            new = 0 if dice == 6 else None
        elif pos == FINISHED or pos + dice > FINISHED:
            new = None
        else:
            new = pos + dice
        if new is None or self._illegal_home_entry(player, pos, new):
            return None
        return new

    def _pair_target(self, player: int, pair: tuple[int, int], dice: int) -> int | None:
        """Relative position after moving a block together, or None if illegal.

        Needs allow_blocks, an even roll, and both tokens on the same square
        (shared track or home column, not base, not already finished).
        Each token moves dice // 2.
        """
        if not self.allow_blocks or dice % 2:
            return None
        a, b = pair
        pa, pb = self.positions[player][a], self.positions[player][b]
        if pa != pb or not (START_OF_TRACK <= pa < FINISHED):
            return None
        new = pa + dice // 2
        if new > FINISHED or self._illegal_home_entry(player, pa, new):
            return None
        return new

    def _action_tokens(self, player: int, action: int) -> tuple[int, ...] | None:
        """Tokens an action moves: (t,) alone, or (a, b) for a block.
        A block action pairs the token with another token on its square;
        None if there is no partner."""
        if action < BLOCK_ACTION_OFFSET:
            return (action,)
        t = action - BLOCK_ACTION_OFFSET
        pos = self.positions[player][t]
        for u in range(GITIYAN_PER_PLAYER):
            if u != t and self.positions[player][u] == pos:
                return (min(t, u), max(t, u))
        return None

    def _action_target(self, player: int, action: int, dice: int) -> int | None:
        toks = self._action_tokens(player, action)
        if toks is None:
            return None
        if len(toks) == 1:
            return self._target(player, toks[0], dice)
        return self._pair_target(player, toks, dice)

    def get_valid_actions(
        self, player: int | None = None, dice: int | None = None
    ) -> list[int]:
        if self.done:
            return []
        p = self.current_player if player is None else player
        d = self.current_dice if dice is None else dice
        # consecutive_sixes belongs to current_player; it must not block lookahead
        # queries about other players
        if d is None or (p == self.current_player and self._forfeits(d)):
            return []
        # Tokens on the same square are interchangeable, so list only one
        # action per distinct (square, single/block) instead of one per token.
        seen: set[tuple[int, int]] = set()
        actions: list[int] = []
        for a in range(NUM_ACTIONS):
            if self._action_target(p, a, d) is None:
                continue
            key = self._action_key(p, a)
            if key not in seen:
                seen.add(key)
                actions.append(a)
        return actions

    def _action_key(self, player: int, action: int) -> tuple[int, int]:
        """Identifies what an action does: (tokens moved, square they move from)."""
        toks = self._action_tokens(player, action)
        return (len(toks), self.positions[player][toks[0]])

    def _equivalent_action(
        self, player: int, action: int, dice: int, valid: list[int]
    ) -> int | None:
        """Map a legal-but-merged action to the listed action that does the same
        thing (e.g. token 3 in base -> token 0 in base). None if truly illegal."""
        if not (isinstance(action, int)
                and 0 <= action < NUM_ACTIONS):
            return None
        if self._action_target(player, action, dice) is None:
            return None
        key = self._action_key(player, action)
        return next((v for v in valid if self._action_key(player, v) == key), None)

    # ------------------------------------------------------------------
    # Captures
    # ------------------------------------------------------------------
    def _resolve_arrival(self, player: int, new_rel: int) -> list[tuple[int, int]]:
        """Captures caused by `player` arriving on a tile. Returns (player, token) pairs."""
        g = to_global_pos(player, new_rel)
        if g is None or is_safe(g):
            return []
        here = self._tokens_on(g)

        captured: list[tuple[int, int]] = []
        forms_block = len(here.get(player, [])) >= 2
        for opp, toks in here.items():
            if opp == player:
                continue
            if not self.allow_blocks or forms_block:
                k = len(toks)        # standard rules, or a block arrives: capture everything
            else:
                k = len(toks) % 2    # a lone token captures only the loose token
            captured += [(opp, t) for t in sorted(toks)[len(toks) - k:]]

        for opp, t in captured:
            self.positions[opp][t] = BASE
        return captured

    def _resolve_break(self, player: int, old_rel: int) -> list[tuple[int, int]]:
        """A token left alone on an unsafe tile shared with opponents is captured."""
        if not self.allow_blocks:
            return []
        g = to_global_pos(player, old_rel)
        if g is None or is_safe(g):
            return []
        here = self._tokens_on(g)
        mine = sorted(here.get(player, []))
        opponents = [o for o in here if o != player]
        if len(mine) % 2 == 0 or not opponents:
            return []
        lost = mine[-1]
        self.positions[player][lost] = BASE
        for o in opponents:
            self.has_captured[o] = True
        return [(player, lost)]

    # ------------------------------------------------------------------
    # Turn handling
    # ------------------------------------------------------------------
    def _end_turn(self) -> None:
        self.consecutive_sixes = 0
        self.current_dice = None
        self.current_player = (self.current_player + 1) % PLAYERS

    def step(self, action: int | None, dice: int | None = None ) -> tuple[dict, float, bool]:
        
        
        if self.done:
            return self.get_state(), 0.0, True

        previous_dice = self.current_dice
        d = dice if dice is not None else self.current_dice
        if d is None:
            d = self.roll_dice()
        self.current_dice = d

        p = self.current_player
        self.turn_count += 1

        if self._forfeits(d):
            self._end_turn()
            return self._finish_step()

        valid = self.get_valid_actions(p, d)
        if not valid:
            self._end_turn()
            return self._finish_step()

        if action not in valid:
            action = self._equivalent_action(p, action, d, valid)
            if action is None:
                self.turn_count -= 1  # illegal call does not consume a turn
                if dice is not None:  # ...nor leave the passed-in roll behind
                    self.current_dice = previous_dice
                raise ValueError(
                    f"Invalid action for player {p}, dice {d}. Valid: {valid}"
                )

        tokens = self._action_tokens(p, action)
        old = self.positions[p][tokens[0]]
        new = self._action_target(p, action, d)
        for t in tokens:
            self.positions[p][t] = new

        captured = self._resolve_arrival(p, new)
        if captured:
            self.has_captured[p] = True
        self._resolve_break(p, old)
        reached_home = new == FINISHED

        if all(pos == FINISHED for pos in self.positions[p]):
            self.done = True
            self.winner = p
            return self.get_state(), 1.0, True

        extra = (
            d == 6
            or (self.extra_turn_on_capture and bool(captured))
            or (self.extra_turn_on_home and reached_home)
        )

        if extra:
            self.consecutive_sixes = self.consecutive_sixes + 1 if d == 6 else 0
            self.current_dice = None
        else:
            self._end_turn()
        return self._finish_step()

    def _finish_step(self) -> tuple[dict, float, bool]:
        if self.turn_count >= self.max_turns and not self.done:
            self.done = True
        return self.get_state(), 0.0, self.done

    # ------------------------------------------------------------------
    # Observation, copying
    # ------------------------------------------------------------------
    def get_state(self) -> dict:
        return {
            "positions": [row[:] for row in self.positions],
            "has_captured": self.has_captured[:],
            "current_player": self.current_player,
            "consecutive_sixes": self.consecutive_sixes,
            "current_dice": self.current_dice,
            "done": self.done,
            "winner": self.winner,
        }

    def clone(self) -> "LudoEnv":
        """Independent copy for tree search."""
        c = LudoEnv.__new__(LudoEnv)
        c.rng = random.Random()
        c.extra_turn_on_capture = self.extra_turn_on_capture
        c.extra_turn_on_home = self.extra_turn_on_home
        c.require_capture_to_enter_home = self.require_capture_to_enter_home
        c.allow_blocks = self.allow_blocks
        c.max_turns = self.max_turns
        c.positions = [row[:] for row in self.positions]
        c.has_captured = self.has_captured[:]
        c.current_player = self.current_player
        c.consecutive_sixes = self.consecutive_sixes
        c.current_dice = self.current_dice
        c.done = self.done
        c.winner = self.winner
        c.turn_count = self.turn_count
        return c