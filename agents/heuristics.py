from env.board import (
    BASE,
    END_OF_TRACK,
    FINISHED,
    PLAYERS,
    is_safe,
    to_global_pos,
)
from env.ludo_env import LudoEnv


def _opponent_capture_threats(env: LudoEnv, player: int, global_tile: int) -> int:
    """Count opponent tokens that can land on `global_tile` with a single roll (1..6)."""
    threats = 0
    for opp in range(PLAYERS):
        if opp == player:
            continue
        for opp_pos in env.positions[opp]:
            if not (0 <= opp_pos <= END_OF_TRACK):
                continue
            for roll in range(1, 7):
                target_rel = opp_pos + roll
                if target_rel <= END_OF_TRACK and to_global_pos(opp, target_rel) == global_tile:
                    threats += 1
                    break
    return threats


def evaluate_state(env: LudoEnv, player: int) -> float:
    """Return a heuristic score estimating how favorable `env` is for `player`."""
    if env.done and env.winner is not None:
        return 10000.0 if env.winner == player else -10000.0

    friendly_counts: dict[int, int] = {}
    for pos in env.positions[player]:
        g = to_global_pos(player, pos)
        if g is not None:
            friendly_counts[g] = friendly_counts.get(g, 0) + 1

    my_score = 0.0
    for pos in env.positions[player]:
        if pos == FINISHED:
            my_score += 120.0
        elif pos == BASE:
            my_score -= 40.0
        elif pos > END_OF_TRACK:
            # Private home column (51..55): immune to capture and close to goal
            my_score += 65.0 + 1.5 * pos
        else:
            # Shared outer track (0..50)
            my_score += 1.2 * pos
            g = to_global_pos(player, pos)
            if g is not None:
                is_protected_block = env.allow_blocks and friendly_counts.get(g, 0) >= 2
                if is_safe(g):
                    my_score += 18.0
                elif is_protected_block:
                    my_score += 15.0
                else:
                    threats = _opponent_capture_threats(env, player, g)
                    if threats > 0:
                        danger_weight = 14.0 + 0.45 * pos
                        my_score -= 0.25 * threats * danger_weight

    # Penalize opponent progress so captures (resetting opponent to BASE) yield a large bonus
    opp_score = 0.0
    for opp in range(PLAYERS):
        if opp == player:
            continue
        for pos in env.positions[opp]:
            if pos == FINISHED:
                opp_score += 120.0
            elif pos == BASE:
                opp_score -= 40.0
            elif pos > END_OF_TRACK:
                opp_score += 65.0 + 1.5 * pos
            else:
                opp_score += 1.2 * pos

    return my_score - 0.35 * opp_score