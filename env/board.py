"""Token position encoding (relative to its owner):
    -1      in base
    0..50   on the 52-square track
    51..55  in the home column
    56      finished
    Starting global index for Players 0, 1, 2, 3: 0, 13, 26, 39
"""

PLAYERS = 4
GITIYAN_PER_PLAYER = 4
BASE = -1
START_OF_TRACK = 0
END_OF_TRACK = 50
HOME_COLUMN = 51
FINISHED = 56
START_OFFSETS = (0, 13, 26, 39)
#includes starting tiles and star tiles for all players (same for all players so global): 
SAFE_TILES = frozenset({0, 8, 13, 21, 26, 34, 39, 47})


def to_global_pos(player_id: int, rel_pos: int) -> int | None:
    """
    Converts a player's relative token position to a global position.
    Returns None if the token is in the base or in its private home column / finished.
    """
    if START_OF_TRACK <= rel_pos <= END_OF_TRACK:
        return (START_OFFSETS[player_id] + rel_pos) % 52
    return None


def is_safe(global_pos: int | None) -> bool:
    if global_pos is None:
        return True
    return global_pos in SAFE_TILES