import unittest

from env.board import BASE, END_OF_TRACK, FINISHED, SAFE_TILES, is_safe, to_global_pos
from env.ludo_env import LudoEnv, block_action


class TestLudoEnv(unittest.TestCase):
    # ------------------------------------------------------------------
    # Board tests
    # ------------------------------------------------------------------
    def test_board_wrap_and_safe_tiles(self):
        self.assertIsNone(to_global_pos(0, -1))
        self.assertEqual(to_global_pos(0, 0), 0)
        self.assertEqual(to_global_pos(1, 0), 13)
        self.assertEqual(to_global_pos(2, 0), 26)
        self.assertEqual(to_global_pos(3, 0), 39)
        self.assertEqual(to_global_pos(3, 15), (39 + 15) % 52)
        self.assertEqual(to_global_pos(0, END_OF_TRACK), 50)
        self.assertIsNone(to_global_pos(0, 51))
        self.assertIsNone(to_global_pos(0, 55))
        self.assertIsNone(to_global_pos(0, FINISHED))

        for tile in SAFE_TILES:
            self.assertTrue(is_safe(tile))
        self.assertTrue(is_safe(None))
        self.assertFalse(is_safe(1))
        self.assertFalse(is_safe(7))
        self.assertFalse(is_safe(12))

    # ------------------------------------------------------------------
    # Core turn & movement tests
    # ------------------------------------------------------------------
    def test_no_moves_from_base_passes_turn(self):
        env = LudoEnv(seed=42)
        self.assertEqual(env.get_valid_actions(player=0, dice=3), [])
        _, reward, done = env.step(None, dice=3)
        self.assertFalse(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(env.current_player, 1)
        self.assertIsNone(env.current_dice)
        self.assertEqual(env.consecutive_sixes, 0)

    def test_six_leaves_base_and_grants_extra_turn(self):
        env = LudoEnv(seed=42)
        valid = env.get_valid_actions(player=0, dice=6)
        self.assertEqual(valid, [0])

        _, reward, done = env.step(0, dice=6)
        self.assertFalse(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(env.positions[0][0], 0)
        self.assertEqual(env.current_player, 0)
        self.assertIsNone(env.current_dice)
        self.assertEqual(env.consecutive_sixes, 1)

    def test_exact_roll_needed_to_finish_and_win(self):
        env = LudoEnv(seed=42)
        env.positions[0] = [FINISHED, FINISHED, FINISHED, 54]

        # Overshoot (54 + 3 = 57 > 56) is illegal -> no valid moves -> turn passes
        self.assertEqual(env.get_valid_actions(player=0, dice=3), [])
        env.step(None, dice=3)
        self.assertEqual(env.positions[0][3], 54)
        self.assertEqual(env.current_player, 1)

        # Pass turns back to player 0 and land on FINISHED with exact roll (54 + 2 = 56)
        for _ in range(3):
            env.step(None, dice=1)
        self.assertEqual(env.current_player, 0)
        _, reward, done = env.step(3, dice=2)
        self.assertTrue(done)
        self.assertEqual(reward, 1.0)
        self.assertEqual(env.winner, 0)
        self.assertEqual(env.positions[0], [FINISHED] * 4)

    def test_third_six_forfeits_turn(self):
        env = LudoEnv(seed=42)
        env.step(None, dice=3)  # player 0 has no moves -> turn passes to player 1
        env.positions[1][0] = 0

        env.step(0, dice=6)  # player 1: sixes=1, extra turn
        env.step(0, dice=6)  # player 1: sixes=2, extra turn
        _, reward, done = env.step(0, dice=6)  # player 1: third 6 forfeits!

        self.assertFalse(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(env.current_player, 2)
        self.assertEqual(env.consecutive_sixes, 0)
        self.assertEqual(env.positions[1][0], 12)

    def test_action_equivalence_and_invalid_action_rollback(self):
        env = LudoEnv(seed=42)
        # All 4 tokens in BASE -> only 1 canonical action listed, though 0..3 are equivalent
        valid = env.get_valid_actions(player=0, dice=6)
        self.assertEqual(valid, [0])

        # Passing equivalent token 2 maps to token 0
        env.step(2, dice=6)
        self.assertEqual(env.positions[0][0], 0)
        self.assertEqual(env.positions[0][2], BASE)

        # Now on player 0's extra turn: set explicit dice=4 and test invalid block action 4
        env.current_dice = 4
        turns_before = env.turn_count
        with self.assertRaises(ValueError):
            env.step(block_action(0), dice=4)
        self.assertEqual(env.turn_count, turns_before)
        self.assertEqual(env.current_dice, 4)

    def test_max_turns_terminates_without_winner(self):
        env = LudoEnv(seed=42, max_turns=3)
        for _ in range(3):
            _, reward, done = env.step(None, dice=1)
            self.assertEqual(reward, 0.0)
        self.assertTrue(done)
        self.assertIsNone(env.winner)

    # ------------------------------------------------------------------
    # Captures & extra-turn flags
    # ------------------------------------------------------------------
    def test_capture_on_unsafe_tile_and_extra_turn_flags(self):
        env = LudoEnv(seed=42, extra_turn_on_capture=False, extra_turn_on_home=False)
        # Player 0 at rel_pos=1 moves by 2 -> rel_pos=3 (global 3, unsafe)
        env.positions[0][0] = 1
        # Player 1 token at rel_pos=16 -> global (13 + 16) % 52 = 29 (not 3)
        # Player 2 token at rel_pos=29 -> global (26 + 29) % 52 = 3 (target)
        env.positions[2][0] = 29

        env.step(0, dice=2)
        self.assertEqual(env.positions[0][0], 3)
        self.assertEqual(env.positions[2][0], BASE)
        self.assertTrue(env.has_captured[0])
        # extra_turn_on_capture=False and dice=2 -> turn advances to player 1
        self.assertEqual(env.current_player, 1)

    def test_no_capture_on_safe_tile(self):
        env = LudoEnv(seed=42)
        # Global 8 is in SAFE_TILES; player 0 at rel_pos=4 + dice=4 -> rel_pos=8 (global 8)
        env.positions[0][0] = 4
        # Player 1 at rel_pos=47 -> global (13 + 47) % 52 = 8
        env.positions[1][0] = 47

        env.step(0, dice=4)
        self.assertEqual(env.positions[0][0], 8)
        self.assertEqual(env.positions[1][0], 47)
        self.assertFalse(env.has_captured[0])

    # ------------------------------------------------------------------
    # House rules
    # ------------------------------------------------------------------
    def test_require_capture_to_enter_home(self):
        env = LudoEnv(seed=42, require_capture_to_enter_home=True)
        env.positions[0][0] = 49
        # Moving to 50 is allowed; moving to 51 (home column) is blocked without a capture
        self.assertEqual(env.get_valid_actions(player=0, dice=1), [0])
        self.assertEqual(env.get_valid_actions(player=0, dice=2), [])

        env.has_captured[0] = True
        self.assertEqual(env.get_valid_actions(player=0, dice=2), [0])
        env.step(0, dice=2)
        self.assertEqual(env.positions[0][0], 51)

    def test_block_movement_and_capture_rules(self):
        env = LudoEnv(seed=42, allow_blocks=True)
        # Player 0 has a block at rel_pos=10 (global 10, unsafe)
        env.positions[0] = [10, 10, BASE, BASE]

        # Odd roll: block action not available
        valid_odd = env.get_valid_actions(player=0, dice=3)
        self.assertNotIn(block_action(0), valid_odd)

        # Even roll: block action available and moves both tokens by dice // 2 = 2 -> rel_pos=12
        valid_even = env.get_valid_actions(player=0, dice=4)
        self.assertIn(block_action(0), valid_even)
        env.step(block_action(0), dice=4)
        self.assertEqual(env.positions[0][0], 12)
        self.assertEqual(env.positions[0][1], 12)

    def test_lone_token_cannot_capture_block_but_captures_loose_token(self):
        env = LudoEnv(seed=42, allow_blocks=True)
        # Player 1 has 3 tokens on global 10 (rel_pos=49 for player 1: (13 + 49) % 52 = 10)
        env.positions[1] = [49, 49, 49, BASE]
        # Player 0 moves token 0 from rel_pos=8 to 10 (global 10)
        env.positions[0][0] = 8
        env.step(0, dice=2)

        # 3 opponent tokens -> 1 loose token captured (3 % 2 == 1), 2 remain as block
        self.assertEqual(env.positions[1].count(BASE), 2)
        self.assertEqual(env.positions[1].count(49), 2)
        self.assertTrue(env.has_captured[0])
        
        # Now reset player 0 to global 10 and test arriving with a block against player 2's block
        env.positions[0] = [10, 10, BASE, BASE]
        # Put player 2 block at global 14 (rel_pos=40 for player 2: (26 + 40) % 52 = 14)
        env.positions[2] = [40, 40, BASE, BASE]
        # Player 0 moves block from 10 by dice=8 (half=4) -> rel_pos=14 (global 14)
        env.current_player = 0
        env.current_dice = None
        env.consecutive_sixes = 0
        env.step(block_action(0), dice=8)
        self.assertEqual(env.positions[2][:2], [BASE, BASE])

    def test_block_break_captures_left_behind_token(self):
        env = LudoEnv(seed=42, allow_blocks=True)
        # Player 0 has two tokens at rel_pos=10 (global 10, unsafe)
        env.positions[0] = [10, 10, BASE, BASE]
        # Player 1 has a token at global 10 (rel_pos=49 for player 1: (13 + 49) % 52 = 10)
        env.positions[1] = [49, BASE, BASE, BASE]

        env.step(0, dice=1)
        self.assertEqual(env.positions[0][0], 11)
        self.assertEqual(env.positions[0][1], BASE)
        self.assertTrue(env.has_captured[1])

    # ------------------------------------------------------------------
    # Clone & random rollout invariants
    # ------------------------------------------------------------------
    def test_clone_is_independent(self):
        env = LudoEnv(seed=123, allow_blocks=True)
        env.positions[0][0] = 5
        cloned = env.clone()

        cloned.positions[0][0] = 30
        cloned.has_captured[0] = True
        cloned.current_player = 2
        cloned.step(None, dice=1)

        self.assertEqual(env.positions[0][0], 5)
        self.assertFalse(env.has_captured[0])
        self.assertEqual(env.current_player, 0)

    def test_random_rollout_invariants(self):
        allowed_positions = {BASE} | set(range(0, FINISHED + 1))
        for allow_blocks in (False, True):
            for req_cap in (False, True):
                env = LudoEnv(
                    seed=99,
                    allow_blocks=allow_blocks,
                    require_capture_to_enter_home=req_cap,
                    max_turns=250,
                )
                done = False
                while not done:
                    dice = env.roll_dice()
                    valid = env.get_valid_actions(dice=dice)
                    action = env.rng.choice(valid) if valid else None
                    _, reward, done = env.step(action, dice=dice)

                    self.assertIn(env.consecutive_sixes, (0, 1, 2))
                    for p_pos in env.positions:
                        for pos in p_pos:
                            self.assertIn(pos, allowed_positions)
                    if done and env.winner is not None:
                        self.assertEqual(reward, 1.0)
                        self.assertEqual(env.positions[env.winner], [FINISHED] * 4)


if __name__ == "__main__":
    unittest.main()