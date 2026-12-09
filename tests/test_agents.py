import os
import tempfile
import unittest

from agents.expectimax_agent import ExpectimaxAgent
from agents.greedy_agent import GreedyAgent
from agents.q_learning_agent import QLearningAgent, extract_feature_key
from agents.random_agent import RandomAgent
from env.board import FINISHED
from env.ludo_env import LudoEnv


class TestAgents(unittest.TestCase):
    def test_all_agents_return_legal_actions(self):
        env = LudoEnv(seed=42)
        env.positions[0] = [0, 10, 25, -1]
        env.positions[1] = [14, 30, -1, -1]
        env.current_dice = 4
        valid = env.get_valid_actions(dice=4)

        agents = [
            RandomAgent(seed=1),
            GreedyAgent(seed=2),
            ExpectimaxAgent(depth=1, seed=3),
            QLearningAgent(seed=4),
        ]
        for agent in agents:
            action = agent.select_action(env, valid)
            self.assertIn(action, valid)
            self.assertIsNone(agent.select_action(env, []))

    def test_greedy_prefers_capture_over_idle_move(self):
        env = LudoEnv(seed=42)
        # P0 token 0 at rel 5 -> dice 2 lands on rel 7 (global 7, unsafe)
        # P1 token 0 at rel 46 -> global (13 + 46) % 52 = 7
        env.positions[0] = [5, 20, -1, -1]
        env.positions[1] = [46, -1, -1, -1]
        env.current_dice = 2

        greedy = GreedyAgent(seed=1)
        valid = env.get_valid_actions(dice=2)
        self.assertEqual(greedy.select_action(env, valid), 0)

    def test_q_learning_update_and_serialization(self):
        env = LudoEnv(seed=42)
        env.positions[0][0] = 0
        env.current_dice = 4
        valid = env.get_valid_actions(dice=4)

        agent = QLearningAgent(alpha=0.5, gamma=0.9, epsilon=0.0, seed=1)
        key = extract_feature_key(env, 0, valid[0])
        _, _, done = env.step(valid[0], dice=4)
        agent.update(key, reward=1.0, next_env=env, player=0, done=done)
        self.assertGreater(agent.get_q(key), 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_q.pkl")
            agent.save(path)
            loaded = QLearningAgent()
            loaded.load(path)
            self.assertEqual(loaded.get_q(key), agent.get_q(key))

    def test_four_agent_full_match(self):
        env = LudoEnv(seed=99)
        agents = [
            ExpectimaxAgent(depth=1, seed=10),
            GreedyAgent(seed=20),
            QLearningAgent(epsilon=0.1, seed=30),
            RandomAgent(seed=40),
        ]
        while not env.done:
            dice = env.roll_dice()
            valid = env.get_valid_actions(dice=dice)
            action = agents[env.current_player].select_action(env, valid)
            env.step(action, dice=dice)

        self.assertIn(env.winner, [0, 1, 2, 3])
        self.assertTrue(all(pos == FINISHED for pos in env.positions[env.winner]))


if __name__ == "__main__":
    unittest.main()