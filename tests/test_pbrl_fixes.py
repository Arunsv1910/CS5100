import unittest

import gymnasium as gym
import numpy as np
import torch

from pbrl.buffers import PreferenceDatabase, RolloutBuffer, Segment
from pbrl.models import PolicyNetwork, RewardNormalizer, RewardModelEnsemble, ValueNetwork
from pbrl.oracle import ensemble_active_pair, synthetic_oracle
from pbrl.ppo import compute_gae, ppo_update
from pbrl.trainer import (
    _mean_out_of_bounds_action_fraction, _prepare_continuous_action,
    _sample_heldout_pairs, _segment_pair_key, extract_segments_from_rollout,
)


class RewardNormalizerTest(unittest.TestCase):
    def test_normalizer_handles_scale_and_clip(self):
        normalizer = RewardNormalizer(clip=10.0)
        normalizer.update(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        normalized = normalizer.normalize_array(
            np.array([2.0, 20.0], dtype=np.float32)
        )
        self.assertEqual(normalized.shape, (2,))
        self.assertLessEqual(float(np.max(np.abs(normalized))), 10.0)


class PreferenceBufferTest(unittest.TestCase):
    def test_fifo_discards_oldest_preference(self):
        buffer = PreferenceDatabase(bounded=True, capacity=2)
        a = Segment(
            observations=np.zeros((25, 17), dtype=np.float32),
            actions=np.zeros((25, 6), dtype=np.float32),
            rewards=np.zeros(25, dtype=np.float32),
        )
        buffer.add(a, a, (1.0, 0.0))
        buffer.add(a, a, (0.0, 1.0))
        buffer.add(a, a, (0.5, 0.5))
        self.assertEqual(len(buffer), 2)
        self.assertEqual(buffer.data[0][2], (0.0, 1.0))
        self.assertEqual(buffer.data[1][2], (0.5, 0.5))

    def test_fifo_rejects_non_positive_capacity(self):
        with self.assertRaises(ValueError):
            PreferenceDatabase(bounded=True, capacity=0)

    def test_segments_use_true_rewards_not_ppo_rewards(self):
        rollout = RolloutBuffer()
        for i in range(4):
            rollout.store(
                np.full(17, i, dtype=np.float32),
                np.zeros(6, dtype=np.float32),
                0.0, -100.0, 0.0, 0.0
            )
        segments = extract_segments_from_rollout(
            rollout, true_rewards=np.array([1.0, 2.0, 3.0, 4.0]), seg_length=2
        )
        self.assertEqual(segments[0].rewards.tolist(), [1.0, 2.0])
        self.assertEqual(segments[1].rewards.tolist(), [3.0, 4.0])
        self.assertEqual(synthetic_oracle(segments[1], segments[0]), (1.0, 0.0))

    def test_segment_extraction_rejects_misaligned_true_rewards(self):
        rollout = RolloutBuffer()
        rollout.store(np.zeros(17), np.zeros(6), 0.0, -100.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            extract_segments_from_rollout(
                rollout, true_rewards=np.array([], dtype=np.float32), seg_length=1
            )

    def test_held_out_pairs_are_current_and_excluded_from_training(self):
        segments = [
            Segment(
                observations=np.full((25, 17), i, dtype=np.float32),
                actions=np.zeros((25, 6), dtype=np.float32),
                rewards=np.zeros(25, dtype=np.float32),
            )
            for i in range(5)
        ]
        excluded = {_segment_pair_key(segments[0], segments[1])}
        heldout = _sample_heldout_pairs(segments, excluded, count=3)
        self.assertEqual(len(heldout), 3)
        segment_ids = {id(segment) for segment in segments}
        self.assertTrue(all(id(a) in segment_ids and id(b) in segment_ids for a, b in heldout))
        self.assertTrue(all(_segment_pair_key(a, b) not in excluded for a, b in heldout))


class EnsembleTest(unittest.TestCase):
    def test_ensemble_returns_mean_and_disagreement(self):
        ensemble = RewardModelEnsemble(
            obs_dim=17, act_dim=6, num_models=3, hidden_dim=64
        )
        obs = torch.zeros(8, 17)
        act = torch.zeros(8, 6)
        mean, disagreement = ensemble(obs, act)
        self.assertEqual(mean.shape, (8,))
        self.assertEqual(disagreement.shape, (8,))
        self.assertTrue(torch.all(disagreement >= 0))

    def test_active_query_returns_distinct_segments(self):
        ensemble = RewardModelEnsemble(obs_dim=17, act_dim=6, num_models=3)
        segments = [
            Segment(
                observations=np.full((25, 17), i, dtype=np.float32),
                actions=np.zeros((25, 6), dtype=np.float32),
                rewards=np.zeros(25, dtype=np.float32),
            )
            for i in range(4)
        ]
        first, second = ensemble_active_pair(ensemble, segments)
        self.assertIsNot(first, second)


class BoundedPolicyTest(unittest.TestCase):
    def test_out_of_bounds_metric_is_inapplicable_for_discrete_actions(self):
        self.assertIsNone(_mean_out_of_bounds_action_fraction([]))
        self.assertEqual(_mean_out_of_bounds_action_fraction([0.25, 0.75]), 0.5)

    def test_action_clipping_can_be_disabled_and_reports_out_of_bounds_fraction(self):
        action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        sampled = np.array([1.5, -0.5], dtype=np.float32)

        unclipped, fraction = _prepare_continuous_action(
            sampled, action_space, clip_actions=False
        )
        clipped, clipped_fraction = _prepare_continuous_action(
            sampled, action_space, clip_actions=True
        )

        np.testing.assert_array_equal(unclipped, sampled)
        np.testing.assert_array_equal(clipped, [1.0, -0.5])
        self.assertEqual(fraction, 0.5)
        self.assertEqual(clipped_fraction, 0.5)

    def test_continuous_policy_actions_are_bounded_and_have_finite_log_prob(self):
        policy = PolicyNetwork(obs_dim=17, act_dim=6, continuous=True)
        dist = policy(torch.zeros(8, 17))
        actions = dist.sample()
        self.assertTrue(torch.all(actions >= -1.0))
        self.assertTrue(torch.all(actions <= 1.0))
        self.assertTrue(torch.isfinite(dist.log_prob(actions)).all())

    def test_plain_gaussian_policy_is_available_for_proposal_ab_test(self):
        policy = PolicyNetwork(obs_dim=17, act_dim=6, squash=False)
        dist = policy(torch.zeros(8, 17))
        self.assertIsInstance(dist, torch.distributions.Normal)

    def test_rollout_buffer_keeps_sampled_and_executed_actions_separate(self):
        buffer = RolloutBuffer()
        buffer.store(
            np.zeros(17), np.ones(6), 0.0, 0.0, 0.0, 0.0,
            policy_action=np.full(6, 2.0)
        )
        _, executed_actions, _, _, _, _ = buffer.get()
        policy_actions = buffer.get_policy_actions()
        self.assertTrue(np.all(executed_actions[0] == 1.0))
        self.assertTrue(np.all(policy_actions[0] == 2.0))

    def test_value_clipping_runs_with_old_values(self):
        policy = PolicyNetwork(obs_dim=4, act_dim=2, continuous=False)
        value_fn = ValueNetwork(obs_dim=4)
        policy_optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        value_optimizer = torch.optim.Adam(value_fn.parameters(), lr=1e-3)
        obs = np.zeros((8, 4), dtype=np.float32)
        actions = np.zeros((8, 1), dtype=np.float32)
        old_log_probs = np.zeros(8, dtype=np.float32)
        advantages = np.ones(8, dtype=np.float32)
        returns = np.ones(8, dtype=np.float32)
        old_values = np.zeros(8, dtype=np.float32)
        _, value_loss = ppo_update(
            policy, value_fn, policy_optimizer, value_optimizer,
            obs, actions, old_log_probs, advantages, returns,
            epochs=1, batch_size=8, old_values=old_values,
            value_clip_eps=0.2
        )
        self.assertTrue(np.isfinite(value_loss))


class GaeTest(unittest.TestCase):
    def test_gae_bootstraps_at_final_non_terminal_transition(self):
        rewards = np.zeros(3, dtype=np.float32)
        values = np.zeros(3, dtype=np.float32)
        dones = np.zeros(3, dtype=np.float32)
        advantages, returns = compute_gae(
            rewards, values, dones, bootstrap_value=10.0
        )
        self.assertEqual(advantages.shape, (3,))
        self.assertEqual(returns.shape, (3,))
        self.assertGreater(float(advantages[-1]), 0)


if __name__ == "__main__":
    unittest.main()
