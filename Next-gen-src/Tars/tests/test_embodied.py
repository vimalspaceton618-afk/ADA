import importlib.util
from pathlib import Path
import tempfile
import unittest


HAS_EMBODIED_DEPS = bool(importlib.util.find_spec("numpy"))
HAS_TORCH = bool(importlib.util.find_spec("torch"))


@unittest.skipUnless(HAS_EMBODIED_DEPS, "NumPy is required for embodied simulation")
class EmbodiedEnvironmentTests(unittest.TestCase):
    def test_reset_and_pixel_render_are_seed_deterministic(self):
        import numpy as np

        from tars.embodied.environment import AdaptiveNavigationEnv, NavigationConfig

        env = AdaptiveNavigationEnv(NavigationConfig(observation_mode="pixels"), seed=31)
        try:
            first, first_info = env.reset(seed=31)
            second, second_info = env.reset(seed=31)
            self.assertTrue(np.array_equal(first["state"], second["state"]))
            self.assertTrue(np.array_equal(first["image"], second["image"]))
            self.assertEqual(first["image"].shape, (3, 84, 84))
            self.assertEqual(first_info["physics"], second_info["physics"])
        finally:
            env.close()

    def test_success_and_shielded_invalid_action(self):
        from tars.embodied.environment import AdaptiveNavigationEnv
        from tars.embodied.shield import SafetyShield

        env = AdaptiveNavigationEnv(seed=9)
        try:
            _, _ = env.reset(seed=9, options={"goal": (1.0, 1.0), "obstacles": []})
            _, _, terminated, _, info = env.step((0.0, 0.0))
            self.assertTrue(terminated)
            self.assertEqual(info["outcome"], "success")
        finally:
            env.close()

        env = AdaptiveNavigationEnv(seed=10)
        try:
            env.reset(seed=10, options={"start": (0.3, 5.0), "obstacles": []})
            result = SafetyShield().filter(
                (float("nan"), 1.0),
                env.position,
                env.velocity,
                env.obstacles,
                env.config,
                env.physics_profile,
            )
            self.assertTrue(result.shielded)
            self.assertEqual(result.reason, "invalid_action")
            self.assertEqual(result.approved_action, (0.0, 0.0))
        finally:
            env.close()

    def test_dataset_split_has_no_episode_leakage(self):
        from tars.embodied.dataset import collect_expert_episodes, split_episodes, transition_arrays
        from tars.embodied.environment import NavigationConfig

        records = collect_expert_episodes(
            6,
            seed=101,
            navigation=NavigationConfig(max_steps=24),
        )
        splits = split_episodes(records, seed=101)
        ids = {name: {record.episode_id for record in items} for name, items in splits.items()}
        self.assertFalse(ids["train"] & ids["validation"])
        self.assertFalse(ids["train"] & ids["test"])
        arrays = transition_arrays(splits["train"])
        self.assertEqual(arrays["states"].shape[1], 24)
        self.assertEqual(arrays["actions"].shape[1], 2)


@unittest.skipUnless(HAS_TORCH and HAS_EMBODIED_DEPS, "PyTorch and NumPy are required")
class EmbodiedLearningTests(unittest.TestCase):
    def test_world_model_has_finite_loss_and_gradients(self):
        import torch

        from tars.embodied.world_model import LatentWorldModel

        model = LatentWorldModel()
        batch = {
            "states": torch.randn(5, 24),
            "next_states": torch.randn(5, 24),
            "actions": torch.randn(5, 2).clamp(-1, 1),
            "rewards": torch.randn(5, 1),
            "dones": torch.zeros(5, 1),
        }
        losses = model.loss(batch)
        losses["loss"].backward()
        self.assertTrue(torch.isfinite(losses["loss"]))
        self.assertIsNotNone(model.transition[0].weight.grad)

    def test_training_checkpoint_loads_and_resumes(self):
        from tars.embodied.training import EmbodiedTrainingConfig, load_embodied_checkpoint, train_embodied

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "embodied.pt"
            config = EmbodiedTrainingConfig(
                demo_episodes=4,
                world_model_epochs=1,
                imitation_epochs=1,
                batch_size=32,
                checkpoint_path=str(checkpoint),
            )
            first = train_embodied(config)
            self.assertTrue(checkpoint.exists())
            self.assertGreater(first["transition_count"], 0)
            loaded = load_embodied_checkpoint(checkpoint)
            self.assertEqual(loaded["training_config"]["stage"], "state")
            resumed = train_embodied(
                EmbodiedTrainingConfig(
                    demo_episodes=4,
                    world_model_epochs=1,
                    imitation_epochs=1,
                    batch_size=32,
                    checkpoint_path=str(checkpoint),
                    resume_from=str(checkpoint),
                )
            )
            self.assertEqual(resumed["checkpoint_path"], str(checkpoint))

    def test_embodied_smoke_passes(self):
        from tars.embodied.evaluation import run_embodied_smoke

        self.assertEqual(run_embodied_smoke()["status"], "passed")


if __name__ == "__main__":
    unittest.main()
