"""CPU-only configuration checks; does not import Isaac Gym or torch."""

from types import SimpleNamespace
import unittest

from play_office_carry import ROOT, OFFICE_ROOT, local_paths, restore_config, configure_viewer_gpu_buffers


class LocalViewerConfiguration(unittest.TestCase):
    def test_nested_office_asset_paths_are_rebased(self):
        data = {"asset": {"file": OFFICE_ROOT + "/assets/g1/robot.urdf"},
                "motions": [OFFICE_ROOT + "/legged_gym/assets/motions/carry.pkl"],
                "name": "carry"}
        result = local_paths(data)
        self.assertEqual(result["asset"]["file"], str(ROOT / "assets/g1/robot.urdf"))
        self.assertEqual(result["motions"][0], str(ROOT / "legged_gym/assets/motions/carry.pkl"))
        self.assertEqual(result["name"], "carry")
        self.assertTrue(data["asset"]["file"].startswith(OFFICE_ROOT))

    def test_only_the_exact_office_project_prefix_is_replaced(self):
        other = OFFICE_ROOT + "-other/assets/box.obj"
        self.assertEqual(local_paths(other), other)

    def test_saved_sections_remain_config_objects(self):
        cfg = SimpleNamespace(env=SimpleNamespace(num_envs=4096, object_asset_root="old"), seed=1)
        restore_config(cfg, {"env": {"num_envs": 1, "object_asset_root": OFFICE_ROOT + "/legged_gym/assets"}, "seed": 2})
        self.assertIsInstance(cfg.env, SimpleNamespace)
        self.assertEqual(cfg.env.num_envs, 1)
        self.assertEqual(cfg.env.object_asset_root, str(ROOT / "legged_gym/assets"))

    def test_incompatible_saved_fields_stop_instead_of_silent_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "lacks saved configuration field"):
            restore_config(SimpleNamespace(seed=1), {"missing_section": {"value": 1}})

    def test_simulator_generated_intervals_are_recomputed_from_saved_seconds(self):
        cfg = SimpleNamespace(domain_rand=SimpleNamespace(gravity_rand_interval_s=1,
                                                          push_interval_s=1,
                                                          push_end_effector_interval_s=1))
        restore_config(cfg, {"domain_rand": {
            "gravity_rand_interval_s": 4, "gravity_rand_interval": 200.0,
            "push_interval_s": 4, "push_interval": 200.0,
            "push_end_effector_interval_s": 2, "push_end_effector_interval": 100.0,
        }})
        self.assertEqual(cfg.domain_rand.gravity_rand_interval_s, 4)
        self.assertEqual(cfg.domain_rand.push_end_effector_interval_s, 2)
        self.assertFalse(hasattr(cfg.domain_rand, "gravity_rand_interval"))
        self.assertFalse(hasattr(cfg.domain_rand, "push_interval"))
        self.assertFalse(hasattr(cfg.domain_rand, "push_end_effector_interval"))

    def test_training_contact_storage_is_reduced_without_changing_solver_or_timestep(self):
        cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.002, substeps=1, physx=SimpleNamespace(
            max_gpu_contact_pairs=2 ** 24, default_buffer_size_multiplier=5,
            num_subscenes=1, solver_type=1, num_position_iterations=4, num_velocity_iterations=0,
            contact_offset=0.01)))
        values = configure_viewer_gpu_buffers(cfg)
        self.assertEqual(values["max_gpu_contact_pairs"], 2 ** 18)
        self.assertEqual(values["default_buffer_size_multiplier"], 1.0)
        self.assertEqual(values["num_subscenes"], 0)
        self.assertEqual(cfg.sim.physx.num_subscenes, 0)
        self.assertEqual(cfg.sim.dt, 0.002)
        self.assertEqual(cfg.sim.substeps, 1)
        self.assertEqual(cfg.sim.physx.solver_type, 1)
        self.assertEqual(cfg.sim.physx.num_position_iterations, 4)
        self.assertEqual(cfg.sim.physx.contact_offset, 0.01)

    def test_small_contact_storage_is_not_increased(self):
        cfg = SimpleNamespace(sim=SimpleNamespace(physx=SimpleNamespace(
            max_gpu_contact_pairs=2 ** 16, default_buffer_size_multiplier=0.5)))
        configure_viewer_gpu_buffers(cfg)
        self.assertEqual(cfg.sim.physx.max_gpu_contact_pairs, 2 ** 16)
        self.assertEqual(cfg.sim.physx.default_buffer_size_multiplier, 0.5)


if __name__ == "__main__":
    unittest.main()
