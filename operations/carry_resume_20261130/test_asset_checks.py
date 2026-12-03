"""Regression checks for accidental suitcase assets; uses CPU and files only."""

import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from asset_checks import configure_carry_scene, check_carry_assets, check_loaded_carry_asset

LEGGED_ROOT = Path(__file__).resolve().parents[2] / "legged_gym"


def default_config():
    return SimpleNamespace(
        env=SimpleNamespace(object_asset_root=str(LEGGED_ROOT / "assets"),
                            object_urdf_file="suitcase/suitcase.urdf",
                            object_obj_file="suitcase/suitcase.obj", num_actors=2),
        motion=SimpleNamespace(motion_file=str(LEGGED_ROOT / "assets/motions/kneel.pkl"),
                               object_motion_file=str(LEGGED_ROOT / "assets/motions/kneel.npz")),
        asset=SimpleNamespace(object_mass=4.0),
        domain_rand=SimpleNamespace(randomize_object_mass=False, randomize_object_scale=False),
    )


class CarryAssetChecks(unittest.TestCase):
    def test_original_suitcase_defaults_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "object_urdf_file"):
            check_carry_assets(default_config(), LEGGED_ROOT)

    def test_carry_overrides_replace_object_and_both_references(self):
        cfg = default_config()
        configure_carry_scene(cfg, LEGGED_ROOT)
        audit = check_carry_assets(cfg, LEGGED_ROOT)
        self.assertEqual(audit["expected_object_body_names"], ["box_link"])
        self.assertTrue(audit["collision_mesh"].endswith("/assets/box/box.obj"))
        self.assertEqual(cfg.env.num_actors, 3)
        self.assertGreater(min(audit["mesh_extents_m"]), 0)

    def test_later_suitcase_override_is_rejected(self):
        cfg = default_config()
        configure_carry_scene(cfg, LEGGED_ROOT)
        cfg.env.object_obj_file = "suitcase/suitcase.obj"
        with self.assertRaisesRegex(RuntimeError, "object_obj_file"):
            check_carry_assets(cfg, LEGGED_ROOT)

    def test_disguised_suitcase_mesh_content_is_rejected(self):
        expected = json.loads(Path(__file__).with_name("expected_assets.json").read_text())
        with tempfile.TemporaryDirectory(prefix="carry-assets-") as directory:
            root = Path(directory)
            for item in expected["files"]:
                target = root / item["relative_path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(LEGGED_ROOT / item["relative_path"], target)
            shutil.copy2(LEGGED_ROOT / "assets/suitcase/suitcase.obj", root / "assets/box/box.obj")
            cfg = default_config()
            configure_carry_scene(cfg, root)
            with self.assertRaisesRegex(RuntimeError, "content differs"):
                check_carry_assets(cfg, root)

    def test_actual_native_suitcase_body_is_rejected_even_if_configuration_says_box(self):
        gym = Mock()
        gym.get_asset_rigid_body_names.return_value = ["baseLink"]
        with self.assertRaisesRegex(RuntimeError, "not the carry box"):
            check_loaded_carry_asset(gym, "native_asset_handle")

    def test_native_box_requires_physical_collision_shapes(self):
        gym = Mock()
        gym.get_asset_rigid_body_names.return_value = ["box_link"]
        gym.get_asset_dof_count.return_value = 0
        gym.get_asset_rigid_shape_count.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "collision shapes"):
            check_loaded_carry_asset(gym, "native_asset_handle")
        gym.get_asset_rigid_shape_count.return_value = 1
        audit = check_loaded_carry_asset(gym, "native_asset_handle")
        self.assertEqual(audit["loaded_asset_body_names"], ["box_link"])


if __name__ == "__main__":
    unittest.main()
