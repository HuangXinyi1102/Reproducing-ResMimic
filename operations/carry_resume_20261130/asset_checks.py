"""CPU-only checks for the carry references and physical object files."""

import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def configure_carry_scene(cfg, legged_root):
    assets = Path(legged_root).resolve() / "assets"
    cfg.env.object_asset_root = str(assets)
    cfg.env.object_urdf_file = "box/box.urdf"
    cfg.env.object_obj_file = "box/box.obj"
    cfg.env.num_actors = 3
    cfg.motion.motion_file = str(assets / "motions/carry.pkl")
    cfg.motion.object_motion_file = str(assets / "motions/carry.npz")


def check_carry_assets(cfg, legged_root):
    root = Path(legged_root).resolve()
    assets = root / "assets"
    expected = json.loads(Path(__file__).with_name("expected_assets.json").read_text())
    checks = {
        "object_asset_root": (Path(cfg.env.object_asset_root).resolve(), assets),
        "object_urdf_file": (cfg.env.object_urdf_file, "box/box.urdf"),
        "object_obj_file": (cfg.env.object_obj_file, "box/box.obj"),
        "num_actors": (cfg.env.num_actors, 3),
        "motion_file": (Path(cfg.motion.motion_file).resolve(), assets / "motions/carry.pkl"),
        "object_motion_file": (Path(cfg.motion.object_motion_file).resolve(), assets / "motions/carry.npz"),
    }
    for name, (actual, wanted) in checks.items():
        if actual != wanted:
            raise RuntimeError("Carry asset mismatch: {}={!r}; expected {!r}".format(name, actual, wanted))
    if not math.isclose(float(cfg.asset.object_mass), expected["object_mass_kg"], abs_tol=1e-6):
        raise RuntimeError("Unexpected carry object mass: {}".format(cfg.asset.object_mass))
    for name in ["randomize_object_mass", "randomize_object_scale"]:
        if getattr(cfg.domain_rand, name):
            raise RuntimeError("Unexpected carry configuration: {} enabled".format(name))

    files = []
    for item in expected["files"]:
        path = root / item["relative_path"]
        if not path.is_file():
            raise RuntimeError("Missing carry asset: {}".format(path))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise RuntimeError("Carry asset content differs from the verified file: {}".format(path))
        files.append({"path": str(path), "sha256": digest})

    urdf = ET.parse(assets / "box/box.urdf").getroot()
    if urdf.get("name") != "box" or [x.get("name") for x in urdf.findall("link")] != ["box_link"]:
        raise RuntimeError("The carry URDF must define box / box_link.")
    for geometry in ["visual", "collision"]:
        meshes = urdf.findall("./link/{}/geometry/mesh".format(geometry))
        if len(meshes) != 1 or meshes[0].get("filename") != "box.obj":
            raise RuntimeError("Carry {} geometry must reference box.obj.".format(geometry))
        if meshes[0].get("scale", "1 1 1").split() != ["1", "1", "1"]:
            raise RuntimeError("Unexpected carry mesh scale.")
    vertices = []
    for line in (assets / "box/box.obj").read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:4]])
    if not vertices:
        raise RuntimeError("Carry collision mesh has no vertices.")
    extents = [max(v[i] for v in vertices) - min(v[i] for v in vertices) for i in range(3)]
    return {
        "urdf": str(assets / "box/box.urdf"),
        "collision_mesh": str(assets / "box/box.obj"),
        "robot_motion": str(assets / "motions/carry.pkl"),
        "object_motion": str(assets / "motions/carry.npz"),
        "mesh_extents_m": extents,
        "expected_object_body_names": ["box_link"],
        "expected_object_mass_kg": expected["object_mass_kg"],
        "files": files,
    }


def check_loaded_carry_asset(gym, asset):
    names = list(gym.get_asset_rigid_body_names(asset))
    if names != ["box_link"]:
        raise RuntimeError("Actually loaded object asset is not the carry box: {}".format(names))
    if gym.get_asset_dof_count(asset) != 0 or gym.get_asset_rigid_shape_count(asset) < 1:
        raise RuntimeError("Carry box must have no joints and must have collision shapes.")
    return {"loaded_asset_body_names": names,
            "loaded_asset_collision_shapes": gym.get_asset_rigid_shape_count(asset)}


def check_carry_scene(env):
    scene = env.envs[0]
    gym = env.gym
    handles = [gym.get_actor_handle(scene, i) for i in range(gym.get_actor_count(scene))]
    names = [gym.get_actor_name(scene, handle) for handle in handles]
    if len(names) != 3 or names[1:] != ["object", "support_plate"]:
        raise RuntimeError("Carry scene must contain robot, box and support plate: {}".format(names))
    object_handle = handles[1]
    body_names = list(gym.get_actor_rigid_body_names(scene, object_handle))
    if body_names != ["box_link"]:
        raise RuntimeError("Actually created object actor is not box_link: {}".format(body_names))
    masses = [float(body.mass) for body in gym.get_actor_rigid_body_properties(scene, object_handle)]
    if len(masses) != 1 or not math.isclose(masses[0], 4.0, abs_tol=1e-5):
        raise RuntimeError("Unexpected actual carry box mass: {}".format(masses))
    plate_top = float((env.support_root_states[0, 2] - env.env_origins[0, 2]).item()) + env.plate_thickness / 2
    if not math.isclose(plate_top, 0.5123, abs_tol=1e-4):
        raise RuntimeError("Unexpected carry support plate top: {}".format(plate_top))
    return {"first_scene_actors": names, "actual_object_body_names": body_names,
            "actual_object_masses_kg": masses, "support_plate_top_m": plate_top}
