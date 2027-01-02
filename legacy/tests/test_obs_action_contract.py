"""Frozen contract obs=226 / act=66.

Source of truth: walker/walker_agent.gd :: get_obs_space() / get_action_space().
If this test breaks, update the code AND the README together, never just one side.

Breakdown:
  OBS 226 = 16 parts * 13 (pos3 + quat4 + vel3 + angvel3) = 208
          + 15 joints (normalized spring) = 223
          + 3 target relative to hips = 226
  ACT 66  = 48 torques (16*3) + 16 springs (16*1) + 2 movement (forward+upward)
"""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
AGENT = REPO / "walker" / "walker_agent.gd"

OBS_SIZE = 226
ACT_SIZE = 66
TORQUE_SIZE = 48
SPRING_SIZE = 16
MOVEMENT_SIZE = 2
BODY_PARTS = 16
OBS_PER_PART = 13
JOINT_OBS = 15
TARGET_OBS = 3


def _read_agent() -> str:
    assert AGENT.exists(), f"walker_agent.gd not found at {AGENT}"
    return AGENT.read_text(encoding="utf-8")


def test_obs_breakdown_math():
    assert BODY_PARTS * OBS_PER_PART + JOINT_OBS + TARGET_OBS == OBS_SIZE
    assert TORQUE_SIZE + SPRING_SIZE + MOVEMENT_SIZE == ACT_SIZE


def test_gdscript_declares_obs_226():
    src = _read_agent()
    # get_obs_space must expose size [226]
    assert re.search(r'"obs":\s*\{\s*"size":\s*\[226\]', src), \
        "get_obs_space() does not declare size [226]"
    # the final sanity check must target 226
    assert "obs.size() != 226" in src, "obs != 226 sanity check is gone"
    # the old 223 comment must not come back as the total
    assert "Total: 208 + 15 + 3 = 226" in src


def test_gdscript_declares_act_66():
    src = _read_agent()
    assert re.search(r'"actions":\s*\{\s*"size":\s*66', src), \
        "get_action_space() does not declare size 66"
    assert "action_values.size() < 66" in src
    assert "torque_action_size = 48" in src
    assert "spring_action_size = 16" in src


def test_body_part_order_frozen():
    src = _read_agent()
    for name in ["Hips", "Chest", "Spine", "Head", "ThighL", "ShinL", "FootL",
                 "ThighR", "ShinR", "FootR", "ArmL", "ForearmL", "HandL",
                 "ArmR", "ForearmR", "HandR"]:
        assert f'"{name}"' in src, f"body part {name} is gone, breaks .onnx compatibility"


def test_readme_matches_contract():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "226" in readme, "README does not mention obs 226"
    assert "66" in readme, "README does not mention act 66"
    # the old README mentioned 47 actions; it must not come back
    assert "47 continuous" not in readme, "README still cites the old 47-action space"
