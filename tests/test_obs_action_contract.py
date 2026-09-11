"""Contrato congelado obs=226 / act=66.

Fonte da verdade: walker/walker_agent.gd :: get_obs_space() / get_action_space().
Se este teste quebrar, atualize o código E o README juntos — nunca só um lado.

Breakdown:
  OBS 226 = 16 partes * 13 (pos3 + quat4 + vel3 + angvel3) = 208
          + 15 joints (spring normalizado) = 223
          + 3 target relativo ao hips = 226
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
    assert AGENT.exists(), f"walker_agent.gd não encontrado em {AGENT}"
    return AGENT.read_text(encoding="utf-8")


def test_obs_breakdown_math():
    assert BODY_PARTS * OBS_PER_PART + JOINT_OBS + TARGET_OBS == OBS_SIZE
    assert TORQUE_SIZE + SPRING_SIZE + MOVEMENT_SIZE == ACT_SIZE


def test_gdscript_declares_obs_226():
    src = _read_agent()
    # get_obs_space deve expor size [226]
    assert re.search(r'"obs":\s*\{\s*"size":\s*\[226\]', src), \
        "get_obs_space() não declara size [226]"
    # sanity check final deve mirar 226
    assert "obs.size() != 226" in src, "sanity check de obs != 226 sumiu"
    # comentário antigo 223 não pode voltar como total
    assert "Total: 208 + 15 + 3 = 226" in src


def test_gdscript_declares_act_66():
    src = _read_agent()
    assert re.search(r'"actions":\s*\{\s*"size":\s*66', src), \
        "get_action_space() não declara size 66"
    assert "action_values.size() < 66" in src
    assert "torque_action_size = 48" in src
    assert "spring_action_size = 16" in src


def test_body_part_order_frozen():
    src = _read_agent()
    for name in ["Hips", "Chest", "Spine", "Head", "ThighL", "ShinL", "FootL",
                 "ThighR", "ShinR", "FootR", "ArmL", "ForearmL", "HandL",
                 "ArmR", "ForearmR", "HandR"]:
        assert f'"{name}"' in src, f"body part {name} sumiu — quebra compat com .onnx"


def test_readme_matches_contract():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "226" in readme, "README não menciona obs 226"
    assert "66" in readme, "README não menciona act 66"
    # README antigo falava 47 ações — não pode voltar
    assert "47 continuous" not in readme, "README ainda cita action space antigo de 47"
