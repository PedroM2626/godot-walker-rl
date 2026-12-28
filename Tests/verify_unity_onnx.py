"""Rigorous verification of the Unity ML-Agents Walker ONNX contract
and left-handed (Unity) <-> right-handed (Godot) conversion mathematics.

Run: python Tests/verify_unity_onnx.py
"""
from pathlib import Path
import math
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ONNX_PATH = REPO / "models" / "Walker.onnx"
EXPECTED_OBS = 243
EXPECTED_ACT = 39


def flip_z(v):
    return np.array([v[0], v[1], -v[2]], dtype=np.float64)


def flip_pseudovector(w):
    return np.array([-w[0], -w[1], w[2]], dtype=np.float64)


def flip_quat(q):
    # q = (x, y, z, w)
    return np.array([-q[0], -q[1], q[2], q[3]], dtype=np.float64)


def quat_to_mat(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def test_obs_action_breakdown():
    # Official Unity WalkerAgent.cs:
    # Header: distance(1) + avgVel(3) + velGoal(3) + qHips(4) + qHead(4) + target(3) = 18
    # Body parts: 16 * (ground(1) + vel(3) + angVel(3) + relPos(3)) = 160
    # Actuated/non-root/non-hand: 13 * (localRot(4) + strength(1)) = 65
    header = 1 + 3 + 3 + 4 + 4 + 3
    per_part = 16 * (1 + 3 + 3 + 3)
    extra = 13 * (4 + 1)
    assert header + per_part + extra == EXPECTED_OBS, f"Got {header + per_part + extra}"

    # Actions: chest(3)+spine(3)+thighL(2)+thighR(2)+shinL(1)+shinR(1)+footR(3)+footL(3)+armL(2)+armR(2)+foreL(1)+foreR(1)+head(2) = 26
    rot_actions = 3 + 3 + 2 + 2 + 1 + 1 + 3 + 3 + 2 + 2 + 1 + 1 + 2
    strength_actions = 13
    assert rot_actions + strength_actions == EXPECTED_ACT, f"Got {rot_actions + strength_actions}"
    print("[OK] Observation (243) and Action (39) exact algebraic breakdown verified.")


def test_coordinate_reflection_math():
    S = np.diag([1.0, 1.0, -1.0])
    # Involution check: S^2 = I
    assert np.allclose(S @ S, np.eye(3))

    # Random test vector and rotation
    rng = np.random.default_rng(42)
    for _ in range(25):
        v_g = rng.normal(size=3)
        q_g = rng.normal(size=4)
        q_g /= np.linalg.norm(q_g)

        # Rotate v_g in Godot, then reflect to Unity
        R_g = quat_to_mat(q_g)
        v_u_expected = S @ (R_g @ v_g)

        # Reflect first, then rotate by converted quaternion
        q_u = flip_quat(q_g)
        R_u = quat_to_mat(q_u)
        v_u_actual = R_u @ flip_z(v_g)

        assert np.allclose(v_u_expected, v_u_actual, atol=1e-12), "Quaternion reflection mismatch!"

        # Check angular velocity / torque pseudovector involution
        w_g = rng.normal(size=3)
        assert np.allclose(flip_pseudovector(flip_pseudovector(w_g)), w_g, atol=1e-12)

    print("[OK] Left-handed (Unity) <-> Right-handed (Godot) reflection math verified across 25 random trials.")


def test_onnx_contract():
    assert ONNX_PATH.exists(), f"Missing {ONNX_PATH}"
    import onnx
    import onnxruntime as ort

    m = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(m)
    inputs = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]
    outputs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]
    print(f"[OK] ONNX graph valid: producer='{m.producer_name} {m.producer_version}' inputs={inputs} outputs={outputs}")

    assert inputs[0][0] == "obs_0" and inputs[0][1][1] == EXPECTED_OBS
    out_dict = dict(outputs)
    assert "deterministic_continuous_actions" in out_dict
    assert out_dict["deterministic_continuous_actions"][1] == EXPECTED_ACT

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(1, EXPECTED_OBS)).astype(np.float32)
    outs = sess.run(["deterministic_continuous_actions", "continuous_actions"], {"obs_0": obs})
    det, stoch = outs[0], outs[1]
    assert det.shape == (1, EXPECTED_ACT) and stoch.shape == (1, EXPECTED_ACT)
    assert np.isfinite(det).all() and np.isfinite(stoch).all()
    print(f"[OK] ONNX Runtime inference OK: det range=[{det.min():.3f}, {det.max():.3f}] stoch range=[{stoch.min():.3f}, {stoch.max():.3f}]")


if __name__ == "__main__":
    test_obs_action_breakdown()
    test_coordinate_reflection_math()
    test_onnx_contract()
    print("ALL CHECKS PASSED.")
