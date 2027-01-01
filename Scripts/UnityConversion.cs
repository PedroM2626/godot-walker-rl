using System;
using Godot;

namespace GodotWalkerUnityTransfer;

/// <summary>
/// Mathematically exact conversion between Unity (left-handed, Y-up, +Z forward)
/// and Godot (right-handed, Y-up, -Z forward) via Z-reflection S = diag(1, 1, -1).
/// Since S^2 = I, each conversion is an involution (self-inverse).
/// </summary>
public static class UnityConversion
{
    /// <summary>
    /// Converts a position, direction, or linear velocity vector between Godot and Unity.
    /// v' = (x, y, -z)
    /// </summary>
    public static Vector3 FlipZ(Vector3 v) => new Vector3(v.X, v.Y, -v.Z);

    /// <summary>
    /// Converts a pseudovector (angular velocity or torque) between Godot and Unity.
    /// w' = (-x, -y, z) because [S w S]_x = det(S) S [w]_x S^-1 with det(S) = -1.
    /// </summary>
    public static Vector3 FlipPseudovector(Vector3 w) => new Vector3(-w.X, -w.Y, w.Z);

    /// <summary>
    /// Converts a quaternion between Godot and Unity.
    /// q' = (-x, -y, z, w) because the rotation axis is a pseudovector.
    /// </summary>
    public static Quaternion FlipQuaternion(Quaternion q)
    {
        var n = new Quaternion(-q.X, -q.Y, q.Z, q.W);
        return n.Normalized();
    }

    /// <summary>
    /// Ensures canonical quaternion hemisphere (w >= 0) for shortest-arc stability.
    /// </summary>
    public static Quaternion Canonicalize(Quaternion q)
    {
        q = q.Normalized();
        return q.W < 0.0f ? new Quaternion(-q.X, -q.Y, -q.Z, -q.W) : q;
    }

    /// <summary>
    /// Equivalent to Unity's Quaternion.Euler(xDeg, yDeg, zDeg), which applies
    /// rotations in Z -> X -> Y order: q = Ry * Rx * Rz.
    /// Operates purely in Unity's left-handed quaternion algebra.
    /// </summary>
    public static Quaternion UnityEuler(float xDeg, float yDeg, float zDeg)
    {
        float rx = Mathf.DegToRad(xDeg) * 0.5f;
        float ry = Mathf.DegToRad(yDeg) * 0.5f;
        float rz = Mathf.DegToRad(zDeg) * 0.5f;

        var qx = new Quaternion(Mathf.Sin(rx), 0f, 0f, Mathf.Cos(rx));
        var qy = new Quaternion(0f, Mathf.Sin(ry), 0f, Mathf.Cos(ry));
        var qz = new Quaternion(0f, 0f, Mathf.Sin(rz), Mathf.Cos(rz));

        return (qy * qx * qz).Normalized();
    }

    /// <summary>
    /// Equivalent to Unity's Quaternion.FromToRotation(from, to) in Unity space.
    /// </summary>
    public static Quaternion FromToRotation(Vector3 from, Vector3 to)
    {
        float fLen = from.Length();
        float tLen = to.Length();
        if (fLen < 1e-6f || tLen < 1e-6f)
            return Quaternion.Identity;

        var f = from / fLen;
        var t = to / tLen;
        float dot = Mathf.Clamp(f.Dot(t), -1f, 1f);

        if (dot > 0.999999f)
            return Quaternion.Identity;

        if (dot < -0.999999f)
        {
            var ortho = new Vector3(1f, 0f, 0f).Cross(f);
            if (ortho.LengthSquared() < 1e-6f)
                ortho = new Vector3(0f, 1f, 0f).Cross(f);
            ortho = ortho.Normalized();
            return new Quaternion(ortho.X, ortho.Y, ortho.Z, 0f);
        }

        var cross = f.Cross(t);
        var q = new Quaternion(cross.X, cross.Y, cross.Z, 1f + dot);
        return q.Normalized();
    }

    /// <summary>
    /// FromToRotation with Unity's sign. Unity extracts the quaternion from a matrix, so beyond 120 degrees the
    /// largest of x, y, z is positive and w may be negative (checked against ExpertWalker.demo). The policy sees
    /// the raw components, so the sign matters. The Implicit mode keeps the version its models were trained with.
    /// </summary>
    public static Quaternion FromToRotationUnitySign(Vector3 from, Vector3 to)
    {
        var q = FromToRotation(from, to);
        if (q.W >= 0.5f)
            return q;
        float ax = Mathf.Abs(q.X), ay = Mathf.Abs(q.Y), az = Mathf.Abs(q.Z);
        float largest = ax >= ay && ax >= az ? q.X : ay >= az ? q.Y : q.Z;
        return largest < 0f ? -q : q;
    }

    /// <summary>
    /// Equivalent to Unity's Quaternion.LookRotation(forward, Vector3.up) in Unity space.
    /// Unity basis columns are: right = up x forward, up' = forward x right, fwd = forward.
    /// </summary>
    public static Quaternion UnityLookRotation(Vector3 forward, Vector3 up)
    {
        if (forward.LengthSquared() < 1e-8f)
            return Quaternion.Identity;

        var f = forward.Normalized();
        var r = up.Cross(f);
        if (r.LengthSquared() < 1e-8f)
        {
            var altUp = Math.Abs(f.Y) < 0.99f ? Vector3.Up : Vector3.Right;
            r = altUp.Cross(f);
        }
        r = r.Normalized();
        var u = f.Cross(r).Normalized();

        // Build rotation matrix in Unity space (columns: r, u, f) -> quaternion
        float m00 = r.X, m01 = u.X, m02 = f.X;
        float m10 = r.Y, m11 = u.Y, m12 = f.Y;
        float m20 = r.Z, m21 = u.Z, m22 = f.Z;

        float trace = m00 + m11 + m22;
        Quaternion q;
        if (trace > 0f)
        {
            float s = Mathf.Sqrt(trace + 1f) * 2f;
            q = new Quaternion(
                (m21 - m12) / s,
                (m02 - m20) / s,
                (m10 - m01) / s,
                0.25f * s);
        }
        else if (m00 > m11 && m00 > m22)
        {
            float s = Mathf.Sqrt(1f + m00 - m11 - m22) * 2f;
            q = new Quaternion(
                0.25f * s,
                (m01 + m10) / s,
                (m02 + m20) / s,
                (m21 - m12) / s);
        }
        else if (m11 > m22)
        {
            float s = Mathf.Sqrt(1f + m11 - m00 - m22) * 2f;
            q = new Quaternion(
                (m01 + m10) / s,
                0.25f * s,
                (m12 + m21) / s,
                (m02 - m20) / s);
        }
        else
        {
            float s = Mathf.Sqrt(1f + m22 - m00 - m11) * 2f;
            q = new Quaternion(
                (m02 + m20) / s,
                (m12 + m21) / s,
                0.25f * s,
                (m10 - m01) / s);
        }
        return q.Normalized();
    }

    /// <summary>
    /// Converts a Unity ConfigurableJoint's (axis, secondaryAxis) into the orthonormal
    /// joint-space quaternion in Unity coordinates (columns: right=axis, up=secondary, fwd=right x up).
    /// </summary>
    public static Quaternion JointFrameQuaternion(Vector3 axis, Vector3 secondaryAxis)
    {
        var right = axis.Normalized();
        var forward = right.Cross(secondaryAxis).Normalized();
        var up = forward.Cross(right).Normalized();
        return UnityLookRotation(forward, up);
    }

    /// <summary>
    /// Transforms a world-space direction into a local frame defined by origin quaternion (both in Unity space).
    /// Equivalent to Transform.InverseTransformDirection.
    /// </summary>
    public static Vector3 InverseTransformDirection(Quaternion frameRot, Vector3 worldDir)
    {
        return frameRot.Inverse() * worldDir;
    }

    /// <summary>
    /// Transforms a world-space point into a local frame defined by position and rotation (both in Unity space).
    /// Equivalent to Transform.InverseTransformPoint.
    /// </summary>
    public static Vector3 InverseTransformPoint(Vector3 framePos, Quaternion frameRot, Vector3 worldPos)
    {
        return frameRot.Inverse() * (worldPos - framePos);
    }

    /// <summary>
    /// Computes Unity forward vector (+Z) of a Godot RigidBody3D, expressed in Unity space.
    /// </summary>
    public static Vector3 GetUnityForward(Node3D node)
    {
        var godotForwardInUnityCoords = -node.GlobalTransform.Basis.Z; // +Z in Unity is -Z in Godot
        return FlipZ(godotForwardInUnityCoords).Normalized();
    }

    /// <summary>
    /// Extracts (angleRad, unitAxis) from a quaternion using shortest-arc representation.
    /// </summary>
    public static (float AngleRad, Vector3 Axis) ToAxisAngle(Quaternion q)
    {
        q = Canonicalize(q);
        float sinHalf = Mathf.Sqrt(Mathf.Max(0f, 1f - q.W * q.W));
        float angle = 2f * Mathf.Atan2(sinHalf, q.W);
        if (sinHalf < 1e-6f)
            return (0f, Vector3.Right);
        return (angle, new Vector3(q.X / sinHalf, q.Y / sinHalf, q.Z / sinHalf));
    }
}
