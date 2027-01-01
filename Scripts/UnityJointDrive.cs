using System;
using Godot;

namespace GodotWalkerUnityTransfer;

/// <summary>How the slerpDrive targets are turned into joint torques.</summary>
public enum JointDriveMode
{
    /// <summary>Per-joint implicit PD impulse applied before the physics step (what the trained models use).</summary>
    Implicit,
    /// <summary>Jolt joint springs, solved together with the other joints and the contacts, as PhysX does.</summary>
    Native,
    /// <summary>The whole ragdoll is simulated by <see cref="PhysxRagdollSolver"/>; Jolt is not involved.</summary>
    PhysX
}

/// <summary>
/// Port of Unity.MLAgentsExamples.BodyPart + ConfigurableJoint slerpDrive using an
/// unconditionally stable 3x3 Backward-Euler Implicit PD Angular Impulse Solver
/// coupled with anatomical angular-limit projection.
/// </summary>
public sealed class UnityBodyPart
{
    public string Name { get; init; }
    public string ParentName { get; init; }
    public RigidBody3D Body { get; set; }
    public RigidBody3D ParentBody { get; set; }
    public Generic6DofJoint3D Joint { get; set; }
    // Only set in JointDriveMode.PhysX, where Body just displays the simulated pose
    public PhysxRagdollSolver.Body SimBody { get; set; }
    public PhysxRagdollSolver.Joint SimJoint { get; set; }

    /// <summary>Velocities in Godot space, whichever engine simulates the body.</summary>
    public Vector3 LinearVelocity => SimBody == null ? Body.LinearVelocity : UnityConversion.FlipZ(ToGodot(SimBody.LinearVelocity));
    public Vector3 AngularVelocity => SimBody == null ? Body.AngularVelocity : UnityConversion.FlipPseudovector(ToGodot(SimBody.AngularVelocity));

    // Exact initial transform in Godot world space (for Reset)
    public Transform3D StartingTransform { get; set; }

    // Exact initial local rotation in Unity space (used for ConfigurableJoint targetRotation)
    public Quaternion InitialUnityLocalRot { get; set; } = Quaternion.Identity;
    public Quaternion UnityJointFrame { get; set; } = Quaternion.Identity;

    // Exact Unity ConfigurableJoint angular limits (degrees)
    public float LowAngularXLimit { get; init; }
    public float HighAngularXLimit { get; init; }
    public float AngularYLimit { get; init; }
    public float AngularZLimit { get; init; }

    // Unity axis & secondary axis (in child local Unity space)
    public Vector3 UnityAxis { get; init; } = Vector3.Right;
    public Vector3 UnitySecondaryAxis { get; init; } = Vector3.Up;

    // GroundContact flags directly from WalkerRagdoll.prefab
    public bool AgentDoneOnGroundContact { get; init; }
    public bool PenalizeGroundContact { get; init; }
    public float GroundContactPenalty { get; init; }
    public bool TouchingGround { get; set; }

    // Joint Drive state (mirrors Unity BodyPart)
    public Quaternion TargetRotationUnity { get; set; } = Quaternion.Identity;
    public Vector3 CurrentEulerJointRotation { get; set; } = Vector3.Zero;
    public float CurrentStrength { get; set; } = 0f;
    public float MaxJointForceLimit { get; init; } = 20000f;
    public float MaxJointSpring { get; init; } = 40000f;
    public float JointDampen { get; init; } = 5000f;

    public bool HasJoint => ParentBody != null;

    public static Vector3 ToGodot(System.Numerics.Vector3 v) => new(v.X, v.Y, v.Z);
    public static System.Numerics.Vector3 ToNumerics(Vector3 v) => new(v.X, v.Y, v.Z);
    public static System.Numerics.Quaternion ToNumerics(Quaternion q) => new(q.X, q.Y, q.Z, q.W);

    /// <summary>Hands the current target and strength to the PhysX-style solver.</summary>
    public void ApplySimDrive()
    {
        if (SimJoint == null)
            return;
        SimJoint.Target = ToNumerics(TargetRotationUnity);
        SimJoint.MaxForce = CurrentStrength;
    }

    /// <summary>Shows the simulated pose on the Godot body.</summary>
    public void SyncFromSim()
    {
        var q = SimBody.Rotation;
        var basis = new Basis(UnityConversion.FlipQuaternion(new Quaternion(q.X, q.Y, q.Z, q.W)).Normalized());
        Body.GlobalTransform = new Transform3D(basis, UnityConversion.FlipZ(ToGodot(SimBody.Position)));
    }

    public void Reset()
    {
        if (SimBody != null)
        {
            SimBody.Teleport(ToNumerics(UnityConversion.FlipZ(StartingTransform.Origin)),
                ToNumerics(UnityConversion.FlipQuaternion(StartingTransform.Basis.GetRotationQuaternion())));
            SyncFromSim();
        }
        else if (Body != null)
        {
            Body.GlobalTransform = StartingTransform;
            Body.LinearVelocity = Vector3.Zero;
            Body.AngularVelocity = Vector3.Zero;
            PhysicsServer3D.BodySetState(Body.GetRid(), PhysicsServer3D.BodyState.Transform, StartingTransform);
            PhysicsServer3D.BodySetState(Body.GetRid(), PhysicsServer3D.BodyState.LinearVelocity, Vector3.Zero);
            PhysicsServer3D.BodySetState(Body.GetRid(), PhysicsServer3D.BodyState.AngularVelocity, Vector3.Zero);
        }

        TouchingGround = false;
        TargetRotationUnity = Quaternion.Identity;
        CurrentEulerJointRotation = Vector3.Zero;
        CurrentStrength = HasJoint ? MaxJointForceLimit : 0f;
    }

    /// <summary>
    /// Exact port of BodyPart.SetJointTargetRotation(x, y, z) from JointDriveController.cs.
    /// Inputs x, y, z are normalized continuous actions in [-1, 1].
    /// </summary>
    public void SetJointTargetRotation(float x, float y, float z)
    {
        x = Mathf.Clamp(x, -1f, 1f);
        y = Mathf.Clamp(y, -1f, 1f);
        z = Mathf.Clamp(z, -1f, 1f);

        x = (x + 1f) * 0.5f;
        y = (y + 1f) * 0.5f;
        z = (z + 1f) * 0.5f;

        float xRot = Mathf.Lerp(LowAngularXLimit, HighAngularXLimit, x);
        float yRot = Mathf.Lerp(-AngularYLimit, AngularYLimit, y);
        float zRot = Mathf.Lerp(-AngularZLimit, AngularZLimit, z);

        TargetRotationUnity = UnityConversion.UnityEuler(xRot, yRot, zRot);
        CurrentEulerJointRotation = new Vector3(xRot, yRot, zRot);
    }

    /// <summary>
    /// Exact port of BodyPart.SetJointStrength(strength) from JointDriveController.cs.
    /// Input strength is a normalized continuous action in [-1, 1].
    /// </summary>
    public void SetJointStrength(float strength)
    {
        strength = Mathf.Clamp(strength, -1f, 1f);
        CurrentStrength = (strength + 1f) * 0.5f * MaxJointForceLimit;
    }

    /// <summary>
    /// Sends the current target to the joint's own springs (JointDriveMode.Native).
    /// Requires the joint node to be oriented along UnityJointFrame (see WalkerRagdollBuilder).
    /// The springs have no force limit, so CurrentStrength only switches them off at zero.
    /// </summary>
    public void ApplyNativeSlerpDrive(float springScale, float damperScale)
    {
        if (!HasJoint || Joint == null || IsWelded)
            return;

        // Dividing the prefab's gains by 57.3 is an empirical adjustment that makes the official policy walk in
        // Jolt. PhysX itself does not do this: PhysxRagdollSolver matches Unity with the gains divided by 4.
        float stiffness = Mathf.DegToRad(MaxJointSpring) * springScale;
        float damping = Mathf.DegToRad(JointDampen) * damperScale;

        // With the child as node A (as in PhysX) the joint rotation is targetRotation itself;
        // Godot's equilibrium angles have the opposite sign
        var equilibrium = -new Basis(UnityConversion.FlipQuaternion(TargetRotationUnity)).GetEuler(EulerOrder.Zyx);
        bool active = CurrentStrength > 1e-4f;
        for (int i = 0; i < 3; i++)
        {
            string spring = SpringAxes[i];
            Joint.Set(spring + "/stiffness", stiffness);
            Joint.Set(spring + "/damping", damping);
            Joint.Set(spring + "/equilibrium_point", equilibrium[i]);
            Joint.Set(spring + "/enabled", active);
        }
    }

    private static readonly string[] SpringAxes = { "angular_spring_x", "angular_spring_y", "angular_spring_z" };

    /// <summary>True for joints with every angular axis locked (the hands).</summary>
    public bool IsWelded => LowAngularXLimit == 0f && HighAngularXLimit == 0f && AngularYLimit == 0f && AngularZLimit == 0f;

    /// <summary>Angle in degrees between the joint's current rotation and its drive target.</summary>
    public float GetTrackingErrorDeg()
    {
        var target = UnityJointFrame * TargetRotationUnity.Inverse() * UnityJointFrame.Inverse() * InitialUnityLocalRot;
        return Mathf.RadToDeg(UnityConversion.ToAxisAngle(target * GetUnityLocalRotation().Inverse()).AngleRad);
    }

    /// <summary>
    /// Gets the child's current rotation relative to its parent in Unity space.
    /// </summary>
    public Quaternion GetUnityLocalRotation()
    {
        if (Body == null)
            return Quaternion.Identity;

        var childUnity = UnityConversion.FlipQuaternion(Body.GlobalTransform.Basis.GetRotationQuaternion());
        if (ParentBody == null)
            return childUnity;

        var parentUnity = UnityConversion.FlipQuaternion(ParentBody.GlobalTransform.Basis.GetRotationQuaternion());
        return (parentUnity.Inverse() * childUnity).Normalized();
    }

    /// <summary>
    /// Applies an unconditionally stable 3x3 Backward-Euler IMPLICIT PD angular impulse
    /// matching Unity PhysX's ConfigurableJoint.slerpDrive:
    ///
    ///   (M^-1 + dt * (kd + kp * dt) * I) * J = dt * (kp * theta_err - kd * w_rel)
    ///
    /// where M = I_child^-1 + I_parent^-1 is the exact world-space reduced inverse inertia
    /// tensor obtained directly from Godot's PhysicsServer3D.
    ///
    /// Because M^-1 is SPD and dt*(kd + kp*dt) > 0, this never overshoots or explodes
    /// even on low-inertia parts (foot/hand/forearm) with Unity's native kp=40000, kd=5000.
    /// </summary>
    public void ApplyImplicitSlerpDrive(
        float dt,
        float springScale,
        float damperScale,
        float forceScale,
        bool enforceAngularLimits)
    {
        if (!HasJoint || Body == null || ParentBody == null || dt <= 1e-6f)
            return;

        // Query exact world-space inverse inertia tensors directly from PhysicsServer3D
        var stateChild = PhysicsServer3D.BodyGetDirectState(Body.GetRid());
        var stateParent = PhysicsServer3D.BodyGetDirectState(ParentBody.GetRid());
        if (stateChild == null || stateParent == null)
            return;

        Basis invIChildG = stateChild.InverseInertiaTensor;
        Basis invIParentG = stateParent.InverseInertiaTensor;

        // Reduced inverse inertia M = I_child^-1 + I_parent^-1 in Godot world space
        Basis M = new Basis(
            invIChildG.Column0 + invIParentG.Column0,
            invIChildG.Column1 + invIParentG.Column1,
            invIChildG.Column2 + invIParentG.Column2
        );

        // Compute current orientations in Unity space
        var qParent = UnityConversion.FlipQuaternion(ParentBody.GlobalTransform.Basis.GetRotationQuaternion());
        var qChild = UnityConversion.FlipQuaternion(Body.GlobalTransform.Basis.GetRotationQuaternion());

        // Relative angular velocity in Unity world space
        var wChildU = UnityConversion.FlipPseudovector(Body.AngularVelocity);
        var wParentU = UnityConversion.FlipPseudovector(ParentBody.AngularVelocity);
        var wRelU = wChildU - wParentU;

        // 1. Implicit slerpDrive PD angular impulse
        if (CurrentStrength > 1e-4f)
        {
            var qDesiredRel = UnityJointFrame * TargetRotationUnity.Inverse() * UnityJointFrame.Inverse() * InitialUnityLocalRot;
            var qChildDesired = (qParent * qDesiredRel).Normalized();

            var qErr = UnityConversion.Canonicalize(qChildDesired * qChild.Inverse());
            var (angleRad, axisU) = UnityConversion.ToAxisAngle(qErr);
            var thetaErrU = axisU * angleRad;

            float kp = MaxJointSpring * springScale;
            float kd = JointDampen * damperScale;
            float maxImpulse = CurrentStrength * forceScale * dt;

            // Convert error & relative angVel into Godot pseudovector frame for exact M solve
            var thetaErrG = UnityConversion.FlipPseudovector(thetaErrU);
            var wRelG = Body.AngularVelocity - ParentBody.AngularVelocity;

            // Right-hand side of backward-Euler equation:
            //   (I + dt * (kd + kp * dt) * M) * J = M_inv * rhs  <=>  solve via M directly:
            // Let A = I + alpha * M where alpha = dt * (kd + kp * dt).
            // Then J = A^-1 * rhs (exact, avoids inverting M if singular!).
            // Proof: (M^-1 + alpha * I) * J = rhs  <=>  (I + alpha * M) * J = M * ... wait:
            // Multiply both sides by M: (I + alpha * M) * (M * J)? No:
            // (M^-1 + alpha * I) J = rhs => M * (M^-1 + alpha * I) J = M * rhs
            // => (I + alpha * M) * (J) = M * rhs? Wait! No!
            // Correct algebra:
            //   dw = M * J
            //   J = dt * (kp * (theta - dt * (w + dw)) - kd * (w + dw))
            //   => J = rhs - alpha * M * J
            //   => (I + alpha * M) * J = rhs
            // where rhs = dt * (kp * theta - kd * w)!
            float alpha = dt * (kd + kp * dt);
            var rhs = (thetaErrG * kp - wRelG * kd) * dt;

            Basis A = new Basis(
                new Vector3(1f, 0f, 0f) + M.Column0 * alpha,
                new Vector3(0f, 1f, 0f) + M.Column1 * alpha,
                new Vector3(0f, 0f, 1f) + M.Column2 * alpha
            );

            Vector3 impulseG = A.Inverse() * rhs;
            float mag = impulseG.Length();
            if (mag > maxImpulse && mag > 1e-8f)
                impulseG *= maxImpulse / mag;

            if (IsFinite(impulseG))
            {
                Body.ApplyTorqueImpulse(impulseG);
                ParentBody.ApplyTorqueImpulse(-impulseG);
            }
        }

        // 2. Anatomical angular limit enforcement (prevents knees/elbows/hips bending backwards)
        if (enforceAngularLimits)
        {
            ApplyJointLimitImpulse(qParent, qChild, M, dt);
        }
    }

    /// <summary>
    /// Enforces exact Unity ConfigurableJoint angular limits using an implicit
    /// spring-damper restoring impulse inside the joint frame.
    /// </summary>
    private void ApplyJointLimitImpulse(Quaternion qParent, Quaternion qChild, Basis M, float dt)
    {
        // Current joint displacement relative to rest in joint space:
        // Unity: q_disp = inverse(q_joint) * (inverse(q_parent) * q_child * inverse(q_rest)) * q_joint
        var qRel = qParent.Inverse() * qChild * InitialUnityLocalRot.Inverse();
        var qDisp = (UnityJointFrame.Inverse() * qRel * UnityJointFrame).Normalized();

        // Decompose swing/twist into approximate Euler angles (degrees) in joint space
        Vector3 eulRad = ToUnityEulerZxyRad(qDisp);
        float xDeg = Mathf.RadToDeg(eulRad.X);
        float yDeg = Mathf.RadToDeg(eulRad.Y);
        float zDeg = Mathf.RadToDeg(eulRad.Z);

        // Unity's X limit is inverted relative to targetRotation sign convention
        float clampedX = Mathf.Clamp(xDeg, -HighAngularXLimit, -LowAngularXLimit);
        float clampedY = Mathf.Clamp(yDeg, -AngularYLimit, AngularYLimit);
        float clampedZ = Mathf.Clamp(zDeg, -AngularZLimit, AngularZLimit);

        float errX = clampedX - xDeg;
        float errY = clampedY - yDeg;
        float errZ = clampedZ - zDeg;

        if (Mathf.Abs(errX) < 0.5f && Mathf.Abs(errY) < 0.5f && Mathf.Abs(errZ) < 0.5f)
            return;

        // Build corrective quaternion in joint space, map back to Unity world space
        var qClampedDisp = UnityConversion.UnityEuler(clampedX, clampedY, clampedZ);
        var qTargetRel = UnityJointFrame * qClampedDisp * UnityJointFrame.Inverse() * InitialUnityLocalRot;
        var qTargetChild = (qParent * qTargetRel).Normalized();
        var qErr = UnityConversion.Canonicalize(qTargetChild * qChild.Inverse());
        var (angleRad, axisU) = UnityConversion.ToAxisAngle(qErr);

        var thetaErrG = UnityConversion.FlipPseudovector(axisU * angleRad);
        var wRelG = Body.AngularVelocity - ParentBody.AngularVelocity;

        // Implicit stiff limit correction (kp=8000, kd=400, unconditionally stable via M)
        const float kpLim = 8000f;
        const float kdLim = 400f;
        float alpha = dt * (kdLim + kpLim * dt);
        var rhs = (thetaErrG * kpLim - wRelG * kdLim) * dt;

        Basis A = new Basis(
            new Vector3(1f, 0f, 0f) + M.Column0 * alpha,
            new Vector3(0f, 1f, 0f) + M.Column1 * alpha,
            new Vector3(0f, 0f, 1f) + M.Column2 * alpha
        );

        Vector3 jLim = A.Inverse() * rhs;
        float maxJ = 200f * dt;
        float mag = jLim.Length();
        if (mag > maxJ && mag > 1e-8f)
            jLim *= maxJ / mag;

        if (IsFinite(jLim))
        {
            Body.ApplyTorqueImpulse(jLim);
            ParentBody.ApplyTorqueImpulse(-jLim);
        }
    }

    private static Vector3 ToUnityEulerZxyRad(Quaternion q)
    {
        q = q.Normalized();
        float x = q.X, y = q.Y, z = q.Z, w = q.W;
        // Sin(rx) from Z-X-Y rotation matrix element m21
        float sinX = Mathf.Clamp(2f * (w * x - y * z), -1f, 1f);
        float rx = Mathf.Asin(sinX);
        float ry, rz;
        if (Mathf.Abs(sinX) < 0.9999f)
        {
            ry = Mathf.Atan2(2f * (w * y + x * z), 1f - 2f * (x * x + y * y));
            rz = Mathf.Atan2(2f * (w * z + x * y), 1f - 2f * (x * x + z * z));
        }
        else
        {
            ry = Mathf.Atan2(2f * (x * z - w * y), 1f - 2f * (y * y + z * z));
            rz = 0f;
        }
        return new Vector3(rx, ry, rz);
    }

    private static bool IsFinite(Vector3 v) =>
        float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);
}
