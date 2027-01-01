using System.Collections.Generic;
using Godot;

namespace GodotWalkerUnityTransfer;

/// <summary>
/// Builds the exact 16-body / 15-joint humanoid ragdoll matching the official
/// Unity ML-Agents WalkerRagdoll.prefab (positions, masses, colliders, anchors,
/// angular limits, axes, and GroundContact flags).
/// All source values are extracted from Unity-Technologies/ml-agents WalkerRagdoll.prefab.
/// </summary>
public static class WalkerRagdollBuilder
{
    public const float MaxJointSpring = 40000f;
    public const float JointDampen = 5000f;
    public const float MaxJointForceLimit = 20000f;
    public const float MaxAngularVelocity = 50f;

    // Exact Unity order from WalkerAgent.Initialize()
    public static readonly string[] UnityBodyOrder =
    {
        "hips", "chest", "spine", "head",
        "thighL", "shinL", "footL",
        "thighR", "shinR", "footR",
        "upper_arm_L", "lower_arm_L", "hand_L",
        "upper_arm_R", "lower_arm_R", "hand_R"
    };

    private sealed class PartSpec
    {
        public string Name;
        public string Parent;
        public Vector3 UnityLocalPos;
        public float Mass;
        public string ShapeType; // "capsule", "box", "sphere"
        public float Radius;
        public float Height;
        public int Direction; // Unity CapsuleCollider: 0=X, 1=Y, 2=Z
        public Vector3 BoxSize;
        public Vector3 BoxCenter;
        public Vector3 UnityAnchor;
        public Vector3 UnityAxis;
        public Vector3 UnitySecondaryAxis;
        public float LowX, HighX, LimY, LimZ;
        public bool DoneOnGround;
        public bool PenalizeOnGround;
        public float GroundPenalty;
        public Color Color;
    }

    // Exact values extracted from WalkerRagdoll.prefab
    private static readonly PartSpec[] Specs =
    {
        new() {
            Name = "hips", Parent = null,
            UnityLocalPos = new(0f, 0f, 0f), Mass = 15f,
            ShapeType = "capsule", Radius = 0.10f, Height = 0.42f, Direction = 0,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.22f, 0.42f, 0.72f)
        },
        new() {
            Name = "spine", Parent = "hips",
            UnityLocalPos = new(0f, 0.225390f, 0f), Mass = 10f,
            ShapeType = "capsule", Radius = 0.08f, Height = 0.36f, Direction = 0,
            UnityAnchor = new(0f, -0.10f, 0f),
            UnityAxis = new(1f, 0f, 0f), UnitySecondaryAxis = new(0f, 0f, -1f),
            LowX = -20f, HighX = 20f, LimY = 20f, LimZ = 15f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.25f, 0.48f, 0.78f)
        },
        new() {
            Name = "chest", Parent = "spine",
            UnityLocalPos = new(0f, 0.265650f, 0f), Mass = 8f,
            ShapeType = "capsule", Radius = 0.13f, Height = 0.45f, Direction = 0,
            UnityAnchor = new(0f, -0.16f, 0f),
            UnityAxis = new(1f, 0f, 0f), UnitySecondaryAxis = new(0f, 0f, -1f),
            LowX = -20f, HighX = 20f, LimY = 20f, LimZ = 15f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.28f, 0.54f, 0.85f)
        },
        new() {
            Name = "head", Parent = "chest",
            UnityLocalPos = new(0f, 0.449460f, 0f), Mass = 6f,
            ShapeType = "sphere", Radius = 0.22f,
            UnityAnchor = new(0f, -0.28f, 0f),
            UnityAxis = new(1f, 0f, 0f), UnitySecondaryAxis = new(0f, 0f, -1f),
            LowX = -30f, HighX = 10f, LimY = 20f, LimZ = 0f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.92f, 0.72f, 0.48f)
        },
        new() {
            Name = "thighL", Parent = "hips",
            UnityLocalPos = new(-0.131998f, -0.264000f, 0f), Mass = 14f,
            ShapeType = "capsule", Radius = 0.09f, Height = 0.30f, Direction = 1,
            UnityAnchor = new(0f, 0.16f, 0f),
            UnityAxis = new(-1f, 0f, 0f), UnitySecondaryAxis = new(0f, 0f, -1f),
            LowX = -90f, HighX = 60f, LimY = 40f, LimZ = 0f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.20f, 0.36f, 0.62f)
        },
        new() {
            Name = "shinL", Parent = "thighL",
            UnityLocalPos = new(0f, -0.330000f, 0f), Mass = 7f,
            ShapeType = "capsule", Radius = 0.06f, Height = 0.32f, Direction = 1,
            UnityAnchor = new(0f, 0.17f, 0f),
            UnityAxis = new(-1f, 0f, 0f), UnitySecondaryAxis = new(0f, 0f, -1f),
            LowX = 0f, HighX = 120f, LimY = 0f, LimZ = 0f,
            DoneOnGround = false, PenalizeOnGround = false, GroundPenalty = -1f,
            Color = new(0.28f, 0.56f, 0.78f)
        },
        new() {
            Name = "footL", Parent = "shinL",
            UnityLocalPos = new(0f, -0.198000f, 0f), Mass = 5f,
            ShapeType = "box",
            BoxCenter = new(0f, -0.000218f, 0.032833f),
            BoxSize = new(0.127848f, 0.043051f, 0.230025f),
            UnityAnchor = new(0f, 0.03f, 0f),
            UnityAxis = new(1f, 0f, 0f), UnitySecondaryAxis = new(0f, 1f, 0f),
            LowX = -20f, HighX = 20f, LimY = 20f, LimZ = 20f,
            DoneOnGround = false, PenalizeOnGround = false, GroundPenalty = 0f,
            Color = new(0.16f, 0.22f, 0.30f)
        },
        new() {
            Name = "thighR", Parent = "hips",
            UnityLocalPos = new(0.131998f, -0.264000f, 0f), Mass = 14f,
            ShapeType = "capsule", Radius = 0.09f, Height = 0.30f, Direction = 1,
            UnityAnchor = new(0f, 0.16f, 0f),
            UnityAxis = new(-1f, 0f, 0f), UnitySecondaryAxis = new(0f, 0f, -1f),
            LowX = -90f, HighX = 60f, LimY = 40f, LimZ = 0f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.20f, 0.36f, 0.62f)
        },
        new() {
            Name = "shinR", Parent = "thighR",
            UnityLocalPos = new(0f, -0.330000f, 0f), Mass = 7f,
            ShapeType = "capsule", Radius = 0.06f, Height = 0.32f, Direction = 1,
            UnityAnchor = new(0f, 0.17f, 0f),
            UnityAxis = new(-1f, 0f, 0f), UnitySecondaryAxis = new(0f, 0f, -1f),
            LowX = 0f, HighX = 120f, LimY = 0f, LimZ = 0f,
            DoneOnGround = false, PenalizeOnGround = false, GroundPenalty = -1f,
            Color = new(0.28f, 0.56f, 0.78f)
        },
        new() {
            Name = "footR", Parent = "shinR",
            UnityLocalPos = new(0f, -0.198000f, 0f), Mass = 5f,
            ShapeType = "box",
            BoxCenter = new(0f, -0.000218f, 0.032833f),
            BoxSize = new(0.127848f, 0.043051f, 0.230025f),
            UnityAnchor = new(0f, 0.03f, 0f),
            UnityAxis = new(1f, 0f, 0f), UnitySecondaryAxis = new(0f, 1f, 0f),
            LowX = -20f, HighX = 20f, LimY = 20f, LimZ = 20f,
            DoneOnGround = false, PenalizeOnGround = false, GroundPenalty = 0f,
            Color = new(0.16f, 0.22f, 0.30f)
        },
        new() {
            Name = "upper_arm_L", Parent = "chest",
            UnityLocalPos = new(-0.412500f, 0f, 0f), Mass = 4f,
            ShapeType = "capsule", Radius = 0.08f, Height = 0.33f, Direction = 0,
            UnityAnchor = new(0.18f, 0f, 0f),
            UnityAxis = new(0f, -1f, 0f), UnitySecondaryAxis = new(0f, 0f, 1f),
            LowX = -60f, HighX = 120f, LimY = 100f, LimZ = 0f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.28f, 0.54f, 0.85f)
        },
        new() {
            Name = "lower_arm_L", Parent = "upper_arm_L",
            UnityLocalPos = new(-0.330000f, 0f, 0f), Mass = 3f,
            ShapeType = "capsule", Radius = 0.08f, Height = 0.30f, Direction = 0,
            UnityAnchor = new(0.16f, 0f, 0f),
            UnityAxis = new(0f, -1f, 0f), UnitySecondaryAxis = new(0f, 0f, 1f),
            LowX = 0f, HighX = 160f, LimY = 0f, LimZ = 0f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.85f, 0.65f, 0.45f)
        },
        new() {
            Name = "hand_L", Parent = "lower_arm_L",
            UnityLocalPos = new(-0.231000f, 0f, 0f), Mass = 2f,
            ShapeType = "sphere", Radius = 0.08f,
            UnityAnchor = new(0f, 0f, 0f),
            UnityAxis = new(1f, 0f, 0f), UnitySecondaryAxis = new(0f, 0f, 1f),
            LowX = 0f, HighX = 0f, LimY = 0f, LimZ = 0f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.92f, 0.72f, 0.48f)
        },
        new() {
            Name = "upper_arm_R", Parent = "chest",
            UnityLocalPos = new(0.412500f, 0f, 0f), Mass = 4f,
            ShapeType = "capsule", Radius = 0.08f, Height = 0.33f, Direction = 0,
            UnityAnchor = new(-0.18f, 0f, 0f),
            UnityAxis = new(0f, 1f, 0f), UnitySecondaryAxis = new(0f, 0f, 1f),
            LowX = -60f, HighX = 120f, LimY = 100f, LimZ = 0f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.28f, 0.54f, 0.85f)
        },
        new() {
            Name = "lower_arm_R", Parent = "upper_arm_R",
            UnityLocalPos = new(0.330000f, 0f, 0f), Mass = 3f,
            ShapeType = "capsule", Radius = 0.08f, Height = 0.30f, Direction = 0,
            UnityAnchor = new(-0.16f, 0f, 0f),
            UnityAxis = new(0f, 1f, 0f), UnitySecondaryAxis = new(0f, 0f, 1f),
            LowX = 0f, HighX = 160f, LimY = 0f, LimZ = 0f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.85f, 0.65f, 0.45f)
        },
        new() {
            Name = "hand_R", Parent = "lower_arm_R",
            UnityLocalPos = new(0.231000f, 0f, 0f), Mass = 2f,
            ShapeType = "sphere", Radius = 0.08f,
            UnityAnchor = new(0f, 0f, 0f),
            UnityAxis = new(1f, 0f, 0f), UnitySecondaryAxis = new(0f, 0f, 1f),
            LowX = 0f, HighX = 0f, LimY = 0f, LimZ = 0f,
            DoneOnGround = true, PenalizeOnGround = true, GroundPenalty = -1f,
            Color = new(0.92f, 0.72f, 0.48f)
        },
    };

    /// <summary>
    /// Builds all 16 RigidBody3D nodes and 15 Generic6DofJoint3D nodes under <paramref name="root"/>.
    /// Returns (orderedListInUnityOrder, dictByName).
    /// </summary>
    public static (List<UnityBodyPart> OrderedList, Dictionary<string, UnityBodyPart> Dict) Build(
        Node3D root,
        float spawnHipHeight = 0.85f,
        JointDriveMode driveMode = JointDriveMode.Implicit,
        bool nativeAngularLimits = false,
        float gravityScale = 1f,
        float friction = 0.6f)
    {
        var dict = new Dictionary<string, UnityBodyPart>();
        var worldUnityPositions = new Dictionary<string, Vector3>();

        // 1. Create all 16 RigidBody3Ds with exact Unity hierarchy positions
        foreach (var spec in Specs)
        {
            Vector3 unityWorldPos = spec.Parent == null
                ? new Vector3(0f, spawnHipHeight, 0f)
                : worldUnityPositions[spec.Parent] + spec.UnityLocalPos;
            worldUnityPositions[spec.Name] = unityWorldPos;

            Vector3 godotPos = UnityConversion.FlipZ(unityWorldPos);

            var rb = new RigidBody3D
            {
                Name = spec.Name,
                Position = godotPos,
                Mass = spec.Mass,
                GravityScale = gravityScale,
                LinearDamp = 0.05f,
                AngularDamp = 0.05f,
                CanSleep = false,
                ContinuousCd = false,
                ContactMonitor = true,
                MaxContactsReported = 4,
                CollisionLayer = 2, // Isolated from self-collision
                CollisionMask = 1,  // Collides with floor (layer 1)
                PhysicsMaterialOverride = new PhysicsMaterial { Friction = friction, Bounce = 0.0f },
            };

            if (driveMode == JointDriveMode.PhysX)
            {
                // Display only: PhysxRagdollSolver moves it
                rb.FreezeMode = RigidBody3D.FreezeModeEnum.Static;
                rb.Freeze = true;
                rb.ContactMonitor = false;
                rb.CollisionLayer = 0;
                rb.CollisionMask = 0;
            }

            if (driveMode == JointDriveMode.Native)
            {
                // Unity has no world damping; Godot would add its default 0.1 to the prefab's 0.05
                rb.LinearDampMode = RigidBody3D.DampMode.Replace;
                rb.AngularDampMode = RigidBody3D.DampMode.Replace;
            }

            // Add collider & matching visual mesh
            var (shape, mesh, localOffsetGodot, rotDeg) = CreateShapeAndMesh(spec);
            var col = new CollisionShape3D
            {
                Name = spec.Name + "_col",
                Shape = shape,
                Position = localOffsetGodot,
                RotationDegrees = rotDeg
            };
            rb.AddChild(col);

            var mat = new StandardMaterial3D
            {
                AlbedoColor = spec.Color,
                Roughness = 0.55f,
                Metallic = 0.1f
            };
            var meshInst = new MeshInstance3D
            {
                Name = spec.Name + "_mesh",
                Mesh = mesh,
                MaterialOverride = mat,
                Position = localOffsetGodot,
                RotationDegrees = rotDeg
            };
            rb.AddChild(meshInst);

            // Small visor indicator on head so facing direction is unmistakable
            if (spec.Name == "head")
            {
                var visor = new MeshInstance3D
                {
                    Name = "visor",
                    Mesh = new BoxMesh { Size = new Vector3(0.24f, 0.07f, 0.08f) },
                    Position = new Vector3(0f, 0.04f, -0.20f), // Godot forward is -Z
                    MaterialOverride = new StandardMaterial3D
                    {
                        AlbedoColor = new Color(0.1f, 0.9f, 1.0f),
                        EmissionEnabled = true,
                        Emission = new Color(0.1f, 0.9f, 1.0f),
                        EmissionEnergyMultiplier = 0.6f
                    }
                };
                rb.AddChild(visor);
            }
            // Visual joint caps (non-colliding) for cleaner humanoid silhouette
            else if (spec.Name == "shinL" || spec.Name == "shinR" || spec.Name == "lower_arm_L" || spec.Name == "lower_arm_R")
            {
                var cap = new MeshInstance3D
                {
                    Name = spec.Name + "_jointcap",
                    Mesh = new SphereMesh { Radius = spec.Radius * 1.12f, Height = spec.Radius * 2.24f },
                    Position = UnityConversion.FlipZ(spec.UnityAnchor),
                    MaterialOverride = new StandardMaterial3D
                    {
                        AlbedoColor = new Color(0.14f, 0.18f, 0.24f),
                        Roughness = 0.45f,
                        Metallic = 0.35f
                    }
                };
                rb.AddChild(cap);
            }

            root.AddChild(rb);

            var bp = new UnityBodyPart
            {
                Name = spec.Name,
                ParentName = spec.Parent,
                Body = rb,
                StartingTransform = rb.GlobalTransform,
                InitialUnityLocalRot = Quaternion.Identity,
                UnityJointFrame = UnityConversion.JointFrameQuaternion(spec.UnityAxis, spec.UnitySecondaryAxis),
                LowAngularXLimit = spec.LowX,
                HighAngularXLimit = spec.HighX,
                AngularYLimit = spec.LimY,
                AngularZLimit = spec.LimZ,
                UnityAxis = spec.UnityAxis,
                UnitySecondaryAxis = spec.UnitySecondaryAxis,
                AgentDoneOnGroundContact = spec.DoneOnGround,
                PenalizeGroundContact = spec.PenalizeOnGround,
                GroundContactPenalty = spec.GroundPenalty,
                MaxJointSpring = MaxJointSpring,
                JointDampen = JointDampen,
                MaxJointForceLimit = MaxJointForceLimit,
                CurrentStrength = spec.Parent == null ? 0f : MaxJointForceLimit
            };
            dict[spec.Name] = bp;
        }

        // 2. Link parents and create 15 Generic6DofJoint3D constraints (linearly locked)
        foreach (var spec in Specs)
        {
            if (spec.Parent == null)
                continue;

            var childBp = dict[spec.Name];
            var parentBp = dict[spec.Parent];
            childBp.ParentBody = parentBp.Body;
            if (driveMode == JointDriveMode.PhysX)
                continue;

            // Anchor position in world Godot space (exact Unity ConfigurableJoint m_Anchor)
            Vector3 anchorUnityWorld = worldUnityPositions[spec.Name] + spec.UnityAnchor;
            Vector3 anchorGodotWorld = UnityConversion.FlipZ(anchorUnityWorld);

            var joint = new Generic6DofJoint3D
            {
                Name = $"{spec.Name}_joint",
                Position = anchorGodotWorld,
                // Native springs act on the joint axes, so they must match Unity's joint frame
                Quaternion = driveMode == JointDriveMode.Native
                    ? UnityConversion.FlipQuaternion(childBp.UnityJointFrame)
                    : Quaternion.Identity,
                ExcludeNodesFromCollision = true
            };
            // Lock all 3 linear DOFs (ball-socket/hinge anchor)
            joint.Set("linear_limit_x/enabled", true);
            joint.Set("linear_limit_x/lower_distance", 0f);
            joint.Set("linear_limit_x/upper_distance", 0f);
            joint.Set("linear_limit_y/enabled", true);
            joint.Set("linear_limit_y/lower_distance", 0f);
            joint.Set("linear_limit_y/upper_distance", 0f);
            joint.Set("linear_limit_z/enabled", true);
            joint.Set("linear_limit_z/lower_distance", 0f);
            joint.Set("linear_limit_z/upper_distance", 0f);

            // Soft angular freedom on 6DOF (PD drive handles target rotation & stiffness;
            // exact hard limits for each axis are kept permissive here to prevent axis-order
            // lockup between Unity ConfigurableJoint ZXY and Godot Generic6DOF XYZ).
            // Tightly lock wrist joints (hand_L, hand_R have 0,0,0 limits in prefab).
            if (spec.LowX == 0f && spec.HighX == 0f && spec.LimY == 0f && spec.LimZ == 0f)
            {
                joint.Set("angular_limit_x/enabled", true);
                joint.Set("angular_limit_x/lower_angle", -0.01f);
                joint.Set("angular_limit_x/upper_angle", 0.01f);
                joint.Set("angular_limit_y/enabled", true);
                joint.Set("angular_limit_y/lower_angle", -0.01f);
                joint.Set("angular_limit_y/upper_angle", 0.01f);
                joint.Set("angular_limit_z/enabled", true);
                joint.Set("angular_limit_z/lower_angle", -0.01f);
                joint.Set("angular_limit_z/upper_angle", 0.01f);
            }
            else
            {
                bool limits = driveMode == JointDriveMode.Native && nativeAngularLimits;
                SetAngularLimit(joint, "angular_limit_x", limits, spec.LowX, spec.HighX);
                SetAngularLimit(joint, "angular_limit_y", limits, -spec.LimY, spec.LimY);
                SetAngularLimit(joint, "angular_limit_z", limits, -spec.LimZ, spec.LimZ);
            }

            root.AddChild(joint);
            // Unity's ConfigurableJoint measures the connected body (parent) relative to the child.
            // Swing/twist limits are only equivalent if the native joint uses the same order.
            bool childFirst = driveMode == JointDriveMode.Native;
            joint.NodeA = (childFirst ? childBp : parentBp).Body.GetPath();
            joint.NodeB = (childFirst ? parentBp : childBp).Body.GetPath();
            childBp.Joint = joint;
        }

        // 3. Produce list in exact Unity WalkerAgent.Initialize() order
        var ordered = new List<UnityBodyPart>(UnityBodyOrder.Length);
        foreach (var name in UnityBodyOrder)
            ordered.Add(dict[name]);

        return (ordered, dict);
    }

    /// <summary>Creates the same ragdoll in a <see cref="PhysxRagdollSolver"/> and links it to the body parts.</summary>
    public static PhysxRagdollSolver BuildPhysxSolver(Dictionary<string, UnityBodyPart> parts)
    {
        var solver = new PhysxRagdollSolver();
        foreach (var spec in Specs)
        {
            parts[spec.Name].SimBody = spec.ShapeType switch
            {
                "sphere" => solver.AddSphere(spec.Mass, spec.Radius),
                "box" => solver.AddBox(spec.Mass, UnityBodyPart.ToNumerics(spec.BoxSize), UnityBodyPart.ToNumerics(spec.BoxCenter)),
                _ => solver.AddCapsule(spec.Mass, spec.Radius, spec.Height,
                    spec.Direction == 0 ? System.Numerics.Vector3.UnitX : System.Numerics.Vector3.UnitY)
            };
        }
        foreach (var spec in Specs)
        {
            if (spec.Parent == null)
                continue;
            var bp = parts[spec.Name];
            bp.SimJoint = solver.AddJoint(spec.Name, bp.SimBody, parts[spec.Parent].SimBody,
                UnityBodyPart.ToNumerics(spec.UnityAnchor), UnityBodyPart.ToNumerics(spec.UnityLocalPos), UnityBodyPart.ToNumerics(bp.UnityJointFrame),
                new System.Numerics.Vector3(spec.LowX, -spec.LimY, -spec.LimZ), new System.Numerics.Vector3(spec.HighX, spec.LimY, spec.LimZ),
                bp.MaxJointSpring, bp.JointDampen);
        }
        solver.Finish();
        return solver;
    }

    private static void SetAngularLimit(Generic6DofJoint3D joint, string axis, bool enabled, float lowDeg, float highDeg)
    {
        joint.Set(axis + "/lower_angle", Mathf.DegToRad(lowDeg));
        joint.Set(axis + "/upper_angle", Mathf.DegToRad(highDeg));
        joint.Set(axis + "/enabled", enabled);
    }

    private static (Shape3D, Mesh, Vector3, Vector3) CreateShapeAndMesh(PartSpec spec)
    {
        if (spec.ShapeType == "sphere")
        {
            var s = new SphereShape3D { Radius = spec.Radius };
            var m = new SphereMesh { Radius = spec.Radius, Height = spec.Radius * 2f };
            return (s, m, Vector3.Zero, Vector3.Zero);
        }
        if (spec.ShapeType == "box")
        {
            var s = new BoxShape3D { Size = spec.BoxSize };
            var m = new BoxMesh { Size = spec.BoxSize };
            return (s, m, UnityConversion.FlipZ(spec.BoxCenter), Vector3.Zero);
        }
        // capsule: Godot CapsuleShape3D is along Y axis; Unity direction=0 is X, 1 is Y, 2 is Z
        var capShape = new CapsuleShape3D { Radius = spec.Radius, Height = Mathf.Max(spec.Height, spec.Radius * 2f + 0.01f) };
        var capMesh = new CapsuleMesh { Radius = spec.Radius, Height = Mathf.Max(spec.Height, spec.Radius * 2f + 0.01f) };
        var rotDeg = spec.Direction switch
        {
            0 => new Vector3(0f, 0f, 90f),
            2 => new Vector3(90f, 0f, 0f),
            _ => Vector3.Zero
        };
        return (capShape, capMesh, Vector3.Zero, rotDeg);
    }
}
