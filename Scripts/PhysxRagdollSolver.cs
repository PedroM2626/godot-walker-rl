using System;
using System.Collections.Generic;
using System.Numerics;

namespace GodotWalkerUnityTransfer;

/// <summary>
/// Small re-implementation of the parts of PhysX 4's PGS solver that Unity's Walker depends on.
/// Everything is in Unity space (left-handed, Y up) and the ground is the plane y = 0.
///
/// Walker.onnx was trained against a solver that stops after 12 iterations, before the joints converge, so
/// the result depends on the order in which joints are solved. Jolt converges differently and cannot
/// reproduce it. The order and the details below were checked against Unity's ExpertWalker.demo.
/// </summary>
public sealed class PhysxRagdollSolver
{
    public const int TicksPerSecond = 75;       // Walker.unity: fixedDeltaTime 0.01333
    private const float Dt = 1f / TicksPerSecond;
    private const int PositionIterations = 12;  // Walker.unity: default solver iterations
    private const int VelocityIterations = 12;
    private const int FrictionIterations = 3;   // PhysX solves friction only in the last 3 position iterations
    private const float Gravity = 9.81f * 1.5f;
    private const float Friction = 0.6f;        // Applied at each of the two patch anchors
    private const float Damping = 0.05f;        // Linear and angular drag in WalkerRagdoll.prefab
    private const float MaxAngularSpeed = 50f;  // JointDriveController.k_MaxAngularVelocity
    private const float MaxDepenetrationSpeed = 10f;
    private const float ContactErp = 0.8f;
    private const float ContactDistance = 0.04f; // Gap at which the recorded feet still report ground contact
    private const float AnchorSlip = 0.025f;
    private const float LimitPad = 0.1f;

    /// <summary>
    /// Joints in solving order (by child body). Each partition only holds joints that share no body, as in
    /// PhysX. The prefab does not state this order: it is the one that best reproduces the recording.
    /// </summary>
    private static readonly string[] SolveOrder =
    {
        "hand_R", "footR", "hand_L", "upper_arm_L", "shinL", "thighR",
        "lower_arm_R", "head", "footL", "thighL", "shinR", "lower_arm_L",
        "spine", "upper_arm_R",
        "chest"
    };

    public sealed class Body
    {
        public Vector3 Position;                // Transform position
        public Quaternion Rotation = Quaternion.Identity;
        public Vector3 LinearVelocity;          // Of the centre of mass
        public Vector3 AngularVelocity;
        public bool TouchingGround;

        internal float InvMass, Radius;
        internal Vector3 InvInertia, CenterOfMass;
        internal Vector3[] Points;              // Sphere centre, capsule ends or box corners (local)
        // Every shape is a local box (a point or a segment for spheres and capsules) grown by a radius
        internal Vector3 CoreMin, CoreMax;
        internal float CoreRadius, BoundingRadius;
        internal Vector3 WorldCenter, MotionLinear, MotionAngular;
        internal float Xx, Xy, Xz, Yy, Yz, Zz;  // World inverse inertia
        internal Anchor Anchor0, Anchor1;
        internal int AnchorCount;

        internal Vector3 ApplyInvInertia(Vector3 v) => new(
            Xx * v.X + Xy * v.Y + Xz * v.Z, Xy * v.X + Yy * v.Y + Yz * v.Z, Xz * v.X + Yz * v.Y + Zz * v.Z);

        public void Teleport(Vector3 position, Quaternion rotation)
        {
            Position = position;
            Rotation = rotation;
            LinearVelocity = AngularVelocity = Vector3.Zero;
            TouchingGround = false;
            AnchorCount = 0;
        }
    }

    internal struct Anchor
    {
        public Vector3 Local, World;
        public bool Slipped;
    }

    public sealed class Joint
    {
        public Quaternion Target = Quaternion.Identity; // ConfigurableJoint.targetRotation
        public float MaxForce;                          // slerpDrive.maximumForce

        internal Body Child, Parent;
        internal Vector3 ChildAnchor, ParentAnchor;
        internal Quaternion Frame;
        internal Vector3 Low, High;                     // Radians; equal values mean a locked axis
        internal float Spring, Damper;
    }

    private enum RowKind { Drive, Limit, AngularLock, LinearLock, Contact, Friction }

    // One constraint row. Its velocity is Linear·(v0 - v1) + Angular0·w0 - Angular1·w1
    private struct Row
    {
        public RowKind Kind;
        public Body Body0, Body1;
        public Vector3 Linear, Angular0, Angular1;
        public Vector3 DeltaLinear0, DeltaLinear1, DeltaAngular0, DeltaAngular1;
        public float Error, Response;
        public float VelocityScale, ImpulseScale, Bias, FinalBias; // FinalBias is used in the velocity iterations
        public float Min, Max, Impulse;
    }

    private struct Contact
    {
        public Body Body; // Null for contacts between body parts, which keep no friction anchors
        public int Start, FrictionStart, End;
    }

    private readonly List<Body> _bodies = new();
    private readonly Dictionary<string, Joint> _jointsByChild = new();
    private readonly List<Joint> _joints = new();
    private readonly List<Contact> _contacts = new(); // Between body parts first, then with the ground
    private readonly List<(Body, Body)> _pairs = new();
    private readonly Row[] _rows = new Row[512];
    private int _rowCount, _jointRowCount;

    public Body AddSphere(float mass, float radius)
    {
        float i = 0.4f * mass * radius * radius;
        return AddBody(mass, new Vector3(i), Vector3.Zero, new[] { Vector3.Zero }, radius);
    }

    /// <param name="axis">Unit axis of the capsule (X or Y); <paramref name="height"/> includes both caps.</param>
    public Body AddCapsule(float mass, float radius, float height, Vector3 axis)
    {
        float h = height - 2f * radius, r2 = radius * radius;
        float cylinder = r2 * h, caps = 4f / 3f * r2 * radius;
        float mc = mass * cylinder / (cylinder + caps), ms = mass - mc;
        float along = mc * r2 / 2f + ms * 0.4f * r2;
        float across = mc * (h * h / 12f + r2 / 4f) + ms * (0.4f * r2 + h * h / 4f + 3f / 8f * h * radius);
        var inertia = new Vector3(across) + axis * (along - across);
        return AddBody(mass, inertia, Vector3.Zero, new[] { axis * (h / 2f), axis * (-h / 2f) }, radius);
    }

    public Body AddBox(float mass, Vector3 size, Vector3 center)
    {
        var s = size * size;
        var inertia = new Vector3(s.Y + s.Z, s.X + s.Z, s.X + s.Y) * (mass / 12f);
        var corners = new Vector3[8];
        for (int i = 0; i < 8; i++)
            corners[i] = center + size * 0.5f * new Vector3((i & 1) * 2 - 1, (i >> 1 & 1) * 2 - 1, (i >> 2 & 1) * 2 - 1);
        return AddBody(mass, inertia, center, corners, 0f);
    }

    private Body AddBody(float mass, Vector3 inertia, Vector3 center, Vector3[] points, float radius)
    {
        var body = new Body { InvMass = 1f / mass, InvInertia = Vector3.One / inertia, CenterOfMass = center, Points = points, Radius = radius };
        body.CoreMin = body.CoreMax = points[0];
        foreach (var p in points)
        {
            body.CoreMin = Vector3.Min(body.CoreMin, p);
            body.CoreMax = Vector3.Max(body.CoreMax, p);
            body.BoundingRadius = MathF.Max(body.BoundingRadius, p.Length() + radius);
        }
        // Round the foot's edges slightly, so closest points stay well defined when shapes touch
        float rounding = radius > 0f ? 0f : 0.02f;
        body.CoreMin += new Vector3(rounding);
        body.CoreMax -= new Vector3(rounding);
        body.CoreRadius = radius + rounding;
        _bodies.Add(body);
        return body;
    }

    /// <param name="parentOffset">Rest position of the child relative to the parent (rest rotations are identity).</param>
    /// <param name="lowDegrees">Lower limits of the joint's X, Y and Z axes; equal to the upper ones when locked.</param>
    public Joint AddJoint(string childName, Body child, Body parent, Vector3 anchor, Vector3 parentOffset, Quaternion frame,
        Vector3 lowDegrees, Vector3 highDegrees, float spring, float damper)
    {
        var joint = new Joint
        {
            Child = child, Parent = parent, ChildAnchor = anchor, ParentAnchor = parentOffset + anchor, Frame = frame,
            Low = lowDegrees * (MathF.PI / 180f), High = highDegrees * (MathF.PI / 180f),
            // PhysX measures the error as 2*sin(angle/2)/2 and its rows are half as long, hence a quarter of the prefab's gains
            Spring = spring * 0.25f, Damper = damper * 0.25f
        };
        _jointsByChild[childName] = joint;
        return joint;
    }

    public void Finish()
    {
        _joints.Clear();
        foreach (var name in SolveOrder)
            _joints.Add(_jointsByChild[name]);

        // All parts collide with each other, except those joined directly
        _pairs.Clear();
        for (int i = 0; i < _bodies.Count; i++)
        {
            for (int k = i + 1; k < _bodies.Count; k++)
            {
                Body a = _bodies[i], b = _bodies[k];
                if (!_joints.Exists(j => j.Child == a && j.Parent == b || j.Child == b && j.Parent == a))
                    _pairs.Add((a, b));
            }
        }
    }

    /// <summary>True if the body is within <paramref name="margin"/> of an axis-aligned cube.</summary>
    public static bool TouchesCube(Body body, Vector3 cubeCenter, float halfSize, float margin)
    {
        var closest = ClosestCorePoint(body, cubeCenter) - cubeCenter;
        var outside = Vector3.Max(Vector3.Abs(closest) - new Vector3(halfSize), Vector3.Zero);
        return outside.Length() <= body.CoreRadius + margin;
    }

    public void Step()
    {
        _rowCount = 0;
        _contacts.Clear();

        foreach (var b in _bodies)
        {
            b.LinearVelocity = (b.LinearVelocity - new Vector3(0f, Gravity * Dt, 0f)) * (1f - Damping * Dt);
            b.AngularVelocity *= 1f - Damping * Dt;
            float speed = b.AngularVelocity.Length();
            if (speed > MaxAngularSpeed)
                b.AngularVelocity *= MaxAngularSpeed / speed;
            b.WorldCenter = b.Position + Vector3.Transform(b.CenterOfMass, b.Rotation);
            UpdateInertia(b);
        }

        foreach (var joint in _joints)
            AddJointRows(joint);
        _jointRowCount = _rowCount;
        foreach (var (a, b) in _pairs)
            AddSelfContactRows(a, b);
        foreach (var b in _bodies)
            AddGroundContactRows(b);

        for (int i = 0; i < PositionIterations; i++)
            Iterate(final: false, friction: PositionIterations - i <= FrictionIterations);
        // Poses move with the velocities that correct errors; the velocities that are kept do not include the correction
        foreach (var b in _bodies)
        {
            b.MotionLinear = b.LinearVelocity;
            b.MotionAngular = b.AngularVelocity;
        }
        for (int i = 0; i < VelocityIterations; i++)
            Iterate(final: true, friction: true);

        foreach (var b in _bodies)
        {
            b.WorldCenter += b.MotionLinear * Dt;
            float speed = b.MotionAngular.Length();
            if (speed > 1e-9f)
                b.Rotation = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(b.MotionAngular / speed, speed * Dt) * b.Rotation);
            b.Position = b.WorldCenter - Vector3.Transform(b.CenterOfMass, b.Rotation);
        }
    }

    private static void UpdateInertia(Body b)
    {
        Vector3 x = Vector3.Transform(Vector3.UnitX, b.Rotation), y = Vector3.Transform(Vector3.UnitY, b.Rotation), z = Vector3.Transform(Vector3.UnitZ, b.Rotation);
        var i = b.InvInertia;
        b.Xx = i.X * x.X * x.X + i.Y * y.X * y.X + i.Z * z.X * z.X;
        b.Yy = i.X * x.Y * x.Y + i.Y * y.Y * y.Y + i.Z * z.Y * z.Y;
        b.Zz = i.X * x.Z * x.Z + i.Y * y.Z * y.Z + i.Z * z.Z * z.Z;
        b.Xy = i.X * x.X * x.Y + i.Y * y.X * y.Y + i.Z * z.X * z.Y;
        b.Xz = i.X * x.X * x.Z + i.Y * y.X * y.Z + i.Z * z.X * z.Z;
        b.Yz = i.X * x.Y * x.Z + i.Y * y.Y * y.Z + i.Z * z.Y * z.Z;
    }

    private ref Row AddRow(RowKind kind, Body body0, Body body1, Vector3 linear, Vector3 angular0, Vector3 angular1, float error)
    {
        ref var r = ref _rows[_rowCount++];
        r = new Row
        {
            Kind = kind, Body0 = body0, Body1 = body1, Linear = linear, Angular0 = angular0, Angular1 = angular1,
            Error = error, ImpulseScale = 1f, Min = float.MinValue, Max = float.MaxValue
        };
        UpdateResponse(ref r);
        return ref r;
    }

    private static void UpdateResponse(ref Row r)
    {
        r.DeltaLinear0 = r.Linear * r.Body0.InvMass;
        r.DeltaAngular0 = r.Body0.ApplyInvInertia(r.Angular0);
        r.Response = Vector3.Dot(r.Linear, r.DeltaLinear0) + Vector3.Dot(r.Angular0, r.DeltaAngular0);
        if (r.Body1 == null)
            return;
        r.DeltaLinear1 = r.Linear * r.Body1.InvMass;
        r.DeltaAngular1 = r.Body1.ApplyInvInertia(r.Angular1);
        r.Response += Vector3.Dot(r.Linear, r.DeltaLinear1) + Vector3.Dot(r.Angular1, r.DeltaAngular1);
    }

    /// <summary>Adds one joint's rows in PhysX's order: drive, limits, angular locks, linear locks.</summary>
    private void AddJointRows(Joint j)
    {
        int start = _rowCount;
        Body child = j.Child, parent = j.Parent;
        Quaternion qc = child.Rotation * j.Frame, qp = parent.Rotation * j.Frame;
        if (Quaternion.Dot(qc, qp) < 0f)
            qp = -qp;
        var q = Quaternion.Conjugate(qc) * qp; // Parent relative to child, which is how Unity measures the joint

        if (j.MaxForce > 0f)
            AddDriveRows(j, qc, qp, q);

        // Swing (Y, Z) and twist (X) angles
        float n = MathF.Sqrt(q.X * q.X + q.W * q.W);
        float tx = n > 1e-6f ? q.X / n : 0f, tw = n > 1e-6f ? q.W / n : 1f;
        var angles = new Vector3(
            MathF.IEEERemainder(2f * MathF.Atan2(tx, tw), 2f * MathF.PI),
            4f * MathF.Atan2(q.Y * tw - q.Z * tx, 1f + n),
            4f * MathF.Atan2(q.Z * tw + q.Y * tx, 1f + n));
        Vector3 twist = Vector3.Transform(Vector3.UnitX, qp);
        Vector3 childY = Vector3.Transform(Vector3.UnitY, qc), childZ = Vector3.Transform(Vector3.UnitZ, qc);

        bool cone = j.Low.Y != j.High.Y && j.Low.Z != j.High.Z;
        if (cone)
            AddConeLimit(j, angles.Y, angles.Z, qc);
        for (int i = 0; i < (cone ? 1 : 3); i++)
        {
            var axis = i == 0 ? twist : i == 1 ? Vector3.Cross(childZ, twist) : Vector3.Cross(twist, childY);
            if (j.Low[i] == j.High[i])
            {
                float error = i == 0 ? 2f * q.X : i == 1 ? -Vector3.Dot(twist, childZ) : Vector3.Dot(twist, childY);
                AddRow(RowKind.AngularLock, child, parent, default, -axis, -axis, error);
                continue;
            }

            float length = axis.Length();
            if (length < 1e-3f)
                continue;
            axis /= length;
            float above = j.High[i] - angles[i], below = angles[i] - j.Low[i];
            if (above < LimitPad)
                AddRow(RowKind.Limit, child, parent, default, axis, axis, above).Min = 0f;
            if (below < LimitPad)
                AddRow(RowKind.Limit, child, parent, default, -axis, -axis, below).Min = 0f;
        }

        // Anchors stay together
        Vector3 pc = child.Position + Vector3.Transform(j.ChildAnchor, child.Rotation);
        Vector3 pp = parent.Position + Vector3.Transform(j.ParentAnchor, parent.Rotation);
        for (int i = 0; i < 3; i++)
        {
            var axis = i == 0 ? Vector3.Transform(Vector3.UnitX, qc) : i == 1 ? childY : childZ;
            AddRow(RowKind.LinearLock, child, parent, axis,
                Vector3.Cross(pp - child.WorldCenter, axis), Vector3.Cross(pp - parent.WorldCenter, axis), Vector3.Dot(pc - pp, axis));
        }

        OrthogonalizeLocks(start);

        for (int i = start; i < _rowCount; i++)
        {
            ref var r = ref _rows[i];
            if (r.Kind == RowKind.Drive || r.Response < 1e-8f)
                continue;
            r.VelocityScale = -1f / r.Response;
            r.Bias = r.VelocityScale * r.Error / Dt;
            r.FinalBias = r.Kind == RowKind.Limit && r.Error > 0f ? r.Bias : 0f;
        }
    }

    /// <summary>When both swing axes are limited, PhysX uses an elliptical cone instead of two separate limits.</summary>
    private void AddConeLimit(Joint j, float angleY, float angleZ, Quaternion qc)
    {
        // The ellipse is defined on tan(angle / 4)
        float y = MathF.Tan(angleY / 4f), z = MathF.Tan(angleZ / 4f);
        float ry = MathF.Tan(j.High.Y / 4f), rz = MathF.Tan(j.High.Z / 4f);
        if (MathF.Abs(y) < 1e-3f * ry && MathF.Abs(z) < 1e-3f * rz)
            return;

        // Newton search for the closest point of the ellipse
        float t = MathF.Atan2(z / rz, y / ry);
        for (int i = 0; i < 6; i++)
        {
            float c = MathF.Cos(t), s = MathF.Sin(t), dy = ry * c - y, dz = rz * s - z;
            float slope = rz * c * dz - ry * s * dy;
            float curvature = ry * ry * s * s + rz * rz * c * c - dy * ry * c - dz * rz * s;
            t -= slope / MathF.Max(curvature, 1e-5f);
        }
        var normal = Vector3.Normalize(new Vector3(0f, MathF.Cos(t) / ry, MathF.Sin(t) / rz));
        float gap = 4f * ((ry * MathF.Cos(t) - y) * normal.Y + (rz * MathF.Sin(t) - z) * normal.Z);
        if (gap >= LimitPad)
            return;
        var axis = Vector3.Transform(normal, qc);
        AddRow(RowKind.Limit, j.Child, j.Parent, default, axis, axis, gap).Min = 0f;
    }

    private void AddDriveRows(Joint j, Quaternion qc, Quaternion qp, Quaternion q)
    {
        var target = Quaternion.Dot(q, j.Target) < 0f ? -j.Target : j.Target;
        var delta = Quaternion.Conjugate(target) * q;
        var error = new Vector3(delta.X, delta.Y, delta.Z) * 2f;

        // Derivative of 2*imaginary(conj(a) * b) with respect to the relative angular velocity
        var a = qc * target;
        Vector3 va = new(a.X, a.Y, a.Z), vb = new(qp.X, qp.Y, qp.Z), c = vb * a.W + va * qp.W;
        float d = a.W * qp.W - Vector3.Dot(va, vb);

        for (int i = 0; i < 3; i++)
        {
            // The drive has no effect on locked axes. This leaves a raised thigh loose sideways, as recorded in Unity
            if (j.Low[i] == j.High[i])
                continue;
            var axis = va * vb[i] + vb * va[i] + (i == 0 ? new Vector3(d, c.Z, -c.Y) : i == 1 ? new Vector3(-c.Z, d, c.X) : new Vector3(c.Y, -c.X, d));
            ref var r = ref AddRow(RowKind.Drive, j.Child, j.Parent, default, -axis, -axis, error[i]);
            float softness = Dt * (Dt * j.Spring + j.Damper);
            float x = 1f / (1f + softness * r.Response);
            r.VelocityScale = -x * softness;
            r.ImpulseScale = 1f - x;
            r.Bias = r.FinalBias = -x * Dt * j.Spring * error[i];
            r.Max = j.MaxForce * 0.5f * Dt;
            r.Min = -r.Max;
        }
    }

    /// <summary>Makes a joint's lock rows mass-orthogonal, so a single pass satisfies all of them.</summary>
    private void OrthogonalizeLocks(int start)
    {
        for (int i = _rowCount - 2; i >= start; i--)
        {
            ref var r = ref _rows[i];
            if (r.Kind < RowKind.AngularLock)
                break;
            for (int k = _rowCount - 1; k > i; k--)
            {
                ref var s = ref _rows[k];
                if (s.Response < 1e-9f)
                    continue;
                float f = (Vector3.Dot(r.Linear, s.DeltaLinear0 + s.DeltaLinear1) + Vector3.Dot(r.Angular0, s.DeltaAngular0)
                    + Vector3.Dot(r.Angular1, s.DeltaAngular1)) / s.Response;
                r.Linear -= s.Linear * f;
                r.Angular0 -= s.Angular0 * f;
                r.Angular1 -= s.Angular1 * f;
                r.Error -= s.Error * f;
            }
            UpdateResponse(ref r);
        }
    }

    private static Vector3 ClosestCorePoint(Body b, Vector3 p)
    {
        var local = Vector3.Transform(p - b.Position, Quaternion.Conjugate(b.Rotation));
        return b.Position + Vector3.Transform(Vector3.Clamp(local, b.CoreMin, b.CoreMax), b.Rotation);
    }

    private void AddSelfContactRows(Body a, Body b)
    {
        float reach = a.BoundingRadius + b.BoundingRadius + ContactDistance;
        if ((a.Position - b.Position).LengthSquared() > reach * reach)
            return;

        // Alternating projections converge to the closest points of two convex shapes
        Vector3 pa = ClosestCorePoint(a, b.Position), pb = default;
        for (int i = 0; i < 12; i++)
        {
            pb = ClosestCorePoint(b, pa);
            pa = ClosestCorePoint(a, pb);
        }
        var normal = pa - pb;
        float distance = normal.Length(), gap = distance - a.CoreRadius - b.CoreRadius;
        if (gap > ContactDistance || distance < 1e-5f)
            return;
        normal /= distance;

        var point = (pa - normal * a.CoreRadius + pb + normal * b.CoreRadius) * 0.5f;
        Vector3 ra = point - a.WorldCenter, rb = point - b.WorldCenter;
        int start = _rowCount;
        SetContactBias(ref AddRow(RowKind.Contact, a, b, normal, Vector3.Cross(ra, normal), Vector3.Cross(rb, normal), gap));

        var slide = a.LinearVelocity - b.LinearVelocity;
        slide -= normal * Vector3.Dot(slide, normal);
        if (slide.LengthSquared() < 1e-8f)
            slide = Vector3.Cross(normal, MathF.Abs(normal.X) < 0.7f ? Vector3.UnitX : Vector3.UnitY);
        var t0 = Vector3.Normalize(slide);
        var t1 = Vector3.Cross(normal, t0);
        AddSlideRow(t0);
        AddSlideRow(t1);
        _contacts.Add(new Contact { Start = start, FrictionStart = start + 1, End = _rowCount });

        void AddSlideRow(Vector3 t)
        {
            ref var r = ref AddRow(RowKind.Friction, a, b, t, Vector3.Cross(ra, t), Vector3.Cross(rb, t), 0f);
            r.VelocityScale = -1f / r.Response;
        }
    }

    private static void SetContactBias(ref Row r)
    {
        float gap = r.Error;
        r.Min = 0f;
        r.VelocityScale = -1f / r.Response;
        r.Bias = r.VelocityScale * (gap > 0f ? gap / Dt : MathF.Max(gap / Dt * ContactErp, -MaxDepenetrationSpeed));
        r.FinalBias = gap > 0f ? r.Bias : 0f;
    }

    private void AddGroundContactRows(Body b)
    {
        b.TouchingGround = false;
        int start = _rowCount, count = 0;
        Span<Vector3> points = stackalloc Vector3[8];
        foreach (var local in b.Points)
        {
            var p = b.Position + Vector3.Transform(local, b.Rotation);
            p.Y -= b.Radius;
            if (p.Y > ContactDistance)
                continue;
            points[count++] = p;
            SetContactBias(ref AddRow(RowKind.Contact, b, null, Vector3.UnitY, Vector3.Cross(p - b.WorldCenter, Vector3.UnitY), default, p.Y));
        }
        if (count == 0)
        {
            b.AnchorCount = 0;
            return;
        }

        b.TouchingGround = true;
        int frictionStart = _rowCount;
        UpdateAnchors(b, points[..count]);

        var t0 = new Vector3(b.LinearVelocity.X, 0f, b.LinearVelocity.Z);
        t0 = t0.LengthSquared() > 1e-8f ? Vector3.Normalize(t0) : Vector3.UnitX;
        var t1 = Vector3.Cross(Vector3.UnitY, t0);
        for (int i = 0; i < b.AnchorCount * 2; i++)
        {
            var anchor = i < 2 ? b.Anchor0 : b.Anchor1;
            var tangent = i % 2 == 0 ? t0 : t1;
            var p = b.Position + Vector3.Transform(anchor.Local, b.Rotation);
            ref var r = ref AddRow(RowKind.Friction, b, null, tangent, Vector3.Cross(p - b.WorldCenter, tangent), default, Vector3.Dot(p - anchor.World, tangent));
            r.VelocityScale = -1f / r.Response;
            r.Bias = r.VelocityScale * r.Error / Dt;
        }
        _contacts.Add(new Contact { Body = b, Start = start, FrictionStart = frictionStart, End = _rowCount });
    }

    /// <summary>PhysX patch friction: up to two anchors that stick to the ground until they slip.</summary>
    private static void UpdateAnchors(Body b, ReadOnlySpan<Vector3> points)
    {
        for (int i = 0; i < b.AnchorCount; i++)
        {
            var anchor = i == 0 ? b.Anchor0 : b.Anchor1;
            var p = b.Position + Vector3.Transform(anchor.Local, b.Rotation);
            if (b.Anchor0.Slipped || anchor.Slipped || (p - anchor.World).LengthSquared() > AnchorSlip * AnchorSlip)
                b.AnchorCount = 0;
        }
        if (b.AnchorCount == 2)
            return;
        if (b.AnchorCount == 0)
        {
            b.Anchor0 = MakeAnchor(b, points[0]);
            b.AnchorCount = 1;
        }

        var first = b.Position + Vector3.Transform(b.Anchor0.Local, b.Rotation);
        var farthest = first;
        foreach (var p in points)
        {
            if ((p - first).LengthSquared() > (farthest - first).LengthSquared())
                farthest = p;
        }
        if ((farthest - first).LengthSquared() > 1e-4f)
        {
            b.Anchor1 = MakeAnchor(b, farthest);
            b.AnchorCount = 2;
        }
    }

    private static Anchor MakeAnchor(Body b, Vector3 world) =>
        new() { World = world, Local = Vector3.Transform(world - b.Position, Quaternion.Conjugate(b.Rotation)) };

    private void Iterate(bool final, bool friction)
    {
        for (int i = 0; i < _jointRowCount; i++)
            SolveRow(ref _rows[i], final);

        // Contacts come after every joint
        foreach (var c in _contacts)
        {
            float normal = 0f;
            for (int i = c.Start; i < c.FrictionStart; i++)
                normal += SolveRow(ref _rows[i], final);
            if (!friction)
                continue;
            float limit = normal * Friction;
            for (int i = c.FrictionStart; i < c.End; i++)
            {
                ref var r = ref _rows[i];
                r.Min = -limit;
                r.Max = limit;
                if (MathF.Abs(SolveRow(ref r, final)) < limit || c.Body == null)
                    continue;
                if (i - c.FrictionStart < 2)
                    c.Body.Anchor0.Slipped = true;
                else
                    c.Body.Anchor1.Slipped = true;
            }
        }
    }

    private static float SolveRow(ref Row r, bool final)
    {
        Body a = r.Body0, b = r.Body1;
        float velocity = Vector3.Dot(r.Linear, a.LinearVelocity) + Vector3.Dot(r.Angular0, a.AngularVelocity);
        if (b != null)
            velocity -= Vector3.Dot(r.Linear, b.LinearVelocity) + Vector3.Dot(r.Angular1, b.AngularVelocity);

        float impulse = r.Impulse * r.ImpulseScale + velocity * r.VelocityScale + (final ? r.FinalBias : r.Bias);
        impulse = MathF.Min(MathF.Max(impulse, r.Min), r.Max);
        float change = impulse - r.Impulse;
        r.Impulse = impulse;

        a.LinearVelocity += r.DeltaLinear0 * change;
        a.AngularVelocity += r.DeltaAngular0 * change;
        if (b != null)
        {
            b.LinearVelocity -= r.DeltaLinear1 * change;
            b.AngularVelocity -= r.DeltaAngular1 * change;
        }
        return impulse;
    }
}
