using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace GodotWalkerUnityTransfer;

/// <summary>
/// Clean, zero-training 1:1 port of Unity ML-Agents WalkerAgent.cs running the
/// official pretrained Walker.onnx (obs_0: [1,243] -> deterministic_continuous_actions: [1,39])
/// natively via Microsoft.ML.OnnxRuntime inside Godot 4.5.2 Mono.
/// </summary>
public partial class UnityWalkerAgent : Node3D
{
    public const int ExpectedObsSize = 243;
    public const int ExpectedActionSize = 39;

    [Export] public string OnnxModelPath { get; set; } = "res://models/Walker.onnx";
    [Export] public string ResidualOnnxPath { get; set; } = "res://models/residual_delta.onnx";
    [Export] public float ResidualScale { get; set; } = 1.0f;
    [Export] public bool UseResidualModel { get; set; } = true;
    [Export] public Node3D TargetNode { get; set; }
    [Export] public bool UseDeterministicActions { get; set; } = true;
    [Export(PropertyHint.Range, "0.1,10.0,0.1")] public float TargetWalkingSpeed { get; set; } = 10.0f;
    [Export] public bool RandomizeWalkSpeedEachEpisode { get; set; } = false;
    [Export] public int DecisionPeriod { get; set; } = 20; // 200 Hz / 20 = 10 Hz (exact Unity 50 Hz / 5)
    [Export] public int MaxEpisodeSteps { get; set; } = 20000;
    [Export] public float SpawnHipHeight { get; set; } = 0.82f;
    [Export] public float TargetSpawnRadius { get; set; } = 12.0f;
    [Export] public float TargetHeight { get; set; } = 0.75f;

    // Implicit 3x3 Backward-Euler PD solver allows Unity's NATIVE gains (1.0 / 1.0)
    // without explicit-Euler explosion! Adjust ForceScale to match PhysX impulse feel.
    [Export] public float SpringScale { get; set; } = 1.0f;
    [Export] public float DamperScale { get; set; } = 1.0f;
    [Export] public float ForceScale { get; set; } = 1.0f;
    [Export] public bool EnforceAngularLimits { get; set; } = true;

    // Implicit is the default because every trained model in models/ was trained with it
    [Export] public JointDriveMode DriveMode { get; set; } = JointDriveMode.Implicit;
    // Unity's Walker scene uses gravityMultiplier = 1.5 and fixedDeltaTime = 0.01333 (see --unity-scene)
    [Export] public float GravityScale { get; set; } = 1.0f;
    [Export] public float Friction { get; set; } = 0.6f;
    // Place targets as Unity's Walker platform does (see --unity-scene) instead of on a fixed ring
    [Export] public bool UseUnityTargets { get; set; } = false;
    // Limits how fast the requested walking direction may rotate, in degrees/s (0 = instantly, as in Unity).
    // The policy only falls when a new target makes it turn sharply, so this prevents nearly all falls.
    [Export] public float MaxTurnRate { get; set; } = 0.0f;

    // Telemetry exposed to HUD / Diagnostics
    public int Episode { get; private set; } = 1;
    public int EpisodeStep { get; private set; }
    public int TotalSteps { get; private set; }
    public float CurrentHipHeight { get; private set; }
    public float CurrentAvgSpeed { get; private set; }
    public float LastActionAbsMean { get; private set; }
    public float LastObsAbsMax { get; private set; }
    public float LastReward { get; private set; }
    public float EpisodeReward { get; private set; }
    public int TargetTouches { get; private set; }
    public int Falls { get; private set; }
    public string StatusText { get; private set; } = "Initializing...";

    private List<UnityBodyPart> _bodyPartsList = new();
    private Dictionary<string, UnityBodyPart> _bodyPartsDict = new();

    private UnityBodyPart _hips;
    private UnityBodyPart _head;
    private InferenceSession _session;
    private PhysxRagdollSolver _physx;
    private InferenceSession _residualSession;
    private string _residualInputName = "obs_0";
    private string _residualOutputName = "residual_actions";
    private readonly float[] _obsBuffer = new float[ExpectedObsSize];
    private readonly float[] _lastBaseActions = new float[ExpectedActionSize];
    private readonly float[] _lastFinalActions = new float[ExpectedActionSize];
    private string _actionOutputName = "deterministic_continuous_actions";
    private Vector3 _cubePosUnity = Vector3.Zero;
    private Quaternion _cubeRotUnity = Quaternion.Identity;
    private float _cubeYaw = 0f;
    private bool _needsReset = false;
    private int _lastTouchStep = -1;
    private string _resetReason = "";
    private readonly RandomNumberGenerator _rng = new();

    // Training TCP bridge mode (activated via -- --train --port 11020)
    private bool _trainMode = false;
    private bool _directPolicyMode = false;
    private int _trainPort = 11020;
    private System.Net.Sockets.TcpClient _tcpClient;
    private System.Net.Sockets.NetworkStream _tcpStream;
    private readonly byte[] _sendBuf = new byte[(ExpectedObsSize + ExpectedActionSize + 4) * 4];
    private readonly byte[] _recvBuf = new byte[ExpectedActionSize * 4];
    private float _decisionRewardAccum = 0f;
    private bool _hasStartedEpisode = false;

    // Headless diagnostic / audit modes
    private bool _diagnosticMode = false;
    private bool _auditMode = false;
    private int _diagnosticMaxSteps = 600;
    private float _diagHipHeightSum = 0f;
    private float _diagSpeedSum = 0f;
    private float _diagForwardDistSum = 0f;
    private int _diagCurrentEpMaxLen = 0;
    private int _diagBestEpLen = 0;
    private readonly List<int> _diagEpLengths = new();
    private readonly List<float> _diagEpRewards = new();
    private readonly List<float> _diagEpDistances = new();
    private Vector3 _epStartHipsUnity;
    private int _diagNaNCount = 0;
    private double _diagTrackErrSum = 0.0;
    private long _diagTrackErrCount = 0;

    public override void _Ready()
    {
        _rng.Randomize();
        ParseCommandLineArgs();

        // Build exact 16-body / 15-joint Unity Walker ragdoll
        var built = WalkerRagdollBuilder.Build(this, SpawnHipHeight, DriveMode, EnforceAngularLimits, GravityScale, Friction);
        _bodyPartsList = built.OrderedList;
        _bodyPartsDict = built.Dict;
        _hips = _bodyPartsDict["hips"];
        _head = _bodyPartsDict["head"];
        if (DriveMode == JointDriveMode.PhysX)
            _physx = WalkerRagdollBuilder.BuildPhysxSolver(_bodyPartsDict);

        // Wire ground contact signals
        foreach (var bp in _bodyPartsList)
        {
            var captured = bp;
            bp.Body.BodyEntered += (Node other) => OnBodyPartEntered(captured, other);
            bp.Body.BodyExited += (Node other) => OnBodyPartExited(captured, other);
        }

        // The target is an Area3D, which RigidBody3D.BodyEntered never reports
        if (TargetNode?.GetNodeOrNull<Area3D>("TargetArea") is { } targetArea)
            targetArea.BodyEntered += _ => OnTargetTouched();
        if (UseUnityTargets)
            UseUnityTargetShape();
        // Godot combines friction with min(), so the floor must not be the lower value
        if (GetParent()?.GetNodeOrNull<StaticBody3D>("Floor") is { } floor && Friction > 1.0f)
            floor.PhysicsMaterialOverride = new PhysicsMaterial { Friction = Friction };

        // Load official Unity Walker.onnx (+ optional fine-tuned residual_delta.onnx)
        LoadOnnxModel();
        if (!_trainMode && UseResidualModel)
            LoadResidualOnnx();

        // Connect to Python PPO trainer if in --train mode
        if (_trainMode)
            ConnectToTrainer();

        // Initial reset
        ResetEpisode("initial");
        _hasStartedEpisode = true;
    }

    private void ParseCommandLineArgs()
    {
        var args = OS.GetCmdlineUserArgs();
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--diagnostic")
                _diagnosticMode = true;
            else if (args[i] == "--audit")
            {
                _diagnosticMode = true;
                _auditMode = true;
            }
            else if (args[i] == "--steps" && i + 1 < args.Length && int.TryParse(args[i + 1], out int s))
                _diagnosticMaxSteps = s;
            else if (args[i] == "--spring-scale" && i + 1 < args.Length && float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float ks))
                SpringScale = ks;
            else if (args[i] == "--damper-scale" && i + 1 < args.Length && float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float kd))
                DamperScale = kd;
            else if (args[i] == "--force-scale" && i + 1 < args.Length && float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float kf))
                ForceScale = kf;
            else if (args[i] == "--drive" && i + 1 < args.Length && Enum.TryParse(args[i + 1], true, out JointDriveMode mode))
            {
                DriveMode = mode;
                // The residual models were trained to compensate for the Implicit drive
                if (mode != JointDriveMode.Implicit)
                    UseResidualModel = false;
                if (mode == JointDriveMode.PhysX)
                    UseUnityScene();
            }
            else if (args[i] == "--unity-scene")
            {
                UseUnityScene();
                // The PhysX mode needs none of the adjustments below
                if (DriveMode == JointDriveMode.PhysX)
                    continue;
                // 225 Hz / 15 keeps Unity's 15 decisions/s; Jolt is less stable at 75 Hz
                Engine.PhysicsTicksPerSecond = 225;
                DecisionPeriod = 15;
                // PhysX's default patch friction can apply the full normal force at two anchors, doubling 0.6
                Friction = 1.2f;
                // Not from Unity, which draws a speed in [0.1, 10] and turns instantly: most stable values measured here
                TargetWalkingSpeed = 2.0f;
                MaxTurnRate = 45.0f;
            }
            else if (args[i] == "--turn-rate" && i + 1 < args.Length && float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float turnRate))
                MaxTurnRate = turnRate;
            else if (args[i] == "--target-speed" && i + 1 < args.Length && float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float speed))
                TargetWalkingSpeed = speed;
            else if (args[i] == "--target-radius" && i + 1 < args.Length && float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float radius))
                TargetSpawnRadius = radius;
            else if (args[i] == "--sampled")
                UseDeterministicActions = false;
            else if (args[i] == "--no-limits")
                EnforceAngularLimits = false;
            else if (args[i] == "--no-residual")
                UseResidualModel = false;
            else if (args[i] == "--residual-scale" && i + 1 < args.Length && float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float rs))
                ResidualScale = rs;
            else if (args[i] == "--train")
                _trainMode = true;
            else if (args[i] == "--direct-policy")
                _directPolicyMode = true;
            else if (args[i] == "--policy-onnx" && i + 1 < args.Length)
            {
                ResidualOnnxPath = args[i + 1];
                UseResidualModel = true;
                _directPolicyMode = true;
            }
            else if (args[i] == "--residual-onnx" && i + 1 < args.Length)
            {
                ResidualOnnxPath = args[i + 1];
                UseResidualModel = true;
                _directPolicyMode = false;
            }
            else if (args[i] == "--port" && i + 1 < args.Length && int.TryParse(args[i + 1], out int p))
                _trainPort = p;
            else if (args[i] == "--time-scale" && i + 1 < args.Length && float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float ts))
                Engine.TimeScale = ts;
        }
    }

    /// <summary>Walker.unity and Platform.prefab settings.</summary>
    private void UseUnityScene()
    {
        GravityScale = 1.5f;
        Engine.PhysicsTicksPerSecond = PhysxRagdollSolver.TicksPerSecond;
        DecisionPeriod = 5;
        // A 0.25 m cube resting on the floor, spawned within a 9 m radius
        UseUnityTargets = true;
        TargetSpawnRadius = 9.0f;
        TargetHeight = 0.125f;
        TargetWalkingSpeed = 5.0f;
        MaxTurnRate = 0.0f;
    }

    private void LoadOnnxModel()
    {
        try
        {
            string absPath = ProjectSettings.GlobalizePath(OnnxModelPath);
            if (!System.IO.File.Exists(absPath))
            {
                StatusText = $"ERROR: Missing {absPath}";
                GD.PrintErr($"[UnityWalker] {StatusText}");
                return;
            }

            // The network is tiny: one thread is faster than synchronizing many
            _session = new InferenceSession(absPath, new SessionOptions { IntraOpNumThreads = 1, InterOpNumThreads = 1 });

            var inMeta = _session.InputMetadata.First();
            var outNames = _session.OutputMetadata.Keys.ToList();
            GD.Print($"[UnityWalker] Loaded ONNX: {absPath}");
            GD.Print($"[UnityWalker] Input: '{inMeta.Key}' dims=[{string.Join(",", inMeta.Value.Dimensions)}]");
            GD.Print($"[UnityWalker] Outputs: [{string.Join(", ", outNames)}]");

            if (UseDeterministicActions && outNames.Contains("deterministic_continuous_actions"))
                _actionOutputName = "deterministic_continuous_actions";
            else if (outNames.Contains("continuous_actions"))
                _actionOutputName = "continuous_actions";
            else
                _actionOutputName = outNames.First();

            StatusText = $"ONNX Ready ({_actionOutputName})";
            GD.Print($"[UnityWalker] Using output tensor: '{_actionOutputName}' (zero-training mode)");
        }
        catch (Exception ex)
        {
            StatusText = $"ONNX Error: {ex.Message}";
            GD.PrintErr($"[UnityWalker] Failed to load ONNX: {ex}");
        }
    }

    private void LoadResidualOnnx()
    {
        try
        {
            string absPath = ProjectSettings.GlobalizePath(ResidualOnnxPath);
            if (!System.IO.File.Exists(absPath))
                return;

            _residualSession = new InferenceSession(absPath);
            _residualInputName = _residualSession.InputMetadata.Keys.First();
            _residualOutputName = _residualSession.OutputMetadata.Keys.First();
            StatusText = _directPolicyMode
                ? $"Direct Policy ONNX ({System.IO.Path.GetFileName(absPath)})"
                : $"Base + Residual ONNX (a={ResidualScale:F2})";
            GD.Print($"[UnityWalker] Loaded residual ONNX: {absPath} ({_residualInputName} -> {_residualOutputName}, scale={ResidualScale})");
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[UnityWalker] Failed to load residual ONNX: {ex.Message}");
            _residualSession = null;
        }
    }

    private void ConnectToTrainer()
    {
        try
        {
            _tcpClient = new System.Net.Sockets.TcpClient("127.0.0.1", _trainPort);
            _tcpClient.NoDelay = true;
            _tcpStream = _tcpClient.GetStream();
            StatusText = $"Training TCP 127.0.0.1:{_trainPort}";
            GD.Print($"[UnityWalker] Connected to trainer at 127.0.0.1:{_trainPort}");
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[UnityWalker] TCP connect failed: {ex.Message}");
            GetTree().Quit(1);
        }
    }

    private float[] ExchangeWithTrainer(float[] baseActions, float reward, bool done, float hipHeight, float fwdVel)
    {
        if (_tcpStream == null)
            return new float[ExpectedActionSize];

        int off = 0;
        Buffer.BlockCopy(_obsBuffer, 0, _sendBuf, off, ExpectedObsSize * 4);
        off += ExpectedObsSize * 4;
        Buffer.BlockCopy(baseActions, 0, _sendBuf, off, ExpectedActionSize * 4);
        off += ExpectedActionSize * 4;
        Buffer.BlockCopy(BitConverter.GetBytes(reward), 0, _sendBuf, off, 4); off += 4;
        Buffer.BlockCopy(BitConverter.GetBytes(done ? 1.0f : 0.0f), 0, _sendBuf, off, 4); off += 4;
        Buffer.BlockCopy(BitConverter.GetBytes(hipHeight), 0, _sendBuf, off, 4); off += 4;
        Buffer.BlockCopy(BitConverter.GetBytes(fwdVel), 0, _sendBuf, off, 4);

        try
        {
            _tcpStream.Write(_sendBuf, 0, _sendBuf.Length);
            int readTotal = 0;
            while (readTotal < _recvBuf.Length)
            {
                int r = _tcpStream.Read(_recvBuf, readTotal, _recvBuf.Length - readTotal);
                if (r <= 0)
                {
                    GetTree().Quit(0);
                    return new float[ExpectedActionSize];
                }
                readTotal += r;
            }
        }
        catch
        {
            GetTree().Quit(0);
            return new float[ExpectedActionSize];
        }

        var residual = new float[ExpectedActionSize];
        Buffer.BlockCopy(_recvBuf, 0, residual, 0, ExpectedActionSize * 4);
        return residual;
    }

    public void ResetEpisode(string reason = "manual")
    {
        if (TotalSteps > 0)
        {
            var endHipsUnity = UnityConversion.FlipZ(_hips.Body.GlobalPosition);
            float dist = new Vector2(endHipsUnity.X - _epStartHipsUnity.X, endHipsUnity.Z - _epStartHipsUnity.Z).Length();
            _diagEpLengths.Add(EpisodeStep);
            _diagEpRewards.Add(EpisodeReward);
            _diagEpDistances.Add(dist);
            if (EpisodeStep > _diagBestEpLen)
                _diagBestEpLen = EpisodeStep;
            Episode++;
        }

        foreach (var bp in _bodyPartsList)
            bp.Reset();

        if (RandomizeWalkSpeedEachEpisode)
            TargetWalkingSpeed = _rng.RandfRange(0.5f, 10.0f);

        // Place target ahead of ragdoll (+Z in Unity, -Z in Godot)
        if (TargetNode != null)
        {
            float angle = _rng.RandfRange(-0.35f, 0.35f);
            var targetUnity = new Vector3(
                Mathf.Sin(angle) * TargetSpawnRadius,
                TargetHeight,
                Mathf.Cos(angle) * TargetSpawnRadius
            );
            if (UseUnityTargets)
                targetUnity = RandomUnityTargetPosition();
            TargetNode.GlobalPosition = UnityConversion.FlipZ(targetUnity);
        }

        _epStartHipsUnity = UnityConversion.FlipZ(_hips.Body.GlobalPosition);
        var hipsForward = UnityConversion.GetUnityForward(_hips.Body);
        _cubeYaw = Mathf.Atan2(hipsForward.X, hipsForward.Z);
        UpdateOrientationCube();

        EpisodeStep = 0;
        EpisodeReward = 0f;
        LastReward = 0f;
        _needsReset = false;
        _resetReason = "";

        if (reason != "initial" && !_diagnosticMode)
            GD.Print($"[UnityWalker] Episode {Episode} reset ({reason})");
    }

    private void OnBodyPartEntered(UnityBodyPart bp, Node other)
    {
        if (other is StaticBody3D && other.Name == "Floor")
            OnGroundTouched(bp);
    }

    private void OnGroundTouched(UnityBodyPart bp)
    {
        bp.TouchingGround = true;
        if (bp.PenalizeGroundContact)
            EpisodeReward += bp.GroundContactPenalty;
        if (bp.AgentDoneOnGroundContact && EpisodeStep > 5 && !_needsReset)
        {
            Falls++;
            _needsReset = true;
            _resetReason = $"ground_contact:{bp.Name}";
        }
    }

    /// <summary>Advances the PhysX-style simulation by one tick and reports its contacts.</summary>
    private void StepPhysx()
    {
        _physx.Step();
        var cube = TargetNode != null ? UnityBodyPart.ToNumerics(UnityConversion.FlipZ(TargetNode.GlobalPosition)) : default;
        bool touchedTarget = false;
        foreach (var bp in _bodyPartsList)
        {
            bp.SyncFromSim();
            if (bp.SimBody.TouchingGround && !bp.TouchingGround)
                OnGroundTouched(bp);
            bp.TouchingGround = bp.SimBody.TouchingGround;
            touchedTarget |= TargetNode != null && PhysxRagdollSolver.TouchesCube(bp.SimBody, cube, 0.125f, 0.01f);
        }
        if (touchedTarget)
            OnTargetTouched();
    }

    private void OnTargetTouched()
    {
        // Several body parts can enter in the same tick; count one touch per target position
        if (_needsReset || TotalSteps == _lastTouchStep)
            return;
        _lastTouchStep = TotalSteps;
        TargetTouches++;
        EpisodeReward += 1.0f;

        float a = _rng.RandfRange(0f, Mathf.Tau);
        var tUnity = new Vector3(Mathf.Cos(a) * TargetSpawnRadius, TargetHeight, Mathf.Sin(a) * TargetSpawnRadius);
        if (UseUnityTargets)
            tUnity = RandomUnityTargetPosition();
        TargetNode.GlobalPosition = UnityConversion.FlipZ(tUnity);
    }

    /// <summary>Port of TargetController.MoveTargetToRandomPosition: insideUnitSphere flattened to the floor.</summary>
    private Vector3 RandomUnityTargetPosition()
    {
        Vector3 p;
        do
            p = new Vector3(_rng.RandfRange(-1f, 1f), _rng.RandfRange(-1f, 1f), _rng.RandfRange(-1f, 1f));
        while (p.LengthSquared() > 1f);
        return new Vector3(p.X * TargetSpawnRadius, TargetHeight, p.Z * TargetSpawnRadius);
    }

    private void UseUnityTargetShape()
    {
        // The trigger is 1 cm larger on each side, like PhysX's contact offset
        if (TargetNode?.GetNodeOrNull<CollisionShape3D>("TargetArea/TargetShape") is { } shape)
            shape.Shape = new BoxShape3D { Size = Vector3.One * 0.27f };
        if (TargetNode?.GetNodeOrNull<MeshInstance3D>("TargetMesh") is { } mesh)
            mesh.Mesh = new BoxMesh { Size = Vector3.One * 0.25f };
    }

    private static bool IsTouchingFloor(UnityBodyPart bp)
    {
        foreach (var other in bp.Body.GetCollidingBodies())
        {
            if (other is StaticBody3D && other.Name == "Floor")
                return true;
        }
        return false;
    }

    private void OnBodyPartExited(UnityBodyPart bp, Node other)
    {
        if (other is StaticBody3D && other.Name == "Floor")
            bp.TouchingGround = false;
    }

    private void UpdateOrientationCube()
    {
        var hipsPosUnity = UnityConversion.FlipZ(_hips.Body.GlobalPosition);
        var targetPosUnity = TargetNode != null
            ? UnityConversion.FlipZ(TargetNode.GlobalPosition)
            : new Vector3(0f, hipsPosUnity.Y, 12f);

        var dir = targetPosUnity - _cubePosUnity;
        dir.Y = 0f;
        _cubePosUnity = hipsPosUnity;
        _cubeRotUnity = dir.LengthSquared() > 1e-6f
            ? UnityConversion.UnityLookRotation(dir, Vector3.Up)
            : Quaternion.Identity;

        if (MaxTurnRate > 0f && dir.LengthSquared() > 1e-6f)
        {
            float maxStep = Mathf.DegToRad(MaxTurnRate) / Mathf.Max(Engine.PhysicsTicksPerSecond, 1);
            _cubeYaw = Mathf.RotateToward(_cubeYaw, Mathf.Atan2(dir.X, dir.Z), maxStep);
            _cubeRotUnity = new Quaternion(0f, Mathf.Sin(_cubeYaw * 0.5f), 0f, Mathf.Cos(_cubeYaw * 0.5f));
        }
    }

    private Quaternion GetRelativeOrientation(Vector3 from, Vector3 to) => DriveMode == JointDriveMode.Implicit
        ? UnityConversion.FromToRotation(from, to)
        : UnityConversion.FromToRotationUnitySign(from, to);

    private Vector3 GetAvgVelocityUnity()
    {
        var sum = Vector3.Zero;
        foreach (var bp in _bodyPartsList)
            sum += UnityConversion.FlipZ(bp.LinearVelocity);
        return sum / _bodyPartsList.Count;
    }

    /// <summary>
    /// Exact port of WalkerAgent.CollectObservations() + CollectObservationBodyPart().
    /// Produces the 243-element float32 vector in Unity's exact coordinate frame and order.
    /// </summary>
    private int CollectObservations()
    {
        int k = 0;
        var cubeForward = (_cubeRotUnity * new Vector3(0f, 0f, 1f)).Normalized();
        var velGoal = cubeForward * TargetWalkingSpeed;
        var avgVel = GetAvgVelocityUnity();

        // 1. Velocity distance scalar (1)
        _obsBuffer[k++] = velGoal.DistanceTo(avgVel);

        // 2. Average velocity in cube space (3)
        var avgVelLocal = UnityConversion.InverseTransformDirection(_cubeRotUnity, avgVel);
        _obsBuffer[k++] = avgVelLocal.X;
        _obsBuffer[k++] = avgVelLocal.Y;
        _obsBuffer[k++] = avgVelLocal.Z;

        // 3. Goal velocity in cube space (3)
        var velGoalLocal = UnityConversion.InverseTransformDirection(_cubeRotUnity, velGoal);
        _obsBuffer[k++] = velGoalLocal.X;
        _obsBuffer[k++] = velGoalLocal.Y;
        _obsBuffer[k++] = velGoalLocal.Z;

        // 4. Rotation delta: hips.forward -> cubeForward (4)
        var hipsFwd = UnityConversion.GetUnityForward(_hips.Body);
        var qHips = GetRelativeOrientation(hipsFwd, cubeForward);
        _obsBuffer[k++] = qHips.X;
        _obsBuffer[k++] = qHips.Y;
        _obsBuffer[k++] = qHips.Z;
        _obsBuffer[k++] = qHips.W;

        // 5. Rotation delta: head.forward -> cubeForward (4)
        var headFwd = UnityConversion.GetUnityForward(_head.Body);
        var qHead = GetRelativeOrientation(headFwd, cubeForward);
        _obsBuffer[k++] = qHead.X;
        _obsBuffer[k++] = qHead.Y;
        _obsBuffer[k++] = qHead.Z;
        _obsBuffer[k++] = qHead.W;

        // 6. Target position relative to orientation cube (3)
        var targetPosUnity = TargetNode != null
            ? UnityConversion.FlipZ(TargetNode.GlobalPosition)
            : new Vector3(0f, _cubePosUnity.Y, 12f);
        var targetLocal = UnityConversion.InverseTransformPoint(_cubePosUnity, _cubeRotUnity, targetPosUnity);
        // In training the target was always straight ahead of the cube; keep that while the cube is still turning
        if (MaxTurnRate > 0f)
            targetLocal = new Vector3(0f, targetLocal.Y, new Vector2(targetLocal.X, targetLocal.Z).Length());
        _obsBuffer[k++] = targetLocal.X;
        _obsBuffer[k++] = targetLocal.Y;
        _obsBuffer[k++] = targetLocal.Z;

        var hipsPosUnity = UnityConversion.FlipZ(_hips.Body.GlobalPosition);

        // 7. Per-body-part observations in exact Unity order (16 * 10 + 13 * 5 = 225)
        foreach (var bp in _bodyPartsList)
        {
            // BodyEntered is not re-emitted for a foot that stays on the floor across a reset.
            // Only corrected in Native mode: the trained models learned with the original signal.
            if (DriveMode == JointDriveMode.Native)
                bp.TouchingGround = IsTouchingFloor(bp);

            // Ground check (1)
            _obsBuffer[k++] = bp.TouchingGround ? 1.0f : 0.0f;

            // Velocity in cube space (3)
            var velLocal = UnityConversion.InverseTransformDirection(_cubeRotUnity, UnityConversion.FlipZ(bp.LinearVelocity));
            _obsBuffer[k++] = velLocal.X;
            _obsBuffer[k++] = velLocal.Y;
            _obsBuffer[k++] = velLocal.Z;

            // Angular velocity in cube space (3)
            var angLocal = UnityConversion.InverseTransformDirection(_cubeRotUnity, UnityConversion.FlipPseudovector(bp.AngularVelocity));
            _obsBuffer[k++] = angLocal.X;
            _obsBuffer[k++] = angLocal.Y;
            _obsBuffer[k++] = angLocal.Z;

            // Position relative to hips in cube space (3)
            var relPos = UnityConversion.InverseTransformDirection(_cubeRotUnity, UnityConversion.FlipZ(bp.Body.GlobalPosition) - hipsPosUnity);
            _obsBuffer[k++] = relPos.X;
            _obsBuffer[k++] = relPos.Y;
            _obsBuffer[k++] = relPos.Z;

            // Local rotation (4) + normalized joint strength (1) for non-hips/non-hands
            if (bp.Name != "hips" && bp.Name != "hand_L" && bp.Name != "hand_R")
            {
                var qLocal = bp.GetUnityLocalRotation();
                // q and -q are the same rotation, but Walker.onnx was trained with w >= 0
                if (DriveMode != JointDriveMode.Implicit)
                    qLocal = UnityConversion.Canonicalize(qLocal);
                _obsBuffer[k++] = qLocal.X;
                _obsBuffer[k++] = qLocal.Y;
                _obsBuffer[k++] = qLocal.Z;
                _obsBuffer[k++] = qLocal.W;
                _obsBuffer[k++] = bp.CurrentStrength / bp.MaxJointForceLimit;
            }
        }

        // Sanitize NaN/Inf telemetry
        float maxAbs = 0f;
        for (int i = 0; i < k; i++)
        {
            float v = _obsBuffer[i];
            if (float.IsNaN(v) || float.IsInfinity(v))
            {
                _diagNaNCount++;
                _obsBuffer[i] = 0f;
            }
            else if (Mathf.Abs(v) > maxAbs)
            {
                maxAbs = Mathf.Abs(v);
            }
        }
        LastObsAbsMax = maxAbs;
        return k;
    }

    private float[] RunInference()
    {
        if (_session == null)
            return null;

        var tensor = new DenseTensor<float>(_obsBuffer, new[] { 1, ExpectedObsSize });
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("obs_0", tensor)
        };

        using var results = _session.Run(inputs);
        var outTensor = results.First(r => r.Name == _actionOutputName).AsTensor<float>();
        var actions = outTensor.ToArray();

        for (int i = 0; i < ExpectedActionSize && i < actions.Length; i++)
        {
            float v = actions[i];
            if (float.IsNaN(v) || float.IsInfinity(v))
            {
                _diagNaNCount++;
                v = 0f;
            }
            _lastBaseActions[i] = Mathf.Clamp(v, -1f, 1f);
        }

        // Apply direct policy or residual delta from ONNX in inference mode (zero Python!)
        if (!_trainMode && _residualSession != null && UseResidualModel)
        {
            var rTensor = new DenseTensor<float>(_obsBuffer, new[] { 1, ExpectedObsSize });
            var rInputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_residualInputName, rTensor) };
            using var rResults = _residualSession.Run(rInputs);
            var delta = rResults.First(r => r.Name == _residualOutputName).AsTensor<float>().ToArray();
            for (int i = 0; i < ExpectedActionSize; i++)
            {
                float d = (i < delta.Length && float.IsFinite(delta[i])) ? delta[i] : 0f;
                _lastFinalActions[i] = _directPolicyMode
                    ? Mathf.Clamp(d, -1f, 1f)
                    : Mathf.Clamp(_lastBaseActions[i] + ResidualScale * d, -1f, 1f);
            }
        }
        else
        {
            Array.Copy(_lastBaseActions, _lastFinalActions, ExpectedActionSize);
        }

        float absSum = 0f;
        for (int i = 0; i < ExpectedActionSize; i++)
            absSum += Mathf.Abs(_lastFinalActions[i]);
        LastActionAbsMean = absSum / ExpectedActionSize;
        return _lastFinalActions;
    }

    /// <summary>
    /// Exact port of WalkerAgent.OnActionReceived() (39 continuous actions).
    /// </summary>
    private void ApplyActions(float[] a)
    {
        if (a == null || a.Length < ExpectedActionSize)
            return;

        int i = -1;
        _bodyPartsDict["chest"].SetJointTargetRotation(a[++i], a[++i], a[++i]);
        _bodyPartsDict["spine"].SetJointTargetRotation(a[++i], a[++i], a[++i]);

        _bodyPartsDict["thighL"].SetJointTargetRotation(a[++i], a[++i], 0f);
        _bodyPartsDict["thighR"].SetJointTargetRotation(a[++i], a[++i], 0f);
        _bodyPartsDict["shinL"].SetJointTargetRotation(a[++i], 0f, 0f);
        _bodyPartsDict["shinR"].SetJointTargetRotation(a[++i], 0f, 0f);
        _bodyPartsDict["footR"].SetJointTargetRotation(a[++i], a[++i], a[++i]);
        _bodyPartsDict["footL"].SetJointTargetRotation(a[++i], a[++i], a[++i]);

        _bodyPartsDict["upper_arm_L"].SetJointTargetRotation(a[++i], a[++i], 0f);
        _bodyPartsDict["upper_arm_R"].SetJointTargetRotation(a[++i], a[++i], 0f);
        _bodyPartsDict["lower_arm_L"].SetJointTargetRotation(a[++i], 0f, 0f);
        _bodyPartsDict["lower_arm_R"].SetJointTargetRotation(a[++i], 0f, 0f);
        _bodyPartsDict["head"].SetJointTargetRotation(a[++i], a[++i], 0f);

        // Joint strengths (13)
        _bodyPartsDict["chest"].SetJointStrength(a[++i]);
        _bodyPartsDict["spine"].SetJointStrength(a[++i]);
        _bodyPartsDict["head"].SetJointStrength(a[++i]);
        _bodyPartsDict["thighL"].SetJointStrength(a[++i]);
        _bodyPartsDict["shinL"].SetJointStrength(a[++i]);
        _bodyPartsDict["footL"].SetJointStrength(a[++i]);
        _bodyPartsDict["thighR"].SetJointStrength(a[++i]);
        _bodyPartsDict["shinR"].SetJointStrength(a[++i]);
        _bodyPartsDict["footR"].SetJointStrength(a[++i]);
        _bodyPartsDict["upper_arm_L"].SetJointStrength(a[++i]);
        _bodyPartsDict["lower_arm_L"].SetJointStrength(a[++i]);
        _bodyPartsDict["upper_arm_R"].SetJointStrength(a[++i]);
        _bodyPartsDict["lower_arm_R"].SetJointStrength(a[++i]);
    }

    private float ComputeUnityReward()
    {
        var cubeForward = (_cubeRotUnity * new Vector3(0f, 0f, 1f)).Normalized();
        var velGoal = cubeForward * TargetWalkingSpeed;
        var avgVel = GetAvgVelocityUnity();

        float velDelta = Mathf.Clamp(avgVel.DistanceTo(velGoal), 0f, TargetWalkingSpeed);
        float matchSpeed = Mathf.Pow(1f - Mathf.Pow(velDelta / Mathf.Max(TargetWalkingSpeed, 0.01f), 2f), 2f);

        var headFwd = UnityConversion.GetUnityForward(_head.Body);
        headFwd.Y = 0f;
        if (headFwd.LengthSquared() > 1e-6f)
            headFwd = headFwd.Normalized();
        float lookAt = (cubeForward.Dot(headFwd) + 1f) * 0.5f;

        return matchSpeed * lookAt;
    }

    public override void _PhysicsProcess(double delta)
    {
        if (_hips == null || _hips.Body == null)
            return;

        UpdateOrientationCube();

        // Check fall-off-platform or max episode steps
        CurrentHipHeight = _hips.Body.GlobalPosition.Y;
        if (CurrentHipHeight < -1.0f)
        {
            Falls++;
            _needsReset = true;
            _resetReason = "fell_off";
        }
        else if (EpisodeStep >= MaxEpisodeSteps)
        {
            _needsReset = true;
            _resetReason = "max_steps";
        }

        var cubeForward = (_cubeRotUnity * new Vector3(0f, 0f, 1f)).Normalized();
        float fwdVel = GetAvgVelocityUnity().Dot(cubeForward);

        if (_needsReset)
        {
            if (_trainMode && _hasStartedEpisode)
            {
                CollectObservations();
                RunInference();
                float termRew = _decisionRewardAccum - 1.0f;
                ExchangeWithTrainer(_lastBaseActions, termRew, true, CurrentHipHeight, fwdVel);
                _decisionRewardAccum = 0f;
            }
            ResetEpisode(_resetReason);
            return;
        }

        // Run Unity ONNX inference every DecisionPeriod physics ticks (exact Unity DecisionRequester)
        if (EpisodeStep % Mathf.Max(DecisionPeriod, 1) == 0 && _session != null)
        {
            int nObs = CollectObservations();
            if (nObs != ExpectedObsSize)
            {
                GD.PrintErr($"[UnityWalker] OBS CONTRACT MISMATCH: got {nObs}, expected {ExpectedObsSize}");
            }
            var actions = RunInference();

            if (_trainMode)
            {
                float stepRew = EpisodeStep == 0 ? 0f : _decisionRewardAccum;
                _decisionRewardAccum = 0f;
                var residual = ExchangeWithTrainer(_lastBaseActions, stepRew, false, CurrentHipHeight, fwdVel);
                for (int i = 0; i < ExpectedActionSize; i++)
                {
                    float d = (i < residual.Length && float.IsFinite(residual[i])) ? residual[i] : 0f;
                    _lastFinalActions[i] = _directPolicyMode
                        ? Mathf.Clamp(d, -1f, 1f)
                        : Mathf.Clamp(_lastBaseActions[i] + ResidualScale * d, -1f, 1f);
                }
                actions = _lastFinalActions;
            }

            ApplyActions(actions);
            foreach (var bp in _bodyPartsList)
            {
                if (DriveMode == JointDriveMode.Native)
                    bp.ApplyNativeSlerpDrive(SpringScale, DamperScale);
                else if (DriveMode == JointDriveMode.PhysX)
                    bp.ApplySimDrive();
            }

            if (_auditMode && Episode == 1 && EpisodeStep <= 100)
            {
                PrintAuditSnapshot(actions);
            }
        }

        // Always use the exact physics substep dt (never scaled by Engine.TimeScale!)
        float dt = 1.0f / Mathf.Max(Engine.PhysicsTicksPerSecond, 1);
        foreach (var bp in _bodyPartsList)
        {
            if (_diagnosticMode && bp.HasJoint && !bp.IsWelded)
            {
                _diagTrackErrSum += bp.GetTrackingErrorDeg();
                _diagTrackErrCount++;
            }
            if (DriveMode == JointDriveMode.Implicit)
                bp.ApplyImplicitSlerpDrive(dt, SpringScale, DamperScale, ForceScale, EnforceAngularLimits);
        }

        // Telemetry & reward
        var avgVel = GetAvgVelocityUnity();
        CurrentAvgSpeed = avgVel.Length();
        LastReward = ComputeUnityReward();
        EpisodeReward += LastReward;

        if (_trainMode)
        {
            var chestUpY = _bodyPartsDict["chest"].Body.GlobalTransform.Basis.Y.Normalized().Y;
            // Stage 2 locomotion shaping: Unity speed/orientation reward + forward progress + upright posture
            float subRew = (LastReward + 0.50f * Mathf.Clamp(fwdVel, -1.0f, 4.0f) + 0.30f * Mathf.Clamp(chestUpY, -1f, 1f) + 0.10f) / Mathf.Max(DecisionPeriod, 1);
            _decisionRewardAccum += subRew;
        }

        if (_physx != null)
            StepPhysx();

        EpisodeStep++;
        TotalSteps++;

        if (EpisodeStep > _diagCurrentEpMaxLen)
            _diagCurrentEpMaxLen = EpisodeStep;

        if (_diagnosticMode)
        {
            _diagHipHeightSum += CurrentHipHeight;
            _diagSpeedSum += CurrentAvgSpeed;
            if (TotalSteps >= _diagnosticMaxSteps)
                PrintDiagnosticReportAndQuit();
        }
    }

    private void PrintAuditSnapshot(float[] a)
    {
        var hPos = UnityConversion.FlipZ(_hips.Body.GlobalPosition);
        var fL = UnityConversion.FlipZ(_bodyPartsDict["footL"].Body.GlobalPosition);
        var fR = UnityConversion.FlipZ(_bodyPartsDict["footR"].Body.GlobalPosition);
        var stateFoot = PhysicsServer3D.BodyGetDirectState(_bodyPartsDict["footL"].Body.GetRid());
        var invI = stateFoot?.InverseInertiaTensor ?? Basis.Identity;
        GD.Print($"[AUDIT t={EpisodeStep}] hips=({hPos.X:F3},{hPos.Y:F3},{hPos.Z:F3}) footL=({fL.X:F3},{fL.Y:F3},{fL.Z:F3},g={_bodyPartsDict["footL"].TouchingGround}) footR=({fR.X:F3},{fR.Y:F3},{fR.Z:F3},g={_bodyPartsDict["footR"].TouchingGround})");
        if (EpisodeStep == 0)
        {
            GD.Print($"[AUDIT obs[0..17]] {string.Join(", ", _obsBuffer.Take(18).Select(v => v.ToString("F3")))}");
            GD.Print($"[AUDIT footL.InvInertia diag] ({invI.Column0.X:F2}, {invI.Column1.Y:F2}, {invI.Column2.Z:F2})");
            GD.Print($"[AUDIT act[0..17] (chest,spine,thL,thR,shL,shR,ftR,ftL)] {string.Join(", ", a.Take(18).Select(v => v.ToString("F2")))}");
            GD.Print($"[AUDIT act[26..38] (strengths)] {string.Join(", ", a.Skip(26).Take(13).Select(v => v.ToString("F2")))}");
            var qL = _bodyPartsDict["thighL"].CurrentEulerJointRotation;
            var qR = _bodyPartsDict["thighR"].CurrentEulerJointRotation;
            var sL = _bodyPartsDict["shinL"].CurrentEulerJointRotation;
            var sR = _bodyPartsDict["shinR"].CurrentEulerJointRotation;
            GD.Print($"[AUDIT targets] thighL={qL} thighR={qR} shinL={sL} shinR={sR}");
        }
        else
        {
            GD.Print($"[AUDIT targets] thL={_bodyPartsDict["thighL"].CurrentEulerJointRotation.X:F1} shL={_bodyPartsDict["shinL"].CurrentEulerJointRotation.X:F1} thR={_bodyPartsDict["thighR"].CurrentEulerJointRotation.X:F1} shR={_bodyPartsDict["shinR"].CurrentEulerJointRotation.X:F1} hipVelZ={_obsBuffer[3]:F2}");
        }
    }

    private void PrintDiagnosticReportAndQuit()
    {
        // Close current episode stats
        var endHipsUnity = UnityConversion.FlipZ(_hips.Body.GlobalPosition);
        float lastDist = new Vector2(endHipsUnity.X - _epStartHipsUnity.X, endHipsUnity.Z - _epStartHipsUnity.Z).Length();
        _diagEpLengths.Add(EpisodeStep);
        _diagEpRewards.Add(EpisodeReward);
        _diagEpDistances.Add(lastDist);
        if (EpisodeStep > _diagBestEpLen) _diagBestEpLen = EpisodeStep;

        float meanHip = _diagHipHeightSum / Mathf.Max(TotalSteps, 1);
        float meanSpd = _diagSpeedSum / Mathf.Max(TotalSteps, 1);
        float meanEpLen = _diagEpLengths.Count > 0 ? _diagEpLengths.Average(x => (float)x) : 0f;
        float meanEpRew = _diagEpRewards.Count > 0 ? _diagEpRewards.Average() : 0f;
        float maxDist = _diagEpDistances.Count > 0 ? _diagEpDistances.Max() : 0f;

        GD.Print("=== DIAGNOSTIC REPORT (UNITY WALKER ZERO-TRAINING TRANSFER) ===");
        GD.Print($"total_steps={TotalSteps} episodes={_diagEpLengths.Count} falls={Falls} target_touches={TargetTouches}");
        GD.Print($"gains: spring_scale={SpringScale} damper_scale={DamperScale} force_scale={ForceScale} limits={EnforceAngularLimits} hz={Engine.PhysicsTicksPerSecond} drive={DriveMode} gravity_scale={GravityScale}");
        GD.Print($"obs_size={ExpectedObsSize} action_size={ExpectedActionSize} output_tensor={_actionOutputName}");
        GD.Print($"mean_hip_height={meanHip:F4} mean_speed={meanSpd:F4} last_obs_abs_max={LastObsAbsMax:F4} last_act_abs_mean={LastActionAbsMean:F4}");
        GD.Print($"mean_ep_len={meanEpLen:F2} best_ep_len={_diagBestEpLen} mean_ep_reward={meanEpRew:F3} max_displacement={maxDist:F4}");
        GD.Print($"mean_joint_tracking_error_deg={_diagTrackErrSum / Math.Max(_diagTrackErrCount, 1):F2}");
        GD.Print($"nan_or_inf_count={_diagNaNCount}");
        GD.Print("=== END DIAGNOSTIC REPORT ===");

        GetTree().Quit(0);
    }

    public RigidBody3D GetHipsBody() => _hips?.Body;

    public override void _ExitTree()
    {
        _tcpStream?.Dispose();
        _tcpClient?.Dispose();
        _residualSession?.Dispose();
        _session?.Dispose();
        _tcpStream = null;
        _tcpClient = null;
        _residualSession = null;
        _session = null;
    }
}
