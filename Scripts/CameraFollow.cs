using Godot;

namespace GodotWalkerUnityTransfer;

public partial class CameraFollow : Camera3D
{
    [Export] public NodePath AgentPath { get; set; }
    [Export] public Vector3 Offset { get; set; } = new Vector3(4.0f, 2.2f, 4.5f);
    [Export] public float SmoothSpeed { get; set; } = 6.0f;

    private UnityWalkerAgent _agent;

    public override void _Ready()
    {
        if (AgentPath != null && !AgentPath.IsEmpty)
            _agent = GetNodeOrNull<UnityWalkerAgent>(AgentPath);
    }

    public override void _Process(double delta)
    {
        var hips = _agent?.GetHipsBody();
        if (hips == null)
            return;

        Vector3 targetPos = hips.GlobalPosition;
        Vector3 desiredCamPos = new Vector3(targetPos.X + Offset.X, Mathf.Max(targetPos.Y + Offset.Y - 0.5f, 1.0f), targetPos.Z + Offset.Z);
        GlobalPosition = GlobalPosition.Lerp(desiredCamPos, Mathf.Clamp((float)delta * SmoothSpeed, 0f, 1f));
        LookAt(new Vector3(targetPos.X, Mathf.Max(targetPos.Y, 0.5f), targetPos.Z), Vector3.Up);
    }
}
