using Godot;

namespace GodotWalkerUnityTransfer;

public partial class WalkerHud : CanvasLayer
{
    [Export] public NodePath AgentPath { get; set; }

    private UnityWalkerAgent _agent;
    private Label _lblStatus;
    private Label _lblFps;
    private Label _lblEpisode;
    private Label _lblMetrics;
    private Label _lblSpeedVal;
    private HSlider _sliderSpeed;
    private CheckButton _chkDet;

    public override void _Ready()
    {
        if (AgentPath != null && !AgentPath.IsEmpty)
            _agent = GetNodeOrNull<UnityWalkerAgent>(AgentPath);

        var panel = new PanelContainer
        {
            Position = new Vector2(14, 14),
            CustomMinimumSize = new Vector2(310, 0)
        };
        var style = new StyleBoxFlat
        {
            BgColor = new Color(0.08f, 0.10f, 0.14f, 0.85f),
            CornerRadiusTopLeft = 8,
            CornerRadiusTopRight = 8,
            CornerRadiusBottomLeft = 8,
            CornerRadiusBottomRight = 8,
            ContentMarginLeft = 12,
            ContentMarginRight = 12,
            ContentMarginTop = 10,
            ContentMarginBottom = 10
        };
        panel.AddThemeStyleboxOverride("panel", style);
        AddChild(panel);

        var vb = new VBoxContainer();
        vb.AddThemeConstantOverride("separation", 5);
        panel.AddChild(vb);

        var title = new Label { Text = "Unity Walker → Godot (Zero-Training)" };
        vb.AddChild(title);

        _lblStatus = new Label { Text = "Status: ..." };
        _lblFps = new Label { Text = "FPS: 0" };
        _lblEpisode = new Label { Text = "Ep: 1 | Step: 0" };
        _lblMetrics = new Label { Text = "Hip Y: 0.00m | Speed: 0.00m/s" };
        vb.AddChild(_lblStatus);
        vb.AddChild(_lblFps);
        vb.AddChild(_lblEpisode);
        vb.AddChild(_lblMetrics);

        vb.AddChild(new HSeparator());

        var hb = new HBoxContainer();
        hb.AddChild(new Label { Text = "Target Speed:" });
        _sliderSpeed = new HSlider
        {
            MinValue = 0.5,
            MaxValue = 10.0,
            Step = 0.5,
            Value = _agent?.TargetWalkingSpeed ?? 10.0,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill
        };
        _sliderSpeed.ValueChanged += (double v) =>
        {
            if (_agent != null) _agent.TargetWalkingSpeed = (float)v;
            _lblSpeedVal.Text = $"{v:F1}";
        };
        _lblSpeedVal = new Label { Text = $"{_sliderSpeed.Value:F1}" };
        hb.AddChild(_sliderSpeed);
        hb.AddChild(_lblSpeedVal);
        vb.AddChild(hb);

        _chkDet = new CheckButton
        {
            Text = "Deterministic Actions",
            ButtonPressed = true
        };
        _chkDet.Toggled += (bool on) =>
        {
            if (_agent != null) _agent.UseDeterministicActions = on;
        };
        vb.AddChild(_chkDet);

        var btnReset = new Button { Text = "Reset Episode" };
        btnReset.Pressed += () => _agent?.ResetEpisode("button");
        vb.AddChild(btnReset);
    }

    public override void _Process(double delta)
    {
        _lblFps.Text = $"FPS: {Engine.GetFramesPerSecond()} | Physics: {Engine.PhysicsTicksPerSecond} Hz ({_agent.DriveMode} drive)";
        if (_agent == null) return;

        _lblStatus.Text = _agent.StatusText;
        _lblEpisode.Text = $"Ep: {_agent.Episode} | Step: {_agent.EpisodeStep} | Falls: {_agent.Falls}";
        _lblMetrics.Text = $"Hip Y: {_agent.CurrentHipHeight:F2}m | Spd: {_agent.CurrentAvgSpeed:F2} | Rew: {_agent.EpisodeReward:F1}";
    }
}
