extends CanvasLayer

@onready var label_fps: Label = $PanelContainer/VBoxContainer/LabelFPS
@onready var label_episode: Label = $PanelContainer/VBoxContainer/LabelEpisode
@onready var label_reward: Label = $PanelContainer/VBoxContainer/LabelReward
@onready var label_mode: Label = $PanelContainer/VBoxContainer/LabelMode
@onready var slider_scale: HSlider = $PanelContainer/VBoxContainer/HBoxContainer/SliderScale
@onready var label_scale_val: Label = $PanelContainer/VBoxContainer/HBoxContainer/LabelScaleVal
@onready var button_reset: Button = $PanelContainer/VBoxContainer/ButtonReset

var agent: Node3D

func _ready() -> void:
	slider_scale.value = Engine.time_scale
	label_scale_val.text = str(Engine.time_scale) + "x"
	slider_scale.value_changed.connect(_on_slider_value_changed)
	button_reset.pressed.connect(_on_button_reset_pressed)
	
	# Defer agent lookup to ensure everything is initialized
	await get_tree().create_timer(2.0).timeout
	_find_agent_and_mode()


func _find_agent_and_mode() -> void:
	var agents = get_tree().get_nodes_in_group("AGENT")
	if agents.size() > 0:
		agent = agents[0]
	
	# Try to detect mode from Sync node
	label_mode.text = "Mode: ONNX Inference"
	for node in get_tree().root.get_children():
		for child in node.get_children():
			if child.has_method("connect_to_server"):
				# Found a Sync-like node
				if "control_mode" in child:
					match child.control_mode:
						0:  # HUMAN
							label_mode.text = "Mode: Human Control"
						1:  # TRAINING
							label_mode.text = "Mode: Training"
						2:  # ONNX_INFERENCE
							label_mode.text = "Mode: ONNX Inference"
				break


var elapsed_seconds: float = 0.0

func _process(delta: float) -> void:
	elapsed_seconds += delta / max(Engine.time_scale, 0.001)
	
	var mins = int(elapsed_seconds) / 60
	var secs = int(elapsed_seconds) % 60
	
	label_fps.text = "FPS: " + str(Engine.get_frames_per_second()) + " | Time: %02d:%02d" % [mins, secs]
	
	var agents = get_tree().get_nodes_in_group("AGENT")
	if agents.size() > 0:
		var sum_steps = 0
		var sum_reward = 0.0
		var max_episode = 0
		var sum_cur_steps = 0
		
		for a in agents:
			if "total_steps" in a: sum_steps += a.total_steps
			if "total_reward" in a: sum_reward += a.total_reward
			if "current_episode" in a: max_episode = max(max_episode, a.current_episode)
			if "current_steps" in a: sum_cur_steps += a.current_steps
		
		var avg_reward = sum_reward / agents.size()
		
		label_episode.text = "Episode: " + str(max_episode) + " | Total Steps: " + str(sum_steps)
		label_reward.text = "Avg Reward: " + str(snapped(avg_reward, 0.01)) + " | Total Cur. Steps: " + str(sum_cur_steps)


func _on_slider_value_changed(val: float) -> void:
	Engine.time_scale = val
	label_scale_val.text = str(val) + "x"


func _on_button_reset_pressed() -> void:
	var agents = get_tree().get_nodes_in_group("AGENT")
	for a in agents:
		if a.has_method("reset"):
			a.reset()
