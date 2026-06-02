extends Node3D

const WalkerEnvScene = preload("res://walker/walker_env.tscn")
const SyncScript = preload("res://addons/godot_rl_agents/sync.gd")

@export var time_scale := 1.0
@export var num_envs := 32
@export var env_spacing := 80.0
@export var onnx_model_path: String = "res://models/walker-agent-godot.onnx"
@export var is_training: bool = true

var sync_node: Node

func _ready() -> void:
	Engine.time_scale = time_scale
	
	# Set model path on all agents first
	var onnx_path = onnx_model_path
	if onnx_path == "":
		onnx_path = "res://models/walker-agent-godot.onnx"
		
	print("Walker: Initializing agents with model: ", onnx_path)
	
	var agent_count = 0
	for agent in get_tree().get_nodes_in_group("AGENT"):
		if agent is AIController3D:
			agent.onnx_model_path = onnx_path
			agent_count += 1
	
	print("Walker: Successfully assigned model to ", agent_count, " agents.")

	# Add Sync node for RL communication
	sync_node = SyncScript.new()
	sync_node.process_mode = Node.PROCESS_MODE_ALWAYS
	
	if is_training:
		sync_node.control_mode = SyncScript.ControlModes.TRAINING
		print("Walker: SyncNode set to TRAINING mode. Waiting for Python connection...")
	else:
		sync_node.control_mode = SyncScript.ControlModes.ONNX_INFERENCE
		print("Walker: SyncNode set to ONNX INFERENCE mode.")
		
	sync_node.onnx_model_path = onnx_path
	sync_node.action_repeat = 5
	add_child(sync_node)
	
	# The base environment is already in the scene tree
	var base_env = $WalkerEnv
	base_env.env_index = 0
	
	# Duplicate for multiple environments
	for i in range(1, num_envs):
		var env = WalkerEnvScene.instantiate()
		env.env_index = i
		env.position = Vector3(i * env_spacing, 0, 0)
		add_child(env)
		# Set model path for newly created agents too
		var agent = env.find_child("WalkerAgent", true, false)
		if agent:
			agent.onnx_model_path = onnx_path
