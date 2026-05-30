extends Node3D
class_name WalkerEnv

@export var env_index := 0

@onready var ragdoll: WalkerRagdoll = $WalkerRagdoll
@onready var agent: WalkerAgent = $WalkerAgent
@onready var objective: Node3D = $Objective

func _ready() -> void:
	# Ragdoll builds itself in _ready(), so we defer agent initialization
	# to ensure all physics bodies and joints are fully created
	call_deferred("_initialize_agent")


func _initialize_agent() -> void:
	if agent and ragdoll:
		agent.ragdoll_root = ragdoll
		agent.objective_node = objective
		agent.initialize_from_ragdoll()
		
		# Set objective visual material
		if objective:
			var obj_mesh = objective.get_node_or_null("ObjectiveMesh")
			if obj_mesh and obj_mesh is MeshInstance3D:
				var mat = StandardMaterial3D.new()
				mat.albedo_color = Color(0.95, 0.75, 0.15, 1.0)
				mat.emission_enabled = true
				mat.emission = Color(0.95, 0.75, 0.15, 1.0)
				mat.emission_energy_multiplier = 0.3
				obj_mesh.material_override = mat
		
		# Set floor visual material
		var floor_node = get_node_or_null("Floor")
		if floor_node:
			var floor_mesh = floor_node.get_node_or_null("FloorMesh")
			if floor_mesh and floor_mesh is MeshInstance3D:
				var mat = StandardMaterial3D.new()
				mat.albedo_color = Color(0.25, 0.28, 0.32, 1.0)
				mat.roughness = 0.9
				mat.metallic = 0.05
				floor_mesh.material_override = mat
