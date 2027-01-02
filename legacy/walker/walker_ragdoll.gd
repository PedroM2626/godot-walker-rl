extends Node3D
class_name WalkerRagdoll

var hips: RigidBody3D
var chest: RigidBody3D
var spine: RigidBody3D
var head: RigidBody3D
var thigh_l: RigidBody3D
var shin_l: RigidBody3D
var foot_l: RigidBody3D
var thigh_r: RigidBody3D
var shin_r: RigidBody3D
var foot_r: RigidBody3D
var arm_l: RigidBody3D
var forearm_l: RigidBody3D
var hand_l: RigidBody3D
var arm_r: RigidBody3D
var forearm_r: RigidBody3D
var hand_r: RigidBody3D

var joints: Array = []
var visual_model: Node3D

var joint_lower_limits: Array = []  # Array of Vector3 (degrees), indexed same as joints
var joint_upper_limits: Array = []  # Array of Vector3 (degrees), indexed same as joints

var fbx_mapping = {
	"Hips": "hips",
	"Spine": "spine",
	"Chest": "chest",
	"Head": "head",
	"ThighL": "thighL",
	"ShinL": "shinL",
	"FootL": "footL",
	"ThighR": "thighR",
	"ShinR": "shinR",
	"FootR": "footR",
	"ArmL": "upper_arm_L",
	"ForearmL": "lower_arm_L",
	"HandL": "hand_L",
	"ArmR": "upper_arm_R",
	"ForearmR": "lower_arm_R",
	"HandR": "hand_R"
}

var vis_offsets := {}

func _ready() -> void:
	# Load the original FBX model for perfect visual matching
	var fbx_scene = load("res://models/WalkerRagdoll.fbx")
	if fbx_scene:
		visual_model = fbx_scene.instantiate()
		add_child(visual_model)
	
	build_ragdoll()

	# Reparent visual meshes directly to their corresponding rigid bodies
	# This perfectly preserves their imported rotations (like the 180 deg root and 90 deg limbs)
	# and automatically moves them with the physics engine without per-frame manual syncing.
	if visual_model:
		for rb_name in fbx_mapping:
			var rb = get_node_or_null(rb_name)
			if rb and rb is RigidBody3D:
				var fbx_node_name = fbx_mapping[rb_name].to_lower()
				
				# Custom recursive search to find the visual node case-insensitively, ignoring suffixes
				var vis_node = null
				var search_stack = [visual_model]
				while search_stack.size() > 0:
					var curr = search_stack.pop_back()
					if curr.name.to_lower().find(fbx_node_name) != -1:
						vis_node = curr
						break
					for child in curr.get_children():
						search_stack.append(child)
				
				if vis_node:
					# Find all MeshInstance3D nodes inside this visual node, 
					# BUT do not traverse into child nodes that belong to OTHER body parts!
					var meshes = []
					var stack = [vis_node]
					while stack.size() > 0:
						var n = stack.pop_back()
						if n is MeshInstance3D:
							meshes.append(n)
						
						for c in n.get_children():
							var is_other_part = false
							for other_rb_name in fbx_mapping:
								var other_fbx_name = fbx_mapping[other_rb_name].to_lower()
								if other_fbx_name != fbx_node_name and c.name.to_lower().find(other_fbx_name) != -1:
									is_other_part = true
									break
							
							if not is_other_part:
								stack.append(c)
							
					# Reparent the actual meshes, clear skins, and perfectly center them on the physics bodies
					for mesh in meshes:
						var original_local_basis = mesh.transform.basis
						mesh.skin = null # Prevent Skeleton3D from freezing the mesh
						mesh.skeleton = NodePath("") # Detach from skeleton completely
						mesh.get_parent().remove_child(mesh)
						rb.add_child(mesh)
						
						# Snap the mesh EXACTLY to the center of the RigidBody
						mesh.position = Vector3.ZERO
						# Preserve the original FBX rotation and scale so it doesn't look like a monster
						mesh.transform.basis = original_local_basis
		
		# The visual_model hierarchy is now empty/useless, we can optionally hide or queue_free it
		visual_model.hide()

func build_ragdoll() -> void:
	# ===== HIPS =====
	hips = _create_body_part("Hips", Vector3(0.000, 2.468, 0.000), 15.0, _capsule_shape(0.366, 1.284))
	add_child(hips)

	# ===== SPINE =====
	spine = _create_body_part("Spine", Vector3(0.000, 3.151, 0.000), 10.0, _capsule_shape(0.525, 0.886))
	add_child(spine)

	# ===== CHEST =====
	chest = _create_body_part("Chest", Vector3(0.000, 3.956, 0.000), 8.0, _capsule_shape(0.384, 1.509))
	add_child(chest)

	# ===== HEAD =====
	head = _create_body_part("Head", Vector3(0.000, 5.318, 0.000), 6.0, _sphere_shape(0.650))
	add_child(head)

	# ===== THIGHL =====
	thigh_l = _create_body_part("ThighL", Vector3(-0.400, 1.668, 0.000), 14.0, _capsule_shape(0.288, 1.366, false))
	add_child(thigh_l)

	# ===== SHINL =====
	shin_l = _create_body_part("ShinL", Vector3(-0.400, 0.668, 0.000), 7.0, _capsule_shape(0.195, 1.218, false))
	add_child(shin_l)

	# ===== FOOTL =====
	foot_l = _create_body_part("FootL", Vector3(-0.400, 0.068, -0.100), 5.0, _box_shape(Vector3(0.350, 0.136, 0.550)))
	add_child(foot_l)

	# ===== THIGHR =====
	thigh_r = _create_body_part("ThighR", Vector3(0.400, 1.668, 0.000), 14.0, _capsule_shape(0.288, 1.366, false))
	add_child(thigh_r)

	# ===== SHINR =====
	shin_r = _create_body_part("ShinR", Vector3(0.400, 0.668, 0.000), 7.0, _capsule_shape(0.195, 1.218, false))
	add_child(shin_r)

	# ===== FOOTR =====
	foot_r = _create_body_part("FootR", Vector3(0.400, 0.068, -0.100), 5.0, _box_shape(Vector3(0.350, 0.136, 0.550)))
	add_child(foot_r)

	# ===== ARML =====
	arm_l = _create_body_part("ArmL", Vector3(-1.250, 3.956, 0.000), 4.0, _capsule_shape(0.268, 1.270, false))
	add_child(arm_l)

	# ===== FOREARML =====
	forearm_l = _create_body_part("ForearmL", Vector3(-2.250, 3.956, 0.000), 3.0, _capsule_shape(0.231, 1.110, false))
	add_child(forearm_l)

	# ===== HANDL =====
	hand_l = _create_body_part("HandL", Vector3(-2.950, 3.956, 0.000), 2.0, _sphere_shape(0.250))
	add_child(hand_l)

	# ===== ARMR =====
	arm_r = _create_body_part("ArmR", Vector3(1.250, 3.956, 0.000), 4.0, _capsule_shape(0.268, 1.270, false))
	add_child(arm_r)

	# ===== FOREARMR =====
	forearm_r = _create_body_part("ForearmR", Vector3(2.250, 3.956, 0.000), 3.0, _capsule_shape(0.231, 1.110, false))
	add_child(forearm_r)

	# ===== HANDR =====
	hand_r = _create_body_part("HandR", Vector3(2.950, 3.956, 0.000), 2.0, _sphere_shape(0.250))
	add_child(hand_r)

	var spine_joint = _create_joint("Spine_joint", spine, hips,
		Vector3(0.000, -0.300, 0.000), Vector3(0,0,0),
		Vector3(-20.0, -20.0, -15.0), Vector3(20.0, 20.0, 15.0))
	add_child(spine_joint)

	var chest_joint = _create_joint("Chest_joint", chest, spine,
		Vector3(0.000, -0.500, 0.000), Vector3(0,0,0),
		Vector3(-20.0, -20.0, -15.0), Vector3(20.0, 20.0, 15.0))
	add_child(chest_joint)

	var head_joint = _create_joint("Head_joint", head, chest,
		Vector3(0.000, -0.850, 0.000), Vector3(0,0,0),
		Vector3(-40.0, -40.0, -40.0), Vector3(40.0, 40.0, 40.0))
	add_child(head_joint)

	var thigh_l_joint = _create_joint("Thigh_l_joint", thigh_l, hips,
		Vector3(0.000, 0.500, 0.000), Vector3(0,0,0),
		Vector3(-90.0, -20.0, -30.0), Vector3(30.0, 20.0, 30.0))
	add_child(thigh_l_joint)

	var shin_l_joint = _create_joint("Shin_l_joint", shin_l, thigh_l,
		Vector3(0.000, 0.500, 0.000), Vector3(0,0,0),
		Vector3(0.0, 0.0, 0.0), Vector3(120.0, 0.0, 0.0))
	add_child(shin_l_joint)

	var foot_l_joint = _create_joint("Foot_l_joint", foot_l, shin_l,
		Vector3(0.000, 0.000, -0.100), Vector3(0,0,0),
		Vector3(-20.0, -20.0, -20.0), Vector3(20.0, 20.0, 20.0))
	add_child(foot_l_joint)

	var thigh_r_joint = _create_joint("Thigh_r_joint", thigh_r, hips,
		Vector3(0.000, 0.500, 0.000), Vector3(0,0,0),
		Vector3(-90.0, -20.0, -30.0), Vector3(30.0, 20.0, 30.0))
	add_child(thigh_r_joint)

	var shin_r_joint = _create_joint("Shin_r_joint", shin_r, thigh_r,
		Vector3(0.000, 0.500, 0.000), Vector3(0,0,0),
		Vector3(0.0, 0.0, 0.0), Vector3(120.0, 0.0, 0.0))
	add_child(shin_r_joint)

	var foot_r_joint = _create_joint("Foot_r_joint", foot_r, shin_r,
		Vector3(0.000, 0.000, 0.100), Vector3(0,0,0),
		Vector3(-20.0, -20.0, -20.0), Vector3(20.0, 20.0, 20.0))
	add_child(foot_r_joint)

	var arm_l_joint = _create_joint("Arm_l_joint", arm_l, chest,
		Vector3(0.550, 0.000, 0.000), Vector3(0,0,0),
		Vector3(0.0, -120.0, -100.0), Vector3(0.0, 60.0, 100.0))
	add_child(arm_l_joint)

	var forearm_l_joint = _create_joint("Forearm_l_joint", forearm_l, arm_l,
		Vector3(0.500, 0.000, 0.000), Vector3(0,0,0),
		Vector3(0.0, -120.0, 0.0), Vector3(0.0, 0.0, 0.0))
	add_child(forearm_l_joint)

	var hand_l_joint = _create_joint("Hand_l_joint", hand_l, forearm_l,
		Vector3(0.350, 0.000, 0.000), Vector3(0,0,0),
		Vector3(-30.0, -30.0, -30.0), Vector3(30.0, 30.0, 30.0))
	add_child(hand_l_joint)

	var arm_r_joint = _create_joint("Arm_r_joint", arm_r, chest,
		Vector3(-0.550, 0.000, 0.000), Vector3(0,0,0),
		Vector3(0.0, -120.0, -100.0), Vector3(0.0, 60.0, 100.0))
	add_child(arm_r_joint)

	var forearm_r_joint = _create_joint("Forearm_r_joint", forearm_r, arm_r,
		Vector3(-0.500, 0.000, 0.000), Vector3(0,0,0),
		Vector3(0.0, -120.0, 0.0), Vector3(0.0, 0.0, 0.0))
	add_child(forearm_r_joint)

	var hand_r_joint = _create_joint("Hand_r_joint", hand_r, forearm_r,
		Vector3(-0.350, 0.000, 0.000), Vector3(0,0,0),
		Vector3(-30.0, -30.0, -30.0), Vector3(30.0, 30.0, 30.0))
	add_child(hand_r_joint)

	joints = [null, chest_joint, spine_joint, head_joint, thigh_l_joint, shin_l_joint, foot_l_joint, thigh_r_joint, shin_r_joint, foot_r_joint, arm_l_joint, forearm_l_joint, hand_l_joint, arm_r_joint, forearm_r_joint, hand_r_joint]

	# Joint limits in degrees, same order as joints array
	# [null(hips), chest, spine, head, thigh_l, shin_l, foot_l, thigh_r, shin_r, foot_r, arm_l, forearm_l, hand_l, arm_r, forearm_r, hand_r]
	joint_lower_limits = [
		Vector3.ZERO,                     # [0] hips (no joint)
		Vector3(-20.0, -20.0, -15.0),    # [1] chest_joint
		Vector3(-20.0, -20.0, -15.0),    # [2] spine_joint
		Vector3(-40.0, -40.0, -40.0),    # [3] head_joint
		Vector3(-90.0, -20.0, -30.0),    # [4] thigh_l_joint
		Vector3(0.0,    0.0,   0.0),     # [5] shin_l_joint
		Vector3(-20.0, -20.0, -20.0),    # [6] foot_l_joint
		Vector3(-90.0, -20.0, -30.0),    # [7] thigh_r_joint
		Vector3(0.0,    0.0,   0.0),     # [8] shin_r_joint
		Vector3(-20.0, -20.0, -20.0),    # [9] foot_r_joint
		Vector3(0.0,  -120.0, -100.0),   # [10] arm_l_joint
		Vector3(0.0,  -120.0,   0.0),    # [11] forearm_l_joint
		Vector3(-30.0, -30.0, -30.0),    # [12] hand_l_joint
		Vector3(0.0,  -120.0, -100.0),   # [13] arm_r_joint
		Vector3(0.0,  -120.0,   0.0),    # [14] forearm_r_joint
		Vector3(-30.0, -30.0, -30.0),    # [15] hand_r_joint
	]
	joint_upper_limits = [
		Vector3.ZERO,                    # [0] hips
		Vector3(20.0,  20.0,  15.0),    # [1] chest_joint
		Vector3(20.0,  20.0,  15.0),    # [2] spine_joint
		Vector3(40.0,  40.0,  40.0),    # [3] head_joint
		Vector3(30.0,  20.0,  30.0),    # [4] thigh_l_joint
		Vector3(120.0,  0.0,   0.0),    # [5] shin_l_joint
		Vector3(20.0,  20.0,  20.0),    # [6] foot_l_joint
		Vector3(30.0,  20.0,  30.0),    # [7] thigh_r_joint
		Vector3(120.0,  0.0,   0.0),    # [8] shin_r_joint
		Vector3(20.0,  20.0,  20.0),    # [9] foot_r_joint
		Vector3(0.0,   60.0, 100.0),    # [10] arm_l_joint
		Vector3(0.0,    0.0,   0.0),    # [11] forearm_l_joint
		Vector3(30.0,  30.0,  30.0),    # [12] hand_l_joint
		Vector3(0.0,   60.0, 100.0),    # [13] arm_r_joint
		Vector3(0.0,    0.0,   0.0),    # [14] forearm_r_joint
		Vector3(30.0,  30.0,  30.0),    # [15] hand_r_joint
	]


func _physics_process(_delta: float) -> void:
	pass

func _create_body_part(part_name: String, pos: Vector3, mass: float, shape: Shape3D) -> RigidBody3D:
	var body = RigidBody3D.new()
	body.name = part_name
	body.position = pos
	body.mass = mass
	body.linear_damp = 0.05
	body.angular_damp = 0.05
	body.continuous_cd = false # CCD is notoriously buggy with joints in Godot and causes physics explosions!
	body.can_sleep = false
	
	# Prevent self-collisions by isolating the agent on layer 2, colliding only with floor (layer 1)
	body.collision_layer = 2
	body.collision_mask = 1
	
	var col = CollisionShape3D.new()
	col.shape = shape
	
	var lower_name = part_name.to_lower()
	if shape is CapsuleShape3D and (lower_name == "hips" or lower_name == "chest" or "arm" in lower_name):
		col.rotation_degrees.z = 90
		
	body.add_child(col)
	return body

func _create_joint(joint_name: String, body_a: RigidBody3D, body_b: RigidBody3D, anchor_a: Vector3, _anchor_b: Vector3, angular_lower: Vector3, angular_upper: Vector3) -> Generic6DOFJoint3D:
	var joint = Generic6DOFJoint3D.new()
	joint.name = joint_name
	joint.position = body_a.position + anchor_a
	joint.node_a = body_a.get_path()
	joint.node_b = body_b.get_path()
	
	joint.set("linear_limit_x/enabled", true)
	joint.set("linear_limit_x/upper_distance", 0.0)
	joint.set("linear_limit_x/lower_distance", 0.0)
	joint.set("linear_limit_y/enabled", true)
	joint.set("linear_limit_y/upper_distance", 0.0)
	joint.set("linear_limit_y/lower_distance", 0.0)
	joint.set("linear_limit_z/enabled", true)
	joint.set("linear_limit_z/upper_distance", 0.0)
	joint.set("linear_limit_z/lower_distance", 0.0)
	
	joint.set("angular_limit_x/enabled", true)
	joint.set("angular_limit_x/lower_angle", deg_to_rad(angular_lower.x if angular_lower.x != 0.0 else -0.01))
	joint.set("angular_limit_x/upper_angle", deg_to_rad(angular_upper.x if angular_upper.x != 0.0 else 0.01))
	joint.set("angular_limit_y/enabled", true)
	joint.set("angular_limit_y/lower_angle", deg_to_rad(angular_lower.y if angular_lower.y != 0.0 else -0.01))
	joint.set("angular_limit_y/upper_angle", deg_to_rad(angular_upper.y if angular_upper.y != 0.0 else 0.01))
	joint.set("angular_limit_z/enabled", true)
	joint.set("angular_limit_z/lower_angle", deg_to_rad(angular_lower.z if angular_lower.z != 0.0 else -0.01))
	joint.set("angular_limit_z/upper_angle", deg_to_rad(angular_upper.z if angular_upper.z != 0.0 else 0.01))
	
	joint.set("angular_spring_x/enabled", true)
	joint.set("angular_spring_x/stiffness", 1.0)
	joint.set("angular_spring_x/damping", 0.1)
	joint.set("angular_spring_y/enabled", true)
	joint.set("angular_spring_y/stiffness", 1.0)
	joint.set("angular_spring_y/damping", 0.1)
	joint.set("angular_spring_z/enabled", true)
	joint.set("angular_spring_z/stiffness", 1.0)
	joint.set("angular_spring_z/damping", 0.1)
	return joint

func _capsule_shape(radius: float, height: float, _horizontal: bool = false) -> CapsuleShape3D:
	var shape = CapsuleShape3D.new()
	shape.radius = radius
	shape.height = height
	return shape

func _box_shape(size: Vector3) -> BoxShape3D:
	var shape = BoxShape3D.new()
	shape.size = size
	return shape

func _sphere_shape(radius: float) -> SphereShape3D:
	var shape = SphereShape3D.new()
	shape.radius = radius
	return shape
