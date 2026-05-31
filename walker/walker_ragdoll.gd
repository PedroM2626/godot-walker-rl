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

	# Calculate visual offsets so meshes keep their original FBX rotations
	if visual_model:
		for rb_name in fbx_mapping:
			var rb = get_node_or_null(rb_name)
			if rb and rb is RigidBody3D:
				var fbx_node_name = fbx_mapping[rb_name]
				var vis_node = visual_model.find_child(fbx_node_name, true, false)
				if vis_node:
					vis_offsets[rb_name] = rb.global_transform.affine_inverse() * vis_node.global_transform

func build_ragdoll() -> void:
	# ===== HIPS =====
	hips = _create_body_part("Hips", Vector3(0.000, 3.670, 0.000), 15.0, _capsule_shape(0.366, 1.284))
	add_child(hips)

	# ===== SPINE =====
	spine = _create_body_part("Spine", Vector3(0.000, 4.353, 0.000), 10.0, _capsule_shape(0.525, 0.886))
	add_child(spine)

	# ===== CHEST =====
	chest = _create_body_part("Chest", Vector3(0.000, 5.158, 0.000), 8.0, _capsule_shape(0.384, 1.509))
	add_child(chest)

	# ===== HEAD =====
	head = _create_body_part("Head", Vector3(0.000, 6.520, 0.000), 6.0, _sphere_shape(0.650))
	add_child(head)

	# ===== THIGHL =====
	thigh_l = _create_body_part("ThighL", Vector3(-0.400, 2.870, 0.000), 14.0, _capsule_shape(0.288, 1.366, false))
	add_child(thigh_l)

	# ===== SHINL =====
	shin_l = _create_body_part("ShinL", Vector3(-0.400, 1.870, 0.000), 7.0, _capsule_shape(0.195, 1.218, false))
	add_child(shin_l)

	# ===== FOOTL =====
	foot_l = _create_body_part("FootL", Vector3(-0.400, 1.270, -0.100), 5.0, _box_shape(Vector3(0.350, 0.136, 0.550)))
	add_child(foot_l)

	# ===== THIGHR =====
	thigh_r = _create_body_part("ThighR", Vector3(0.400, 2.870, 0.000), 14.0, _capsule_shape(0.288, 1.366, false))
	add_child(thigh_r)

	# ===== SHINR =====
	shin_r = _create_body_part("ShinR", Vector3(0.400, 1.870, 0.000), 7.0, _capsule_shape(0.195, 1.218, false))
	add_child(shin_r)

	# ===== FOOTR =====
	foot_r = _create_body_part("FootR", Vector3(0.400, 1.270, -0.100), 5.0, _box_shape(Vector3(0.350, 0.136, 0.550)))
	add_child(foot_r)

	# ===== ARML =====
	arm_l = _create_body_part("ArmL", Vector3(-1.250, 5.158, 0.000), 4.0, _capsule_shape(0.268, 1.270, false))
	add_child(arm_l)

	# ===== FOREARML =====
	forearm_l = _create_body_part("ForearmL", Vector3(-2.250, 5.158, 0.000), 3.0, _capsule_shape(0.231, 1.110, false))
	add_child(forearm_l)

	# ===== HANDL =====
	hand_l = _create_body_part("HandL", Vector3(-2.950, 5.158, 0.000), 2.0, _sphere_shape(0.250))
	add_child(hand_l)

	# ===== ARMR =====
	arm_r = _create_body_part("ArmR", Vector3(1.250, 5.158, 0.000), 4.0, _capsule_shape(0.268, 1.270, false))
	add_child(arm_r)

	# ===== FOREARMR =====
	forearm_r = _create_body_part("ForearmR", Vector3(2.250, 5.158, 0.000), 3.0, _capsule_shape(0.231, 1.110, false))
	add_child(forearm_r)

	# ===== HANDR =====
	hand_r = _create_body_part("HandR", Vector3(2.950, 5.158, 0.000), 2.0, _sphere_shape(0.250))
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
		Vector3(-30.0, -20.0, -30.0), Vector3(90.0, 20.0, 30.0))
	add_child(thigh_l_joint)

	var shin_l_joint = _create_joint("Shin_l_joint", shin_l, thigh_l,
		Vector3(0.000, 0.500, 0.000), Vector3(0,0,0),
		Vector3(-120.0, 0.0, 0.0), Vector3(0.0, 0.0, 0.0))
	add_child(shin_l_joint)

	var foot_l_joint = _create_joint("Foot_l_joint", foot_l, shin_l,
		Vector3(0.000, 0.000, 0.100), Vector3(0,0,0),
		Vector3(-20.0, -20.0, -20.0), Vector3(20.0, 20.0, 20.0))
	add_child(foot_l_joint)

	var thigh_r_joint = _create_joint("Thigh_r_joint", thigh_r, hips,
		Vector3(0.000, 0.500, 0.000), Vector3(0,0,0),
		Vector3(-30.0, -20.0, -30.0), Vector3(90.0, 20.0, 30.0))
	add_child(thigh_r_joint)

	var shin_r_joint = _create_joint("Shin_r_joint", shin_r, thigh_r,
		Vector3(0.000, 0.500, 0.000), Vector3(0,0,0),
		Vector3(-120.0, 0.0, 0.0), Vector3(0.0, 0.0, 0.0))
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


func _physics_process(_delta: float) -> void:
	if visual_model:
		for rb_name in fbx_mapping:
			var rb = get_node_or_null(rb_name)
			if rb and rb is RigidBody3D:
				var fbx_node_name = fbx_mapping[rb_name]
				var vis_node = visual_model.find_child(fbx_node_name, true, false)
				if vis_node and vis_offsets.has(rb_name):
					vis_node.global_transform = rb.global_transform * vis_offsets[rb_name]

func _create_body_part(part_name: String, pos: Vector3, mass: float, shape: Shape3D) -> RigidBody3D:
	var body = RigidBody3D.new()
	body.name = part_name
	body.position = pos
	body.mass = mass
	body.linear_damp = 0.05
	body.angular_damp = 0.05
	body.continuous_cd = true
	body.can_sleep = false
	
	var col = CollisionShape3D.new()
	col.shape = shape
	col.name = part_name + "Col"
	
	if shape is CapsuleShape3D and (part_name == "Hips" or part_name == "Chest" or "Arm" in part_name):
		col.rotation_degrees.z = 90
		
	body.add_child(col)
	return body

func _create_joint(joint_name: String, body_a: RigidBody3D, body_b: RigidBody3D, anchor_a: Vector3, _anchor_b: Vector3, angular_lower: Vector3, angular_upper: Vector3) -> Generic6DOFJoint3D:
	var joint = Generic6DOFJoint3D.new()
	joint.name = joint_name
	joint.position = body_a.position + anchor_a
	joint.node_a = NodePath("../" + body_a.name)
	joint.node_b = NodePath("../" + body_b.name)
	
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
	joint.set("angular_limit_x/lower_angle", deg_to_rad(angular_lower.x))
	joint.set("angular_limit_x/upper_angle", deg_to_rad(angular_upper.x))
	joint.set("angular_limit_y/enabled", true)
	joint.set("angular_limit_y/lower_angle", deg_to_rad(angular_lower.y))
	joint.set("angular_limit_y/upper_angle", deg_to_rad(angular_upper.y))
	joint.set("angular_limit_z/enabled", true)
	joint.set("angular_limit_z/lower_angle", deg_to_rad(angular_lower.z))
	joint.set("angular_limit_z/upper_angle", deg_to_rad(angular_upper.z))
	
	joint.set("angular_spring_x/enabled", true)
	joint.set("angular_spring_x/stiffness", 1.0)
	joint.set("angular_spring_x/damping", 100.0)
	joint.set("angular_spring_y/enabled", true)
	joint.set("angular_spring_y/stiffness", 1.0)
	joint.set("angular_spring_y/damping", 100.0)
	joint.set("angular_spring_z/enabled", true)
	joint.set("angular_spring_z/stiffness", 1.0)
	joint.set("angular_spring_z/damping", 100.0)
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
