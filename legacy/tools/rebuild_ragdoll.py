from pathlib import Path
import re

# Body parts definitions from Unity Prefab extracted earlier
body_parts = {
    'hips': {'pos': (0.000, 3.670, 0.000), 'shape': 'capsule', 'scale': (1.284, 0.391, 0.733), 'mass': 15.0},
    'chest': {'pos': (0.000, 5.158, 0.000), 'shape': 'capsule', 'scale': (1.509, 0.496, 0.768), 'mass': 8.0},
    'spine': {'pos': (0.000, 4.353, 0.000), 'shape': 'capsule', 'scale': (1.086, 0.281, 0.430), 'mass': 10.0},
    'head': {'pos': (0.000, 6.520, 0.000), 'shape': 'sphere', 'scale': (1.301, 1.301, 1.301), 'mass': 6.0},
    
    'thigh_l': {'pos': (-0.400, 2.870, 0.000), 'shape': 'capsule', 'scale': (0.577, 0.683, 0.577), 'mass': 14.0},
    'shin_l': {'pos': (-0.400, 1.870, 0.000), 'shape': 'capsule', 'scale': (0.390, 0.609, 0.390), 'mass': 7.0},
    'foot_l': {'pos': (-0.400, 1.270, 0.100), 'shape': 'box', 'scale': (0.136, 0.700, 0.398), 'mass': 5.0},
    
    'thigh_r': {'pos': (0.400, 2.870, 0.000), 'shape': 'capsule', 'scale': (0.577, 0.683, 0.577), 'mass': 14.0},
    'shin_r': {'pos': (0.400, 1.870, 0.000), 'shape': 'capsule', 'scale': (0.390, 0.609, 0.390), 'mass': 7.0},
    'foot_r': {'pos': (0.400, 1.270, 0.100), 'shape': 'box', 'scale': (0.136, 0.700, 0.398), 'mass': 5.0},
    
    'arm_l': {'pos': (-1.250, 5.158, 0.000), 'shape': 'capsule', 'scale': (0.535, 0.635, 0.403), 'mass': 4.0},
    'forearm_l': {'pos': (-2.250, 5.158, 0.000), 'shape': 'capsule', 'scale': (0.462, 0.555, 0.348), 'mass': 3.0},
    'hand_l': {'pos': (-2.950, 5.158, 0.000), 'shape': 'sphere', 'scale': (0.500, 0.500, 0.500), 'mass': 2.0},
    
    'arm_r': {'pos': (1.250, 5.158, 0.000), 'shape': 'capsule', 'scale': (0.535, 0.635, 0.403), 'mass': 4.0},
    'forearm_r': {'pos': (2.250, 5.158, 0.000), 'shape': 'capsule', 'scale': (0.462, 0.555, 0.348), 'mass': 3.0},
    'hand_r': {'pos': (2.950, 5.158, 0.000), 'shape': 'sphere', 'scale': (0.500, 0.500, 0.500), 'mass': 2.0}
}

joints = {
    'spine_joint': {'a': 'Spine', 'b': 'Hips', 'anchor': (0, -0.3, 0), 'low_x': -20, 'high_x': 20, 'y': 20, 'z': 15},
    'chest_joint': {'a': 'Chest', 'b': 'Spine', 'anchor': (0, -0.5, 0), 'low_x': -20, 'high_x': 20, 'y': 20, 'z': 15},
    'head_joint': {'a': 'Head', 'b': 'Chest', 'anchor': (0, -0.85, 0), 'low_x': -40, 'high_x': 40, 'y': 40, 'z': 40},
    
    'thigh_l_joint': {'a': 'ThighL', 'b': 'Hips', 'anchor': (0, 0.5, 0), 'low_x': -90, 'high_x': 30, 'y': 30, 'z': 20},
    'shin_l_joint': {'a': 'ShinL', 'b': 'ThighL', 'anchor': (0, 0.5, 0), 'low_x': 0, 'high_x': 120, 'y': 5, 'z': 5},
    'foot_l_joint': {'a': 'FootL', 'b': 'ShinL', 'anchor': (0, 0, -0.1), 'low_x': -20, 'high_x': 20, 'y': 20, 'z': 20},
    
    'thigh_r_joint': {'a': 'ThighR', 'b': 'Hips', 'anchor': (0, 0.5, 0), 'low_x': -90, 'high_x': 30, 'y': 30, 'z': 20},
    'shin_r_joint': {'a': 'ShinR', 'b': 'ThighR', 'anchor': (0, 0.5, 0), 'low_x': 0, 'high_x': 120, 'y': 5, 'z': 5},
    'foot_r_joint': {'a': 'FootR', 'b': 'ShinR', 'anchor': (0, 0, -0.1), 'low_x': -20, 'high_x': 20, 'y': 20, 'z': 20},
    
    'arm_l_joint': {'a': 'ArmL', 'b': 'Chest', 'anchor': (0.55, 0, 0), 'low_x': -60, 'high_x': 120, 'y': 100, 'z': 0},
    'forearm_l_joint': {'a': 'ForearmL', 'b': 'ArmL', 'anchor': (0.5, 0, 0), 'low_x': -120, 'high_x': 0, 'y': 0, 'z': 0},
    'hand_l_joint': {'a': 'HandL', 'b': 'ForearmL', 'anchor': (0.35, 0, 0), 'low_x': -30, 'high_x': 30, 'y': 30, 'z': 30},
    
    'arm_r_joint': {'a': 'ArmR', 'b': 'Chest', 'anchor': (-0.55, 0, 0), 'low_x': -60, 'high_x': 120, 'y': 100, 'z': 0},
    'forearm_r_joint': {'a': 'ForearmR', 'b': 'ArmR', 'anchor': (-0.5, 0, 0), 'low_x': -120, 'high_x': 0, 'y': 0, 'z': 0},
    'hand_r_joint': {'a': 'HandR', 'b': 'ForearmR', 'anchor': (-0.35, 0, 0), 'low_x': -30, 'high_x': 30, 'y': 30, 'z': 30}
}

gdscript = """extends Node3D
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

func _ready() -> void:
	# Load the original FBX model for perfect visual matching
	var fbx_scene = load("res://models/WalkerRagdoll.fbx")
	if fbx_scene:
		visual_model = fbx_scene.instantiate()
		add_child(visual_model)
	
	build_ragdoll()

func build_ragdoll() -> void:
"""

name_map = {
    'hips': 'Hips', 'spine': 'Spine', 'chest': 'Chest', 'head': 'Head',
    'thigh_l': 'ThighL', 'shin_l': 'ShinL', 'foot_l': 'FootL',
    'thigh_r': 'ThighR', 'shin_r': 'ShinR', 'foot_r': 'FootR',
    'arm_l': 'ArmL', 'forearm_l': 'ForearmL', 'hand_l': 'HandL',
    'arm_r': 'ArmR', 'forearm_r': 'ForearmR', 'hand_r': 'HandR'
}

for name, data in body_parts.items():
    p = data['pos']
    s = data['scale']
    shape = data['shape']
    godot_name = name_map[name]
    
    if shape == 'capsule':
        r = 0.5 * max(s[0], s[2])
        h = 2.0 * s[1]
        shape_call = f'_capsule_shape({r:.3f}, {h:.3f}, {str(s[0] > s[1]).lower()})'
    elif shape == 'box':
        shape_call = f'_box_shape(Vector3({s[0]:.3f}, {s[1]:.3f}, {s[2]:.3f}))'
    elif shape == 'sphere':
        shape_call = f'_sphere_shape({0.5 * s[0]:.3f})'
        
    mass = data['mass']
    
    gdscript += f'\t# ===== {godot_name.upper()} =====\n'
    gdscript += f'\t{name.lower()} = _create_body_part(\"{godot_name}\", Vector3({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}), {mass:.1f}, {shape_call})\n'
    gdscript += f'\tadd_child({name.lower()})\n\n'

for jname, jdata in joints.items():
    a = jdata['a']
    b = jdata['b']
    ax = jdata['anchor']
    lx, hx, ly, lz = jdata['low_x'], jdata['high_x'], jdata['y'], jdata['z']
    
    # We need to map the CamelCase names back to the variable names for Godot reference
    var_a = [k for k,v in name_map.items() if v == a][0]
    var_b = [k for k,v in name_map.items() if v == b][0]
    
    gdscript += f'\tvar {jname} = _create_joint(\"{jname.capitalize()}\", {var_a}, {var_b},\n'
    gdscript += f'\t\tVector3({ax[0]:.3f}, {ax[1]:.3f}, {ax[2]:.3f}), Vector3(0,0,0),\n'
    gdscript += f'\t\tVector3({lx:.1f}, {-ly:.1f}, {-lz:.1f}), Vector3({hx:.1f}, {ly:.1f}, {lz:.1f}))\n'
    gdscript += f'\tadd_child({jname})\n\n'

gdscript += "\tjoints = [null, chest_joint, spine_joint, head_joint, thigh_l_joint, shin_l_joint, foot_l_joint, thigh_r_joint, shin_r_joint, foot_r_joint, arm_l_joint, forearm_l_joint, hand_l_joint, arm_r_joint, forearm_r_joint, hand_r_joint]\n\n"

gdscript += """
func _physics_process(_delta: float) -> void:
	if visual_model:
		for rb_name in fbx_mapping:
			var rb = get_node_or_null(rb_name)
			if rb and rb is RigidBody3D:
				var fbx_node_name = fbx_mapping[rb_name]
				var vis_node = visual_model.find_child(fbx_node_name, true, false)
				if vis_node:
					vis_node.global_transform = rb.global_transform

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
	
	# Adjust orientation for arms if capsule
	if shape is CapsuleShape3D and "Arm" in part_name:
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
"""

with open(Path(__file__).resolve().parents[1] / "walker" / "walker_ragdoll.gd", "w") as f:
    f.write(gdscript)

print("Updated walker_ragdoll.gd successfully to use FBX visuals!")
