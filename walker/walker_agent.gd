extends AIController3D
class_name WalkerAgent

## References to the ragdoll body parts (set via @export or found at runtime)
@export var ragdoll_root: Node3D

## The 16 body part nodes (RigidBody3D) in the same order as the Unity agent:
## hips, chest, spine, head, thighL, shinL, footL, thighR, shinR, footR,
## armL, forearmL, handL, armR, forearmR, handR
var body_parts: Array = []

## The 16 joints (Generic6DOFJoint3D) -- index 0 (hips) will be null
var joints: Array = []  # Array of Generic6DOFJoint3D or null

## Spring values tracked per joint (since Godot's angular spring API may differ)
var joint_spring_values: Array = []

## Initial state for reset


## Objective
@export var objective_node: Node3D

## Settings (matching Unity values but scaled for Godot physics if needed)
var max_torque_magnitude: float = 100.0
var max_spring_value: float = 10000.0

@export var torque_multiplier: float = 1.0 # Matched to Unity
@export var spring_multiplier: float = 1.0 # Matched to Unity
var objective_distance: float = 20.0
var objective_reach_distance: float = 2.25
var progress_reward_scale: float = 0.03 # Matched to Unity
var objective_reward_val: float = 2.0
var time_penalty_per_step: float = 0.001

## Action sizes (matching Unity agent)
var torque_action_size: int = 48   # 16 body parts * 3 torque axes
var spring_action_size: int = 16   # 1 per body part
var movement_action_size: int = 2  # forward + upward

## Total action size = 66 continuous
## Total observation size = 223 (16*13 body parts + 15 non-null joints)

var previous_distance_to_objective: float = 0.0
var current_steps: int = 0
var current_episode: int = 1
var last_reward_val: float = 0.0
var total_reward: float = 0.0
var total_steps: int = 0

## Body part name order (for node lookup)
const BODY_PART_NAMES: Array[String] = [
	"Hips", "Chest", "Spine", "Head",
	"ThighL", "ShinL", "FootL",
	"ThighR", "ShinR", "FootR",
	"ArmL", "ForearmL", "HandL",
	"ArmR", "ForearmR", "HandR"
]


func _ready() -> void:
	super._ready()
	add_to_group("AGENT")


func initialize_from_ragdoll() -> void:
	"""Called by WalkerEnv after the ragdoll is fully built."""
	if not ragdoll_root:
		return
	
	_find_body_parts()
	_find_joints()
	_save_initial_state()
	
	# Initialize joint spring values
	joint_spring_values.clear()
	for i in range(16):
		joint_spring_values.append(1.0)
	
	# Connect collision signals for fall detection
	# (Hips, Spine, Chest, Head, Arms are not allowed to touch floor)
	for i in range(body_parts.size()):
		var part = body_parts[i]
		if part:
			part.contact_monitor = true
			part.max_contacts_reported = 4
			part.body_entered.connect(_on_body_part_entered.bind(part))
	
	if objective_node and body_parts.size() > 0 and body_parts[0]:
		previous_distance_to_objective = body_parts[0].global_position.distance_to(
			objective_node.global_position
		)


func _find_body_parts() -> void:
	body_parts.clear()
	for part_name in BODY_PART_NAMES:
		var node = ragdoll_root.find_child(part_name, true, false)
		if node and node is RigidBody3D:
			body_parts.append(node as RigidBody3D)
		else:
			push_warning("WalkerAgent: Could not find RigidBody3D named '%s'" % part_name)
			body_parts.append(null)


func _find_joints() -> void:
	joints.clear()
	
	# If the ragdoll is a WalkerRagdoll, use its pre-built joints array directly
	if ragdoll_root is WalkerRagdoll:
		joints = (ragdoll_root as WalkerRagdoll).joints.duplicate()
		return
	
	# Fallback: search for joints by matching node_a paths
	for i in range(body_parts.size()):
		if i == 0:
			joints.append(null)  # Hips has no joint
		else:
			var body = body_parts[i]
			if body:
				var joint_node = _find_joint_for_body(body)
				joints.append(joint_node)
			else:
				joints.append(null)


func _find_joint_for_body(body: RigidBody3D):
	# Search siblings in the ragdoll root for a joint whose node_a matches this body
	if not ragdoll_root:
		return null
	
	for child in ragdoll_root.get_children():
		if child is Generic6DOFJoint3D:
			var joint = child as Generic6DOFJoint3D
			# Check if this joint connects to our body
			var node_a_path = joint.node_a
			if node_a_path and ragdoll_root.get_node_or_null(node_a_path) == body:
				return joint
	return null


func reset() -> void:
	current_steps = 0
	current_episode += 1
	# We don't reset total_reward or total_steps here to keep them cumulative for the HUD
	reward = 0.0
	done = false
	
	# 1. Restore all body parts to initial GLOBAL state
	for i in range(body_parts.size()):
		var part = body_parts[i]
		if part:
			# Use transform to reset position and rotation in one go
			part.global_transform = initial_transforms[i]
			part.linear_velocity = Vector3.ZERO
			part.angular_velocity = Vector3.ZERO
			
			# Force physics state update
			PhysicsServer3D.body_set_state(
				part.get_rid(), 
				PhysicsServer3D.BODY_STATE_TRANSFORM, 
				initial_transforms[i]
			)
	
	# 2. Reset Skeleton to default pose (prevent snapping back to fallen pose)
	var skeleton = ragdoll_root.find_child("Skeleton3D", true, false)
	if skeleton and skeleton is Skeleton3D:
		skeleton.reset_bone_poses()
	
	# 3. Reset spring tracking
	for i in range(joint_spring_values.size()):
		joint_spring_values[i] = 1.0
	
	# 4. Objective Reset
	if objective_node and initial_transforms.size() > 0:
		# Unity uses a fixed objective position: (0, 0.5, 20) relative to start
		# We will place it 20 units forward (-Z axis) from the starting position
		var forward_dir = -ragdoll_root.global_basis.z.normalized()
		objective_node.global_position = initial_transforms[0].origin + forward_dir * objective_distance
		objective_node.global_position.y = 0.5 
		
		previous_distance_to_objective = initial_transforms[0].origin.distance_to(objective_node.global_position)
	
	current_steps = 0
	needs_reset = false


var initial_transforms: Array[Transform3D] = []

func _save_initial_state() -> void:
	initial_transforms.clear()
	for part in body_parts:
		if part:
			initial_transforms.append(part.global_transform)
		else:
			initial_transforms.append(Transform3D.IDENTITY)


# ============================================================
# Observation Space: 223 values
# ============================================================
# Per body part (16 parts, 13 values each = 208):
#   - local position (3)
#   - local rotation as quaternion (4)
#   - linear velocity (3)
#   - angular velocity (3)
# Per joint (15 non-null joints, 1 value each = 15):
#   - normalized spring value
# Total: 208 + 15 = 223

# Define the physical hierarchy for observations (child -> parent)
const BODY_PART_PARENTS: Dictionary = {
	"Hips": null,
	"Spine": "Hips",
	"Chest": "Spine",
	"Head": "Chest",
	"ThighL": "Hips",
	"ShinL": "ThighL",
	"FootL": "ShinL",
	"ThighR": "Hips",
	"ShinR": "ThighR",
	"FootR": "ShinR",
	"ArmL": "Chest",
	"ForearmL": "ArmL",
	"HandL": "ForearmL",
	"ArmR": "Chest",
	"ForearmR": "ArmR",
	"HandR": "ForearmR"
}

func get_obs() -> Dictionary:
	var obs := []
	
	# If not yet initialized, return zeros
	if body_parts.size() == 0:
		for i in range(223):
			obs.append(0.0)
		return {"obs": obs}
	
	# 1. Body part observations (16 parts * 13 values = 208)
	for i in range(BODY_PART_NAMES.size()):
		var part_name = BODY_PART_NAMES[i]
		var part = body_parts[i]
		
		if not part:
			for j in range(13): obs.append(0.0)
			continue
			
		# Hierarchy-aware local observations
		var parent_name = BODY_PART_PARENTS[part_name]
		var parent_node: Node3D = null
		if parent_name:
			var p_idx = BODY_PART_NAMES.find(parent_name)
			if p_idx != -1:
				parent_node = body_parts[p_idx]
		
		var local_pos: Vector3
		var local_rot: Quaternion
		var local_vel: Vector3
		var local_ang_vel: Vector3
		
		if parent_node:
			var inv_parent_trans = parent_node.global_transform.inverse()
			local_pos = inv_parent_trans * part.global_position
			local_rot = Quaternion(inv_parent_trans.basis * part.global_transform.basis)
			local_vel = part.linear_velocity
			local_ang_vel = part.angular_velocity
		else:
			# Root (Hips) observations are relative to the agent root node
			var inv_root_trans = ragdoll_root.global_transform.inverse()
			local_pos = ragdoll_root.to_local(part.global_position)
			local_rot = Quaternion(inv_root_trans.basis * part.global_transform.basis)
			local_vel = part.linear_velocity
			local_ang_vel = part.angular_velocity
		
		# Mapping: Pos/LinVel -> (x, y, -z) | Quat -> (x, y, -z, -w) | AngVel -> (-x, -y, -z)
		
		# Position (3)
		obs.append(local_pos.x)
		obs.append(local_pos.y)
		obs.append(-local_pos.z) # Invert Z
		
		# Rotation (4)
		# Unity Quat = (-Godot X, -Godot Y, Godot Z, Godot W)
		var q_x = -local_rot.x
		var q_y = -local_rot.y
		var q_z = local_rot.z
		var q_w = local_rot.w
		
		if q_w < 0.0:
			q_x = -q_x
			q_y = -q_y
			q_z = -q_z
			q_w = -q_w
			
		obs.append(q_x)
		obs.append(q_y)
		obs.append(q_z)
		obs.append(q_w)
		
		# Local Velocity (3)
		# Unity Vel = (Godot X, Godot Y, -Godot Z)
		obs.append(local_vel.x)
		obs.append(local_vel.y)
		obs.append(-local_vel.z) 
		
		# Local Angular Velocity (3)
		# Unity AngVel = (-Godot X, -Godot Y, Godot Z)
		obs.append(-local_ang_vel.x) 
		obs.append(-local_ang_vel.y) 
		obs.append(local_ang_vel.z)
	
	# 2. Joint observations (15 joints * 1 value = 15)
	for i in range(1, 16): # Force exactly 15 iterations for joints 1-15
		if i < joints.size() and joints[i] and current_spring_actions.size() > i:
			obs.append(float(current_spring_actions[i]))
		else:
			var spring_val = joint_spring_values[i] / max_spring_value
			obs.append(clamp(spring_val, 0.0, 1.0))
	
	# FINAL SANITY CHECK
	if obs.size() != 223:
		printerr("WalkerAgent ERROR: Obs size mismatch! Got ", obs.size(), " expected 223")
		while obs.size() < 223:
			obs.append(0.0)
		if obs.size() > 223:
			obs = obs.slice(0, 223)

	return {"obs": obs}


func get_obs_space() -> Dictionary:
	return {
		"obs": {"size": [223], "space": "box"},
	}


# ============================================================
# Action Space: 66 continuous values
# ============================================================
# [0..47]  - torques: 16 parts * 3 axes
# [48..63] - spring values: 16 parts * 1
# [64..65] - movement: forward + upward

func get_action_space() -> Dictionary:
	return {
		"actions": {"size": 66, "action_type": "continuous"},
	}


# Cached actions for continuous physics application
var current_torque_actions: Array = []
var current_spring_actions: Array = []
var current_forward_action: float = 0.0
var current_upward_action: float = 0.0

var _first_action_received: bool = false

func set_action(action) -> void:
	if body_parts.size() == 0:
		return
	
	if not _first_action_received:
		_first_action_received = true
		print("Walker: Agent '", name, "' received first action from ONNX model!")
	
	var action_values: Array = []
	var raw = action.get("actions", [])
	if raw is Array:
		action_values = raw
	else:
		action_values = [float(raw)]
	
	if action_values.size() < 66:
		return
	
	var torque_action_size = 48
	var spring_action_size = 16
	
	# Extract sub-actions and store them for _physics_process
	current_torque_actions = action_values.slice(0, torque_action_size)
	current_spring_actions = action_values.slice(torque_action_size, torque_action_size + spring_action_size)
	current_forward_action = float(action_values[torque_action_size + spring_action_size])
	current_upward_action = float(action_values[torque_action_size + spring_action_size + 1])
	
	# Fallback for near-zero actions (matching Unity heuristic)
	var hips_body = body_parts[0]
	if abs(current_forward_action) < 0.02 and abs(current_upward_action) < 0.02 and hips_body and objective_node:
		var local_target = ragdoll_root.to_local(objective_node.global_position)
		current_forward_action = clamp(local_target.z / max(objective_distance, 0.01), -1.0, 1.0)
		current_upward_action = 1.0 if hips_body.global_position.y < 3.0 else 0.35
		
		for i in range(current_spring_actions.size()):
			if abs(float(current_spring_actions[i])) < 0.02:
				current_spring_actions[i] = 0.25
func _physics_process(_delta: float) -> void:
	if current_torque_actions.size() == 0:
		return
		
	# Handle Python's explicit reset request (start of episode)
	if needs_reset:
		reset()
		needs_reset = false
		return
		
	# Self-reset logic for Godot RL Agents
	if is_done():
		done = true # SyncNode will read this and then clear it via get_done()
		reset()
		return
		
	# Apply forces CONTINUOUSLY every physics frame (otherwise they are only applied 1/action_repeat of the time)
	_apply_torques(current_torque_actions) 
	_update_joint_springs(current_spring_actions)
	_apply_movement(current_forward_action, current_upward_action)


func _apply_torques(torque_actions: Array) -> void:
	# Unity applies torque in global space. maxTorqueMagnitude is 100.
	var clamped_torque = clamp(max_torque_magnitude * 0.75, 0.0, max_torque_magnitude) * torque_multiplier
	
	for i in range(body_parts.size()):
		var part = body_parts[i]
		if part:
			var idx = i * 3
			if idx + 2 < torque_actions.size():
				# Convert Unity global torque (X, Y, Z) to Godot global torque (-X, -Y, Z)
				# Torque is a pseudo-vector, so when Z is flipped (handedness change), X and Y torques are inverted.
				var global_torque = Vector3(
					-float(torque_actions[idx]), 
					-float(torque_actions[idx + 1]), 
					float(torque_actions[idx + 2])
				) * clamped_torque
				
				part.apply_torque(global_torque)


func _update_joint_springs(spring_actions: Array) -> void:
	for i in range(min(joints.size(), spring_actions.size())):
		var joint = joints[i]
		if joint and joint is Generic6DOFJoint3D:
			var spring_val = clamp(float(spring_actions[i]) * max_spring_value, 0, max_spring_value) * spring_multiplier
			
			# Track the original Unity-scale spring value for observations
			if i < joint_spring_values.size():
				joint_spring_values[i] = spring_val
			
			# Scale down for Godot's physics engine.
			var godot_stiffness = spring_val * 0.0001
			
			joint.set_param_x(Generic6DOFJoint3D.PARAM_ANGULAR_SPRING_STIFFNESS, godot_stiffness)
			joint.set_param_y(Generic6DOFJoint3D.PARAM_ANGULAR_SPRING_STIFFNESS, godot_stiffness)
			joint.set_param_z(Generic6DOFJoint3D.PARAM_ANGULAR_SPRING_STIFFNESS, godot_stiffness)


func _apply_movement(forward_action: float, upward_action: float) -> void:
	# Add slight extra force matching Unity's heuristic (or just rely on torque/springs)
	# This represents the internal strength/momentum of the Walker trying to stand/walk.
	var root_body = body_parts[0] if body_parts.size() > 0 else null
	if root_body:
		var forward_force = -ragdoll_root.global_basis.z.normalized() * forward_action * 10.0
		var upward_force = Vector3.UP * upward_action * 10.0
		root_body.apply_central_force(forward_force + upward_force)

func get_obs() -> Dictionary:
	var obs = []
	
	if body_parts.size() == 0 or not objective_node:
		# Return zeroed observation if not initialized
		var zeroed = []
		zeroed.resize(223)
		zeroed.fill(0.0)
		return {"obs": zeroed}
	
	var hips_body = body_parts[0]
	var hips_transform = hips_body.global_transform
	
	# 1. Target Position (Relative to Hips) - 3 values
	var target_local = hips_transform.affine_inverse() * objective_node.global_position
	obs.append(target_local.x)
	obs.append(target_local.y)
	obs.append(target_local.z)
	
	# 2. Hips Data (Height, Velocity, Angular Velocity, Rotation) - 13 values
	# Note: In Unity, local rotation is relative to the root. We'll use basis vectors or Quaternions.
	var hips_quat = Quaternion(hips_transform.basis).normalized()
	obs.append(hips_quat.x)
	obs.append(hips_quat.y)
	obs.append(hips_quat.z)
	obs.append(hips_quat.w)
	
	obs.append(hips_body.global_position.y) # Height
	
	var h_vel = hips_body.linear_velocity
	obs.append(h_vel.x)
	obs.append(h_vel.y)
	obs.append(h_vel.z)
	
	var h_avel = hips_body.angular_velocity
	obs.append(h_avel.x)
	obs.append(h_avel.y)
	obs.append(h_avel.z)
	
	# 3. Body Parts (Velocity, Angular Velocity, Local Pos/Rot) - 15 parts * 13 = 195 values
	# Skip Hips (index 0)
	for i in range(1, body_parts.size()):
		var part = body_parts[i]
		
		# Local transform relative to Hips
		var local_trans = hips_transform.affine_inverse() * part.global_transform
		
		var p_quat = Quaternion(local_trans.basis).normalized()
		obs.append(p_quat.x)
		obs.append(p_quat.y)
		obs.append(p_quat.z)
		obs.append(p_quat.w)
		
		obs.append(local_trans.origin.x)
		obs.append(local_trans.origin.y)
		obs.append(local_trans.origin.z)
		
		var p_vel = part.linear_velocity
		obs.append(p_vel.x)
		obs.append(p_vel.y)
		obs.append(p_vel.z)
		
		var p_avel = part.angular_velocity
		obs.append(p_avel.x)
		obs.append(p_avel.y)
		obs.append(p_avel.z)
		
	# 4. Joint Springs Output - 15 joints * 1 = 15 values
	for val in joint_spring_values:
		obs.append(val / max_spring_value) # Normalized 0 to 1
	
	# Ensure exactly 223
	while obs.size() < 223:
		obs.append(0.0)
	obs.resize(223)

	return {"obs": obs}

func get_reward() -> float:
	var step_reward = 0.0
	current_steps += 1
	
	if body_parts.size() < 4:
		return step_reward
		
	var hips_body = body_parts[0]
	var head_body = body_parts[3]
	var foot_l = body_parts[6] if body_parts.size() > 6 else null
	var foot_r = body_parts[9] if body_parts.size() > 9 else null
	
	if not hips_body or not head_body:
		return step_reward
	
	# Distance progress reward
	if objective_node:
		var current_distance = hips_body.global_position.distance_to(objective_node.global_position)
		var distance_delta = previous_distance_to_objective - current_distance
		step_reward += distance_delta * progress_reward_scale
		previous_distance_to_objective = current_distance
		
		if current_distance <= objective_reach_distance:
			step_reward += objective_reward_val
			# Goal reached!
	
	# Forward velocity reward
	var velocity = hips_body.linear_velocity
	var forward_dir = -ragdoll_root.global_basis.z.normalized()
	var forward_velocity = velocity.dot(forward_dir)
	step_reward += clamp(forward_velocity * 0.1, 0.0, 1.0)
	
	# Stand penalty if not moving
	if velocity.length() < 0.1:
		step_reward -= 0.01
		
	# Foot stepping reward (encourages walking)
	if foot_l and foot_r:
		if foot_l.global_position.y > 0.7 and foot_r.global_position.y < 0.5:
			step_reward += 0.01
		elif foot_r.global_position.y > 0.7 and foot_l.global_position.y < 0.5:
			step_reward += 0.01
			
	# Penalty for falling
	if is_done():
		step_reward -= 1.0
		
	reward += step_reward
	return step_reward

func is_done() -> bool:
	if not body_parts or body_parts.size() == 0:
		return false
	
	var hips_body = body_parts[0]
	if not hips_body:
		return false
	
	# The agent is 6.5 meters tall. Hips start at 3.67m.
	# Fall threshold is heavily lowered to 1.5m to allow squatting/bending.
	if hips_body.global_position.y < 1.5:
		return true
	
	# Head starts at 6.52m.
	var head_body = body_parts[3] if body_parts.size() > 3 else null
	if head_body and head_body.global_position.y < 1.8:
		return true
	
	if objective_node:
		var dist = hips_body.global_position.distance_to(objective_node.global_position)
		if dist <= objective_reach_distance:
			return true
	
	if current_steps > 1000:
		return true
	
	return false

func get_done() -> bool:
	return done

func set_done_false():
	done = false

func reset() -> void:
	current_steps = 0
	current_episode += 1
	reward = 0.0
	# We intentionally do NOT set done = false here!
	# The SyncNode MUST read done=true via get_done() before it clears it,
	# otherwise the Python RL script will never know the agent died.
	
	# 1. Restore all body parts to initial GLOBAL state
