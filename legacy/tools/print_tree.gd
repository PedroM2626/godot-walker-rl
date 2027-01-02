extends SceneTree

func _init():
	var fbx_scene = load("res://models/WalkerRagdoll.fbx")
	var fbx = fbx_scene.instantiate()
	_print_node(fbx, "")
	quit()

func _print_node(node: Node, indent: String):
	print(indent + node.name)
	for child in node.get_children():
		_print_node(child, indent + "  ")
