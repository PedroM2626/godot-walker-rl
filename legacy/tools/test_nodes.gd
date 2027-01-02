extends SceneTree

func _init():
	var fbx_scene = load("res://models/WalkerRagdoll.fbx")
	var fbx = fbx_scene.instantiate()
	var f = FileAccess.open("res://fbx_nodes.txt", FileAccess.WRITE)
	_print_node(fbx, "", f)
	f.close()
	quit()

func _print_node(n: Node, ind: String, f: FileAccess):
	f.store_string(ind + n.name + " (" + n.get_class() + ")\n")
	for c in n.get_children():
		_print_node(c, ind + "  ", f)
