extends SceneTree
func _init():
    var env = load("res://walker/walker_env.tscn").instantiate()
    var agent = env.find_child("WalkerAgent", true, false)
    print("Agent Found: ", agent != null)
    var root = env.find_child("WalkerRagdoll", true, false)
    root.build_ragdoll()
    agent._find_body_parts()
    agent._save_initial_state()
    agent.reset()
    
    var hips = agent.body_parts[0]
    print("Hips Y: ", hips.global_position.y)
    print("Is Done: ", agent.is_done())
    quit()
