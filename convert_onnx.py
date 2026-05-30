"""
Convert an ML-Agents ONNX model to the Godot RL Agents ONNX format.

ML-Agents format:
  Input:  obs_0  [batch, obs_size]
  Output: continuous_actions [batch, action_size]
          deterministic_continuous_actions [batch, action_size]
          version_number [1]
          memory_size [1]
          continuous_action_output_shape [1]

Godot RL Agents format:
  Input:  obs       [batch, obs_size]
          state_ins [batch]
  Output: output     [batch, action_size]
          state_outs [batch]
"""
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np
import argparse
import os
import copy


def fix_clip_nodes(graph):
    """
    Fix Clip nodes from attribute-based (opset <=5) to input-based (opset >=11).
    Old format uses 'min'/'max' attributes; new format uses 2nd/3rd inputs.
    """
    nodes_to_remove = []
    nodes_to_add = []
    
    for node in graph.node:
        if node.op_type == "Clip":
            has_attr = any(attr.name in ("min", "max") for attr in node.attribute)
            if has_attr:
                min_val = -3.402823e+38
                max_val = 3.402823e+38
                
                for attr in node.attribute:
                    if attr.name == "min":
                        min_val = attr.f
                    elif attr.name == "max":
                        max_val = attr.f
                
                # Create constant tensors for min and max
                min_name = node.name + "_min_const"
                max_name = node.name + "_max_const"
                
                min_init = numpy_helper.from_array(
                    np.array([min_val], dtype=np.float32), name=min_name
                )
                max_init = numpy_helper.from_array(
                    np.array([max_val], dtype=np.float32), name=max_name
                )
                graph.initializer.append(min_init)
                graph.initializer.append(max_init)
                
                # Create new Clip node with inputs instead of attributes
                new_node = helper.make_node(
                    "Clip",
                    inputs=[node.input[0], min_name, max_name],
                    outputs=list(node.output),
                    name=node.name
                )
                
                nodes_to_remove.append(node)
                nodes_to_add.append(new_node)
    
    for old_node, new_node in zip(nodes_to_remove, nodes_to_add):
        # Insert the replacement at the same position to maintain topological order
        idx = list(graph.node).index(old_node)
        graph.node.remove(old_node)
        graph.node.insert(idx, new_node)
    
    return len(nodes_to_remove)


def convert_mlagents_to_godot_rl(input_path: str, output_path: str) -> None:
    """
    Wraps an ML-Agents ONNX model so that Godot RL Agents can load it.
    
    Strategy: We rename input/output nodes and add the missing state_ins / state_outs
    tensor as a pass-through constant so the Godot C# ONNXInference class is happy.
    """
    model = onnx.load(input_path)
    graph = model.graph

    # -- Fix Clip nodes (opset compatibility) --
    n_fixed = fix_clip_nodes(graph)
    if n_fixed > 0:
        print(f"Fixed {n_fixed} Clip node(s) from attribute-based to input-based format")

    # -- Collect info about original graph --
    orig_input_name = graph.input[0].name  # "obs_0"
    orig_input_shape = [
        d.dim_value if d.dim_value else d.dim_param
        for d in graph.input[0].type.tensor_type.shape.dim
    ]
    obs_size = orig_input_shape[1]

    # Find the deterministic_continuous_actions output (or continuous_actions)
    action_output_name = None
    action_size = None
    for o in graph.output:
        if o.name == "deterministic_continuous_actions":
            action_output_name = o.name
            action_size = [
                d.dim_value if d.dim_value else d.dim_param
                for d in o.type.tensor_type.shape.dim
            ][1]
            break
    if action_output_name is None:
        for o in graph.output:
            if o.name == "continuous_actions":
                action_output_name = o.name
                action_size = [
                    d.dim_value if d.dim_value else d.dim_param
                    for d in o.type.tensor_type.shape.dim
                ][1]
                break

    if action_output_name is None:
        raise ValueError("Could not find action output in model")

    print(f"Original model: input={orig_input_name} shape={orig_input_shape}, "
          f"output={action_output_name} action_size={action_size}")

    # -- Rename obs_0 -> obs in the entire graph --
    for node in graph.node:
        for i, inp in enumerate(node.input):
            if inp == orig_input_name:
                node.input[i] = "obs"
        for i, out in enumerate(node.output):
            if out == action_output_name:
                node.output[i] = "output"

    # Rename the graph input
    graph.input[0].name = "obs"

    # -- Add state_ins input --
    state_ins_input = helper.make_tensor_value_info(
        "state_ins", TensorProto.FLOAT, [1]
    )
    graph.input.append(state_ins_input)

    # -- Build new outputs --
    # output tensor (renamed from the action output)
    output_info = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, action_size]
    )

    # state_outs: a constant zero tensor
    state_outs_const = numpy_helper.from_array(
        np.array([0.0], dtype=np.float32), name="state_outs_const"
    )
    graph.initializer.append(state_outs_const)

    # Identity node to produce state_outs from the constant
    identity_node = helper.make_node(
        "Identity",
        inputs=["state_outs_const"],
        outputs=["state_outs"],
        name="state_outs_identity"
    )
    graph.node.append(identity_node)

    state_outs_info = helper.make_tensor_value_info(
        "state_outs", TensorProto.FLOAT, [1]
    )

    # Clear old outputs and set new ones
    while len(graph.output) > 0:
        graph.output.pop()
    graph.output.append(output_info)
    graph.output.append(state_outs_info)

    # Ensure opset >= 11 for the new Clip format
    model.opset_import[0].version = max(model.opset_import[0].version, 11)

    # Validate and save
    try:
        onnx.checker.check_model(model)
        print("Model validation passed")
    except onnx.checker.ValidationError as e:
        print(f"Warning: Model validation issue (may still work): {e}")

    onnx.save(model, output_path)
    print(f"Converted model saved to: {output_path}")
    print(f"  Input 'obs': [batch, {obs_size}]")
    print(f"  Input 'state_ins': [1]")
    print(f"  Output 'output': [batch, {action_size}]")
    print(f"  Output 'state_outs': [1]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert ML-Agents ONNX to Godot RL format"
    )
    parser.add_argument(
        "--input",
        default="../ml-humanoid-unity/Assets/MLAgentsExamples/TrainedModel/walker-agent.onnx",
        help="Path to input ML-Agents ONNX model"
    )
    parser.add_argument(
        "--output",
        default="./models/walker-agent-godot.onnx",
        help="Path to output Godot RL ONNX model"
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    convert_mlagents_to_godot_rl(args.input, args.output)
