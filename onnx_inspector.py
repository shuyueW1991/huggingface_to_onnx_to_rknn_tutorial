import onnx
import onnx.helper

# Load and inspect the ONNX model
# model_path = 'onnx_model_Llama-3___2-1B-Instruct/model.onnx'
model_path = 'onnx_model_Llama-3___2-3B-Instruct/model.onnx'
model = onnx.load(model_path)

print("Model inputs:")
for input_tensor in model.graph.input:
    print(f"  Name: {input_tensor.name}")
    print(f"  Type: {input_tensor.type}")
    if input_tensor.type.tensor_type.shape.dim:
        shape = []
        for dim in input_tensor.type.tensor_type.shape.dim:
            if dim.dim_value:
                shape.append(dim.dim_value)
            elif dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append("unknown")
        print(f"  Shape: {shape}")
    print()

print("Model outputs:")
for output_tensor in model.graph.output:
    print(f"  Name: {output_tensor.name}")
    print(f"  Type: {output_tensor.type}")
    if output_tensor.type.tensor_type.shape.dim:
        shape = []
        for dim in output_tensor.type.tensor_type.shape.dim:
            if dim.dim_value:
                shape.append(dim.dim_value)
            elif dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append("unknown")
        print(f"  Shape: {shape}")
    print()