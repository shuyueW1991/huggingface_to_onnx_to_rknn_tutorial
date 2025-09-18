from optimum.onnxruntime import ORTModelForCausalLM
from transformers import AutoTokenizer

# 1. Path to your exported ONNX folder
onnx_model_path = "onnx_model_Llama-3___2-1B-Instruct"  # Change this!
onnx_model_path = "onnx_model_Llama-3___2-3B-Instruct"  # Change this!

# 2. Load the model and tokenizer
# The `export=False` tells it we are loading a pre-exported model, not exporting a new one.
print("Loading model and tokenizer...")
model = ORTModelForCausalLM.from_pretrained(onnx_model_path, export=False)
tokenizer = AutoTokenizer.from_pretrained(onnx_model_path)

# 3. Create a test prompt
prompt = "What is the capital of France? ### Answer:"
inputs = tokenizer(prompt, return_tensors="pt")

# 4. Run inference
print("Generating response...")
outputs = model.generate(**inputs, max_new_tokens=20, use_cache=False)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)

# 5. Print the results
print("\n--- Prompt ---")
print(prompt)
print("\n--- Full Response ---")
print(response)