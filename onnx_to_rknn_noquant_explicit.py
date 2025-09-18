from rknn.api import RKNN

# Create RKNN object
rknn = RKNN(verbose=True)

# Minimal config - just target platform
print('--> Config model')
rknn.config(target_platform='rk3588')

# Load ONNX model with all inputs specified
print('--> Loading model')
inputs = ['input_ids', 'attention_mask', 'position_ids']
input_size_list = [
    [1, 128],  # Shorter sequence for testing
    [1, 128], 
    [1, 128]
]

ret = rknn.load_onnx(
    model='onnx_model_Llama-3___2-1B-Instruct/model.onnx',
    inputs=inputs,
    input_size_list=input_size_list
)

if ret != 0:
    print('Load model failed!')
    exit(ret)

print('Model loaded successfully!')

# Build model for NPU
print('--> Building model')
ret = rknn.build(do_quantization=False)
if ret != 0:
    print('Build model failed!')
    exit(ret)

# Export RKNN model
print('--> Export rknn model')
ret = rknn.export_rknn('llama3.2-1b-instruct.rknn')
if ret != 0:
    print('Export rknn model failed!')
    exit(ret)

# Release
rknn.release()
print('Conversion completed successfully!')

# To run it on RK3588, you need:
# 1. RKNN Runtime Library
# The RK3588 device needs the RKNN runtime installed. This is usually:

# Pre-installed on official Rockchip firmware/images
# Or install via: pip install rknn-runtime (on the RK3588 device)

