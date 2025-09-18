# onnx_to_rknn_fp16_seq128.py
from rknn.api import RKNN
import numpy as np
import os

ONNX_MODEL = 'onnx_model_Llama-3___2-3B-Instruct/model.onnx'
RKNN_MODEL = 'llama3.2_3b_instruct_seq128_fp16.rknn'
TARGET_PLATFORM = 'rk3588'

# ONNX input names
INPUTS = ['input_ids', 'attention_mask', 'position_ids']
# Fix shape: batch=1, seq_len=128
INPUT_SIZE_LIST = [[1, 128], [1, 128], [1, 128]]

def make_dummy_input(shape):
    # Generate dummy token IDs (int32)
    return np.random.randint(0, 1000, size=shape, dtype=np.int32)

def main():
    if not os.path.exists(ONNX_MODEL):
        raise FileNotFoundError(f"ONNX model not found: {ONNX_MODEL}")

    rknn = RKNN(verbose=True)

    print('--> Configuring RKNN')
    rknn.config(
        target_platform=TARGET_PLATFORM,
        optimization_level=3
    )
    print('done')

    print('--> Loading ONNX')
    ret = rknn.load_onnx(
        model=ONNX_MODEL,
        inputs=INPUTS,
        input_size_list=INPUT_SIZE_LIST
    )
    if ret != 0:
        print('Load failed')
        return
    print('done')

    print('--> Building RKNN (FP16)')
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        print('Build failed')
        return
    print('done')

    print('--> Exporting RKNN')
    rknn.export_rknn(RKNN_MODEL)
    print(f'Exported: {RKNN_MODEL}')

    print('--> Runtime simulator test')
    ret = rknn.init_runtime()
    if ret != 0:
        print('Runtime init failed')
        return

    # Dummy inference
    inputs = [make_dummy_input(s) for s in INPUT_SIZE_LIST]
    outputs = rknn.inference(inputs)
    print('Output count:', len(outputs))
    print('Output[0] shape:', np.array(outputs[0]).shape)

    rknn.release()
    print('All done.')

if __name__ == '__main__':
    main()
