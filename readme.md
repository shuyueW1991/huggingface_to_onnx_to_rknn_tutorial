# how to make a repo from hugginface to a rknn
so that it runs on rk3588?

Do this ---

# pull the repo
- safetensor_downloader.py （download)
- test-safetensors_simple.py (simple test)

# export onnx model
pip install optimum[exporters]


optimum-cli export onnx \
    --model <model_name_or_path> \
    --task <task_name> \
    ./onnx_model/


optimum-cli export onnx \
    --model Llama-3___2-3B-Instruct \
    --task text-generation \
    ./onnx_model_Llama-3___2-3B-Instruct/

optimum-cli export onnx \
    --model Llama-3___2-1B-Instruct \
    --task text-generation \
    ./onnx_model_Llama-3___2-1B-Instruct/

you may have  'onnx_model_Llama-3___2-1B-Instruct/model.onnx'


# convert to rknn
pip install rknn-toolkit2
- onnx_inspector.py
the output from `onnx_inspector.py` is vital for the formation of onnx_to_rknn_*.py shit.

form the conversion scripts, e.g.
- onnx_to_rknn_fp16_seq128.py
- onnx_to_rknn_noquant_explicit.py
where the intention can be infered from the scripts' filenames.

