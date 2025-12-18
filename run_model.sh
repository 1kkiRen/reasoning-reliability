export MODEL_PATH="Qwen/Qwen2.5-Math-1.5B-Instruct"
export MODEL_NAME="Qwen/Qwen2.5-Math-1.5B-Instruct"
# export MODEL_PATH="Qwen/Qwen2.5-Math-7B-Instruct"
# export MODEL_NAME="Qwen/Qwen2.5-Math-7B-Instruct"

CUDA_VISIBLE_DEVICES=2,3 python -m vllm.entrypoints.openai.api_server --model $MODEL_PATH --tensor-parallel-size 1 --max_model_len 4096 --gpu_memory_utilization 0.97 --enforce-eager --served-model-name $MODEL_NAME --port 5042
