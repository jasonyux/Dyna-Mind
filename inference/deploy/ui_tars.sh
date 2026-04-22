set -x

N_GPUS=2
model_path=ByteDance-Seed/UI-TARS-1.5-7B
model_id=UI-TARS-1.5-7B

# VLLM_USE_V1=0 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_MARLIN_USE_ATOMIC_ADD=1 python -m vllm.entrypoints.openai.api_server \
python -m vllm.entrypoints.openai.api_server \
--host 0.0.0.0 \
--port 12900 \
--max-model-len 16384 \
--max-seq-len-to-capture 16384 \
--enable-chunked-prefill \
--enable-prefix-caching \
--trust-remote-code \
--tensor-parallel-size $N_GPUS \
--gpu-memory-utilization 0.95 \
--served-model-name $model_id \
--model $model_path