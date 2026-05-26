#!/bin/bash
#SBATCH --job-name=vllm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
# export LD_LIBRARY_PATH=~/.conda/envs/sme/lib:$LD_LIBRARY_PATH
# HF_ENDPOINT=https://hf-mirror.com \
#     vllm serve Qwen/Qwen3-30B-A3B-GPTQ-Int4  \
#     --tensor-parallel-size 1  \
#     --max-model-len 2048  \
#     --max-num-seqs 1024 \


# CUDA_VISIBLE_DEVICES=2 HF_ENDPOINT=https://hf-mirror.com \
#     vllm serve openai/gpt-oss-20b  \
#     --tensor-parallel-size 1  \
#     --max-model-len 6144  \
#     --max-num-seqs 512 \
#     --data-parallel-size 1

CUDA_VISIBLE_DEVICES=0 HF_ENDPOINT=https://hf-mirror.com \
vllm serve /models/hf-exact/unsloth_gemma-4-26B-A4B-it-GGUF/main/gemma-4-26B-A4B-it-UD-Q6_K_XL.gguf
# HF_ENDPOINT=https://hf-mirror.com \
#     vllm serve ~/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee/  \
#     --tensor-parallel-size 1  \
#     --max-model-len 2048  \
#     --max-num-seqs 512 \
#      --data-parallel-size 2 --data-parallel-rank 1 --port 8001

# CUDA_VISIBLE_DEVICES=1 HF_ENDPOINT=https://hf-mirror.com \
#     vllm serve Qwen/Qwen3-14B-FP8  \
#     --tensor-parallel-size 1  \
#     --max-model-len 6144  \
#     --max-num-seqs 128 \

# CUDA_VISIBLE_DEVICES=1 HF_ENDPOINT=https://hf-mirror.com \
#     vllm serve ./models/qwen/pmo_pretrain/  \
#     --tensor-parallel-size 1  \
#     --port 8001 \
#     --max-model-len 2048  \
#     --max-num-seqs 2048 \