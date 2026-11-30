#!/bin/bash
#SBATCH --job-name=train_qwen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4         # 建议：12个任务同时跑，不要每个申请90核，按需分配即可
#SBATCH --gres=gpu:1         

# property=ESOL 
model="qwenatom"
# model="../models/qwen/stage2_chembl_opt_train"
# model="stage1_final_train"
# model='stage1_final_train+stage15_chembl_pred_train'
# datas=('stage2_final_shufflefrag_train')
# datas=('stage2_sme_multiturn_train')
# datas=('train_drd_qed_frag')
datas=('stage2_smeorigin_train')
# datas=('stage1_final_train')
# For stage1
# datas=('stage1_final_train')
# For stage2
# datas=('stage2_fianl_train')


[ -z "${MLP_WORKER_0_HOST}" ] && MLP_WORKER_0_HOST=127.0.0.1 # master IP address
[ -z "${MLP_WORKER_0_PORT}" ] && MLP_WORKER_0_PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()') # master port number
[ -z "${MLP_ROLE_INDEX}" ] && MLP_ROLE_INDEX=0 # current worker index
[ -z "${MLP_WORKER_NUM}" ] && MLP_WORKER_NUM=1 # t

MLP_WORKER_GPU_NUM=1
# Assume MLP_WORKER_NUM is always set to at least 1 now
if (( MLP_WORKER_NUM == 1 ))
then
  # Single node, single GPU or multiple GPUs on one node
  # master_port is only strictly needed for multi-node, but harmless for single-node multi-GPU
  DISTRIBUTED_ARGS="--nproc_per_node $MLP_WORKER_GPU_NUM \
                    --master_port $MLP_WORKER_0_PORT" # Master port is often good practice even for single node multi-GPU
else
  # Multi-node distributed training
  DISTRIBUTED_ARGS="--nproc_per_node $MLP_WORKER_GPU_NUM \
                    --nnodes $MLP_WORKER_NUM \
                    --node_rank $MLP_ROLE_INDEX \
                    --master_addr $MLP_WORKER_0_HOST \
                    --master_port $MLP_WORKER_0_PORT" # Add master_port for consistency and robustness
fi
echo "DISTRIBUTED_ARGS: ${DISTRIBUTED_ARGS}"

for data in "${datas[@]}"
do
    echo "Processing ${data}"
    data_path="../sme_data/${data}.json"
    output_dir="../models/qwen/${model}+${data}"
    model_dir="../models/qwen/${model}"
    CUDA_VISIBLE_DEVICES=2 \
    torchrun ${DISTRIBUTED_ARGS} \
        train_qwen.py \
        --wandb_offline True \
        --bf16 True \
        --model_path $model_dir \
        --tokenizer_path $model_dir \
        --output_dir $output_dir \
        --data_path $data_path \
        --num_train_epochs 3 \
        --per_device_train_batch_size 4\
        --per_device_eval_batch_size 1 \
        --gradient_accumulation_steps 1 \
        --save_strategy steps \
        --save_steps 5000 \
        --save_total_limit 20 \
        --learning_rate 2e-5 \
        --weight_decay 0.01 \
        --warmup_ratio 0.03 \
        --lr_scheduler_type "cosine" \
        --logging_steps 10 \
        --tf32 True \
        --save_only_model True\
        # --data_path "/home/user/workspace/Prompt-MolOpt/sme_opt_utils/data/stage1/${property}_train.json"
done