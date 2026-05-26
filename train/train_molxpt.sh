# property=ESOL


# model="../models/qwen/stage2_chembl_opt_train"
# model="stage1_final_train"
# model='stage1_final_train+stage15_chembl_pred_train'
# datas=('pmo_pretrain')
# datas=('train_stage2_endtoend')
# datas=('train_drd_qed_e2e' 'train_drd_qed_frag')
# datas=('stage1_final_train')
datas=('molnet_hiv_train_frag')


# mol1b_inst="/home/user/containers/user/sme_trai/stage1_BBBP"
# data_path="${mnt}/processed_molgraph/data/train_${data}.json"
# output_dir="/home/user/workspace/Prompt-MolOpt/sme_opt_utils/output/${property}_single_opt_no_chain"
# output_dir="/home/user/workspace/Prompt-MolOpt/sme_opt_utils/output/stage1_QED"


[ -z "${MLP_WORKER_0_HOST}" ] && MLP_WORKER_0_HOST=127.0.0.1 # master IP address
[ -z "${MLP_WORKER_0_PORT}" ] && MLP_WORKER_0_PORT=1234 # master port number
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


data_path="../sme_data/property_prediction/molnet_hiv_train_nofrag.json"
output_dir="../models/molxptmolnet_hiv_train_nofrag"
model_dir="/data/qingczhang/molecule/SME/models/molxpt"
CUDA_VISIBLE_DEVICES=2 torchrun ${DISTRIBUTED_ARGS} \
    train_molxpt.py \
    --wandb_offline True \
    --bf16 True \
    --model_path $model_dir \
    --tokenizer_path $model_dir \
    --output_dir $output_dir \
    --data_path $data_path \
    --num_train_epochs 1 \
    --per_device_train_batch_size 12 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --save_steps 2000 \
    --save_total_limit 2 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --deepspeed "ds_config.json" \
    --save_only_model True\
    # --data_path "/home/user/workspace/Prompt-MolOpt/sme_opt_utils/data/stage1/${property}_train.json"
