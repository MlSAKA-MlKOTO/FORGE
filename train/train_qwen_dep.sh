# property=ESOL

model="Qwen/Qwen3-0.6B"
# model="../models/qwen/stage1_all_train"
# model="../models/qwen/stage1_final_train/checkpoint-500000"
# model="../models/qwen/stage2_chembl_opt_train"
# model="../models/qwen/stage2_chembl_opt_train"
# datas=('pmo_pretrain')
# datas=('train_stage2_endtoend')
# datas=('train_drd_qed_e2e' 'train_drd_qed_frag')
# datas=('stage1_all_train')
datas=('train_chemcot_frag')


[ -z "${MLP_WORKER_0_HOST}" ] && MLP_WORKER_0_HOST=127.0.0.1
[ -z "${MLP_WORKER_0_PORT}" ] && MLP_WORKER_0_PORT=29503
[ -z "${MLP_ROLE_INDEX}" ] && MLP_ROLE_INDEX=0
[ -z "${MLP_WORKER_NUM}" ] && MLP_WORKER_NUM=1

MLP_WORKER_GPU_NUM=1
if (( MLP_WORKER_NUM == 1 ))
then
  DISTRIBUTED_ARGS="--nproc_per_node $MLP_WORKER_GPU_NUM \
                    --master_port $MLP_WORKER_0_PORT"
else
  DISTRIBUTED_ARGS="--nproc_per_node $MLP_WORKER_GPU_NUM \
                    --nnodes $MLP_WORKER_NUM \
                    --node_rank $MLP_ROLE_INDEX \
                    --master_addr $MLP_WORKER_0_HOST \
                    --master_port $MLP_WORKER_0_PORT"
fi
echo "DISTRIBUTED_ARGS: ${DISTRIBUTED_ARGS}"

for data in "${datas[@]}"
do
    echo "Processing ${data}"
    data_path="../sme_data/${data}.json"
    output_dir="../models/qwen/qwen+${data}"
    CUDA_VISIBLE_DEVICES=0 FSDP_VERSION=2 torchrun ${DISTRIBUTED_ARGS} \
        train_qwen.py \
        --wandb_offline True \
        --bf16 True \
        --model_path $model \
        --tokenizer_path $model \
        --output_dir $output_dir \
        --data_path $data_path \
        --num_train_epochs 3 \
        --per_device_train_batch_size 3 \
        --per_device_eval_batch_size 4 \
        --gradient_accumulation_steps 4 \
        --save_steps 2000 \
        --save_total_limit 2 \
        --learning_rate 2e-5 \
        --weight_decay 0.01 \
        --warmup_ratio 0.03 \
        --lr_scheduler_type "cosine" \
        --logging_steps 1 \
        --tf32 True \
        --gradient_checkpointing False \
        --use_flash_attn True \
        --use_torch_compile True \
        --save_only_model True \
        # --fsdp "full_shard auto_wrap" \
        # --fsdp_config "fsdp_config.json" \
done