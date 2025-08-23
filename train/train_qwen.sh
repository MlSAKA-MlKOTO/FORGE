# property=ESOL

mol1b_inst="/home/v-qingczhang/workspace/Qwen2.5-1.5B"
data='BBBP_single_opt'
# data_path=/home/v-qingczhang/workspace/Prompt-MolOpt/sme_opt_utils/data/stage1/QED_train.json
# mol1b_inst="/home/v-qingczhang/containers/v-qingczhang/sme_trai/ESOL_single_opt_no_chain"
# mol1b_inst="/home/v-qingczhang/containers/v-qingczhang/sme_trai/stage1_BBBP"
# data_path="/home/v-qingczhang/workspace/Prompt-MolOpt/sme_opt_utils/data/train_${data}.json"
# data_path="/home/v-qingczhang/workspace/Prompt-MolOpt/sme_opt_utils/data/stage1/${property}_train.json"
# output_dir="/home/v-qingczhang/workspace/Prompt-MolOpt/sme_opt_utils/output/${property}_single_opt_no_chain"
# output_dir="/home/v-qingczhang/containers/v-qingczhang/sme_trai/${data}_3"
output_dir="/home/v-qingczhang/workspace/Prompt-MolOpt/sme_opt_utils/output/stage1_QED_qewn"
torchrun --nproc_per_node 1 --master_addr localhost --node_rank 0 --master_port 12345 --nnodes 1 \
    train_qwen.py \
    --bf16 True \
    --model_path $mol1b_inst \
    --tokenizer_path $mol1b_inst \
    --output_dir $output_dir \
    --data_path $data_path \
    --num_train_epochs 1 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_steps 2000 \
    --save_total_limit 2 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --deepspeed "ds_config.json"
    # --data_path "/home/v-qingczhang/workspace/Prompt-MolOpt/sme_opt_utils/data/stage1/${property}_train.json" \