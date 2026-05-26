# property=ESOL
# mnt="/mnt/user"

# mol1b_inst="${mnt}/model/all_trainstage1"
model="yerevann/chemlactica-125m"
# datas=('BBBP_train' 'ESOL_train' 'lipop_train' 'hERG_train')
# datas=('train_all_multi_turn_no_frag')
# datas=('pmo_pretrain_lactica_5sim_nomod_alltrain' 'pmo_pretrain_lactica_5sim_nomod' 'pmo_pretrain_lactica_5sim')
datas=('pmo_pretrain_lactica_5sim_backup')
# mol1b_inst="/home/user/containers/user/sme_trai/stage1_BBBP"
# data_path="${mnt}/processed_molgraph/data/train_${data}.json"
# output_dir="/home/user/workspace/Prompt-MolOpt/sme_opt_utils/output/${property}_single_opt_no_chain"
# output_dir="/home/user/workspace/Prompt-MolOpt/sme_opt_utils/output/stage1_QED"

for data in "${datas[@]}"
do
    echo "Processing ${data}"
    data_path="../sme_data/${data}.json"
    output_dir="../models/lactica/${data}randominit"
    CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node 1 --master_port 12312\
        train_opt.py \
        --bf16 False \
        --model_path $model \
        --tokenizer_path $model \
        --output_dir $output_dir \
        --data_path $data_path \
        --num_train_epochs 3 \
        --per_device_train_batch_size 24 \
        --per_device_eval_batch_size 1 \
        --gradient_accumulation_steps 1 \
        --save_steps 2000 \
        --save_total_limit 2 \
        --learning_rate 2e-4 \
        --weight_decay 0.01 \
        --warmup_ratio 0.03 \
        --lr_scheduler_type "cosine" \
        --logging_steps 1 \
        --tf32 True \
        --deepspeed "ds_config.json"\
        # --data_path "/home/user/workspace/Prompt-MolOpt/sme_opt_utils/data/stage1/${property}_train.json"
done

# output_dir="${mnt}/model/subchange"
# data_path="/home/user/workspace/sme_opt_utils/data/subchange_data.json"
# torchrun --nproc_per_node 1\
#         train_transformer.py \
#         --bf16 True \
#         --model_path $mol1b_inst \
#         --tokenizer_path $mol1b_inst \
#         --output_dir $output_dir \
#         --data_path $data_path \
#         --num_train_epochs 3 \
#         --per_device_train_batch_size 8 \
#         --per_device_eval_batch_size 1 \
#         --gradient_accumulation_steps 2 \
#         --evaluation_strategy "no" \
#         --save_steps 2000 \
#         --save_total_limit 2 \
#         --learning_rate 2e-5 \
#         --weight_decay 0.01 \
#         --warmup_ratio 0.03 \
#         --lr_scheduler_type "cosine" \
#         --logging_steps 1 \
#         --tf32 True \
#         --deepspeed "ds_config.json"