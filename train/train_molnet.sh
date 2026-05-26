#!/bin/bash
# Train on MoleculeNet datasets with validation

MODEL_PATH="/data/qingczhang/molecule/SME/models/qwen/qwenatom+stage1_final_train"
DATA_DIR="/data/qingczhang/molecule/SME/sme_data/property_prediction"

# Example 1: Single dataset (BBBP)
# python train_molnet.py \
#     --model_path $MODEL_PATH \
#     --train_files molnet_bbbp_train_frag.json,\
#     --valid_files molnet_bbbp_valid_frag.json,\
#     --data_dir $DATA_DIR \
#     --output_dir output/molnet_bbbp \
#     --wandb_name molnet_bbbp \
#     --num_train_epochs 5 \
#     --per_device_train_batch_size 4 \
#     --gradient_accumulation_steps 4 \
#     --learning_rate 2e-5 \
#     --eval_steps 200 \
#     --save_steps 200

# Example 2: Multiple datasets (siders)
CUDA_VISIBLE_DEVICES=3 python train_molnet.py \
    --model_path $MODEL_PATH \
    --train_files 'molnet_sider_hepatobiliary_disorders_train_frag.json,molnet_sider_metabolism_and_nutrition_disorders_train_frag.json,molnet_sider_product_issues_train_frag.json,molnet_sider_eye_disorders_train_frag.json,molnet_sider_investigations_train_frag.json,molnet_sider_musculoskeletal_and_connective_tissue_disorders_train_frag.json,molnet_sider_gastrointestinal_disorders_train_frag.json,molnet_sider_social_circumstances_train_frag.json,molnet_sider_immune_system_disorders_train_frag.json,molnet_sider_reproductive_system_and_breast_disorders_train_frag.json,molnet_sider_neoplasms_benign_malignant_and_unspecified_incl_cysts__train_frag.json,molnet_sider_general_disorders_and_administration_site_conditions_train_frag.json,molnet_sider_endocrine_disorders_train_frag.json,molnet_sider_surgical_and_medical_procedures_train_frag.json,molnet_sider_vascular_disorders_train_frag.json,molnet_sider_blood_and_lymphatic_system_disorders_train_frag.json,molnet_sider_skin_and_subcutaneous_tissue_disorders_train_frag.json,molnet_sider_congenital_familial_and_genetic_disorders_train_frag.json,molnet_sider_infections_and_infestations_train_frag.json,molnet_sider_respiratory_thoracic_and_mediastinal_disorders_train_frag.json,molnet_sider_psychiatric_disorders_train_frag.json,molnet_sider_renal_and_urinary_disorders_train_frag.json,molnet_sider_pregnancy_puerperium_and_perinatal_conditions_train_frag.json,molnet_sider_ear_and_labyrinth_disorders_train_frag.json,molnet_sider_cardiac_disorders_train_frag.json,molnet_sider_nervous_system_disorders_train_frag.json,molnet_sider_injury_poisoning_and_procedural_complications_train_frag.json' \
    --data_dir $DATA_DIR \
    --output_dir /data/qingczhang/molecule/SME/models/qwen/molnet/qwenatom+stage1_final_train+siderfrag \
    --num_train_epochs 3 \
    --bf16 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 1 \
    --learning_rate 2e-5 \
    --save_strategy steps \
    --save_steps 5000 \
    --save_total_limit 20 \

# CUDA_VISIBLE_DEVICES=1 python train_molnet.py \
#     --model_path $MODEL_PATH \
#     --train_files 'molnet_tox21_nr-ar_train_frag.json,molnet_tox21_nr-ar-lbd_train_frag.json,molnet_tox21_nr-ahr_train_frag.json,molnet_tox21_nr-aromatase_train_frag.json,molnet_tox21_nr-er_train_frag.json,molnet_tox21_nr-er-lbd_train_frag.json,molnet_tox21_nr-ppar-gamma_train_frag.json,molnet_tox21_sr-are_train_frag.json,molnet_tox21_sr-atad5_train_frag.json,molnet_tox21_sr-hse_train_frag.json,molnet_tox21_sr-mmp_train_frag.json,molnet_tox21_sr-p53_train_frag.json' \
#     --data_dir $DATA_DIR \
#     --output_dir /data/qingczhang/molecule/SME/models/qwen/molnet/qwenatom+stage1_final_train+toxfrag \
#     --num_train_epochs 3 \
#     --bf16 \
#     --per_device_train_batch_size 2 \
#     --gradient_accumulation_steps 1 \
#     --learning_rate 2e-5 \
#     --save_steps 5000 \
#     --save_total_limit 20 \
# Example 3: All classification tasks
# python train_molnet.py \
#     --model_path $MODEL_PATH \
#     --train_files "molnet_bbbp_train_frag.json,molnet_hiv_train_frag.json,molnet_bace_train_frag.json,molnet_clintox_ct_tox_train_frag.json" \
#     --valid_files "molnet_bbbp_valid_frag.json,molnet_hiv_valid_frag.json,molnet_bace_valid_frag.json,molnet_clintox_ct_tox_valid_frag.json" \
#     --data_dir $DATA_DIR \
#     --output_dir output/molnet_all_cls \
#     --wandb_name molnet_all_cls \
#     --num_train_epochs 3 \
#     --per_device_train_batch_size 4 \
#     --gradient_accumulation_steps 8 \
#     --learning_rate 2e-5
