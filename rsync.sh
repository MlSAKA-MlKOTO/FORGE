# rsync -avz -e 'ssh -p 5035' /data/qingczhang/molecule/SME/ ext@61.152.134.130:/workspace/ext/qingczhang/SME \
#   --exclude='__pycache__/' \
#   --exclude='.vscode/' \
#   --exclude='sme_data/' \
#   --exclude='models/' \
#   --exclude='fragment_decoupling_analysis/models_chemberta/' \
#   --exclude='fragment_decoupling_analysis/data/' \
#   --exclude='fragment_decoupling_analysis/exp/' \
#   --exclude='fragment_decoupling_analysis/figures/' \
#   --exclude='deprecated/' \
#   --exclude='*/deprecated/' \
#   --exclude='analysis/' \
#   --exclude='chembl_36/' \
#   --exclude='_genmol/' \
#   --exclude='_mol-opt/' \
#   --exclude='*/__pycache__/' \
#   --exclude='*/.claude/' \
#   --exclude='*/wandb/' \
#   --exclude='Prompt-MolOpt/' \
#   --exclude='mymcts/' \
#   --exclude='paperwork/' \
#   --exclude='repos/' \
#   --exclude='property_prediction/' \
#   --exclude='cache' \
#   --exclude='*.out' \
#   --exclude='*.pkl' \
#   --exclude='*.csv' \
#   --exclude='paperwork2/' \
#   --exclude='ReaSyn/' \
#   --exclude='.git/'


# rsync -avz \
#   -e 'ssh -p 5035' \
#     --exclude='*/checkpoint-*/' \
#   --include='models/' \
#   --include='models/qwen/' \
#   --include='models/qwen/qwen/***' \
#   --include='models/qwen/qwenatom/***' \
#   --include='models/qwen/qwenatom+stage1_final_train/***' \
#   --include='models/qwen/qwenatom+stage1_final_train+stage2_clean_train/***' \
#   --include='models/qwen/qwenatom+stage1_final_train+stage2_clean_train+stage2_sme_multiturn_train/***' \
#   --include='sme_data/' \
#   --include='sme_data/leakage_free_v5/***' \
#   --include='sme_data/single_opt_test.json' \
#   --include='sme_data/single_opt_test2.json' \
#   --include='sme_data/single_opt_test3.json' \
#   --include='repos/' \
#   --include='repos/Prompt-MolOpt/***' \
#   --exclude='*' \
#   /data/qingczhang/molecule/SME/ \
#   ext@61.152.134.130:/workspace/ext/qingczhang/SME/
rsync -avz \
  -e 'ssh -p 5035' \
    /data/qingczhang/molecule/SME/sme_data/leakage_free_v4/stage1_final_train.json \
    ext@61.152.134.130:/workspace/ext/qingczhang/SME/sme_data/