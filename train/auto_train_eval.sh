#!/bin/bash
# Automated per-task MoleculeNet fine-tuning + best-checkpoint evaluation.
#
# Usage:
#   bash auto_train_eval.sh <group_or_task> <gpu> [extra args ...]
#
# Examples:
#   bash auto_train_eval.sh sider 0
#   bash auto_train_eval.sh tox21 1
#   bash auto_train_eval.sh cls_simple 2
#   bash auto_train_eval.sh regression 3
#   bash auto_train_eval.sh bbbp 0                        # single task
#   bash auto_train_eval.sh sider 0 --num_train_epochs 20 --lr 1e-5

# set -euo pipefail

# SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# TARGET="${1:-sider}"
# GPU="${2:-0}"
# shift 2 || true

# # Known group names; anything else is treated as a task stem.
# GROUPS=(sider tox21 clintox cls_simple regression all)
# MODE_FLAG="--tasks"
# for g in "${GROUPS[@]}"; do
#     if [[ "$TARGET" == "$g" ]]; then
#         MODE_FLAG="--group"
#         break
#     fi
# done



# echo "Target:      $TARGET  (mode: $MODE_FLAG)"
# echo "GPU:         $GPU"
# echo "Extra args:  $*"

# python "$SCRIPT_DIR/auto_train_eval.py" \
#     $MODE_FLAG "$TARGET" \
#     --gpu "$GPU" \
#     "$@"

python auto_train_eval.py --group all --gpu 1 --variant frag --base_output ../models/qwen/stage1_final_train_molnet_auto_frag_icl

python auto_train_eval.py --group all --gpu 1 --variant nofrag --base_output ../models/qwen/stage1_final_train_molnet_auto_nofrag_icl

python auto_train_eval.py --group all --gpu 1 --variant nofrag --base_model ../models/qwen/qwenatom --base_output ../models/qwenatom_molnet_auto_nofrag_icl