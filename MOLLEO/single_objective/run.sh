#!/bin/bash

#SBATCH --job-name=pmo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
# --- 配置 ---
# 1. 定义所有需要运行的任务
tasks=("qed" "jnk3" "drd2" "gsk3b" "isomers_c9h10n2o2pf2cl" "perindopril_mpo" "sitagliptin_mpo" "ranolazine_mpo" "thiothixene_rediscovery" "mestranol_similarity" "albuterol_similarity" "amlodipine_mpo" "celecoxib_rediscovery" "deco_hop" "fexofenadine_mpo" "isomers_c7h8n2o2" "median1" "median2" "osimertinib_mpo" "scaffold_hop" "troglitazone_rediscovery" "zaleplon_mpo")

# 2. 新增：定义所有需要并行的 seed
seeds=(2 3)

# 3. 设置最大并行任务数
MAX_JOBS=4




# --- 执行 ---
# 使用 'parallel' 的组合功能来分发任务
# ::: "${tasks[@]}" 是第一个输入源，对应占位符 {1}
# ::: "${seeds[@]}" 是第二个输入源，对应占位符 {2}
# parallel 会自动创建这两个输入源的所有组合
for task in "${tasks[@]}"; do
    for seed in "${seeds[@]}"; do
        echo "$task $seed"
    done
done | xargs -n 2 -P "$MAX_JOBS" -I {} bash -c '
    # 这里 {} 会拿到 "task_name seed_value"
    # 我们用 set -- {} 把它们拆成 $1 和 $2
    set -- {}
    task_name="$1"
    seed_value="$2"
    output_dir="dsv4flash"
    
    echo "正在处理任务: $task_name, Seed: $seed_value"
    python run.py molleo --mol_lm GPT-4-qed --oracles "$task_name" --seed "$seed_value" --output_dir "$output_dir"
'

# 串行
# for task in "${tasks[@]}"; do
#     for seed in "${seeds[@]}"; do
#         echo "正在处理任务: $task, Seed: $seed"
#         python run.py molleo --mol_lm MolOpt --oracles "$task" --seed "$seed" #> "$output_dir/gpt4_${task}_seed${seed}_output.log" 2>&1
#     done
# done