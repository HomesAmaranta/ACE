#!/bin/bash
set -e

# === 配置 ===
dataset=${1:?"Usage: $0 <dataset>"}
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "根目录为：${PROJECT_ROOT}"

# === 显式预定义所有阶段区间（硬编码，安全可靠）===
declare -a stages=(
    # "0.6 0.7"
    # "0.7 0.8"
    "0.8 0.9"
    "0.9 1.0"
)

# === 对每个阶段执行完整流程 ===
for stage in "${stages[@]}"; do
    read start end <<< "$stage"
    suffix="${end}_dual"

    echo "========== Processing stage: ${start} -> ${end} =========="

    # Step 1: RQ-VAE dual finetune

    # Step 2: Generate dual embeddings
    if [ "$start" != "0.7" ] && [ "$start" != "0.6" ]; then
        cd "$PROJECT_ROOT/rqvae"
        bash p_finetune_book_dual.sh "$dataset" "$start" "$end" "$suffix"
    fi
    cd "$PROJECT_ROOT/rqvae"
    bash generate_dual.sh "$dataset" "$start" "$end"

    # Step 3: Main model finetune
    cd "$PROJECT_ROOT/model"
    bash finetune.sh "$dataset" "$start" "$end" "_dual"

    echo "========== Stage ${start}-${end} completed =========="
done

echo "✅ All stages finished successfully."