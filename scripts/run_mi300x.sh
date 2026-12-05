#!/usr/bin/env bash
set -euo pipefail

# ======================== 配置区（默认中文维基百科，可按需覆写） ========================
DATASET_ID="${DATASET_ID:-AI-ModelScope/wikipedia-cn-20230720-filtered}"
DATA_FORMAT="${DATA_FORMAT:-json}"                                          # json / parquet / text
DATA_GLOB="${DATA_GLOB:-./data/raw/**/*.json*}"                             # 递归匹配语料文件（自动跳过 ModelScope 元信息 json）
TEXT_COL="${TEXT_COL:-completion}"                                          # wikipedia-cn-20230720-filtered 的文本列名为 completion
MODEL_SIZE="${MODEL_SIZE:-small}"            # tiny / small / medium / large
BATCH_SIZE="${BATCH_SIZE:-64}"               # MI300X 192G 推荐 64~128
# =========================================================================

echo ">>> [0/4] 检查 AMD MI300X (ROCm) 环境"
command -v rocm-smi >/dev/null 2>&1 && rocm-smi --showproductname || true
python -c "import torch; print('CUDA/HIP available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo ">>> [1/4] 从 ModelScope 下载数据集 (${DATASET_ID})"
python src/download_data.py \
  --dataset_id "${DATASET_ID}" \
  --mode snapshot \
  --allow_patterns "*.json*" \
  --local_dir ./data/raw

echo ">>> [2/4] 从头训练中文 BPE 分词器 (32k)"
if [ -f "./outputs/tokenizer/tokenizer.json" ]; then
  echo "[Skip] 检测到已存在 ./outputs/tokenizer/tokenizer.json，跳过分词器训练"
else
  python src/train_tokenizer.py \
    --data_format "${DATA_FORMAT}" \
    --data_files "${DATA_GLOB}" \
    --text_col "${TEXT_COL}" \
    --max_samples 50000 \
    --vocab_size 32000 \
    --output_dir ./outputs/tokenizer
fi

echo ">>> [3/4] 从头预训练 GPT-2 (${MODEL_SIZE})"
python src/pretrain.py \
  --data_format "${DATA_FORMAT}" \
  --data_files "${DATA_GLOB}" \
  --text_col "${TEXT_COL}" \
  --tokenizer_dir ./outputs/tokenizer \
  --model_size "${MODEL_SIZE}" \
  --block_size 1024 \
  --batch_size "${BATCH_SIZE}" \
  --num_train_epochs 2 \
  --learning_rate 6e-4 \
  --output_dir "./outputs/gpt2_zh_${MODEL_SIZE}"

echo ">>> [4/4] 中文续写效果测试"
python src/generate.py \
  --model_dir "./outputs/gpt2_zh_${MODEL_SIZE}/final_model"
