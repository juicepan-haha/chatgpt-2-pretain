#!/usr/bin/env bash
set -euo pipefail

# ======================== 配置区（NVIDIA A10 24GB 优化配置） ========================
DATASET_ID="${DATASET_ID:-AI-ModelScope/wikipedia-cn-20230720-filtered}"
DATA_FORMAT="${DATA_FORMAT:-json}"                                          # json / parquet / text
DATA_GLOB="${DATA_GLOB:-./data/raw/**/*.json*}"                             # 递归匹配语料文件（自动跳过 ModelScope 元信息 json）
TEXT_COL="${TEXT_COL:-completion}"                                          # wikipedia-cn-20230720-filtered 的文本列名为 completion
MODEL_SIZE="${MODEL_SIZE:-small}"            # 24G 推荐 small（若跑 medium 请开启 GRAD_CKPT=1）
BLOCK_SIZE="${BLOCK_SIZE:-1024}"             # 上下文长度
BATCH_SIZE="${BATCH_SIZE:-8}"                # A10 24G 安全单步 batch_size
GRAD_ACCUM="${GRAD_ACCUM:-8}"                # 梯度累积 8 步，等效总 batch=64 (65536 tokens/step)
GRAD_CKPT="${GRAD_CKPT:-0}"                  # 设为 1 开启 gradient_checkpointing（跑 medium 时建议开启）
# =================================================================================

echo ">>> [0/4] 检查 NVIDIA A10 24GB (CUDA) 环境"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| BF16 supported:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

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

EXTRA_ARGS=""
if [ "${GRAD_CKPT}" = "1" ]; then
  EXTRA_ARGS="--gradient_checkpointing"
fi

echo ">>> [3/4] 从头预训练 GPT-2 (${MODEL_SIZE}, batch=${BATCH_SIZE}x${GRAD_ACCUM})"
python src/pretrain.py \
  --data_format "${DATA_FORMAT}" \
  --data_files "${DATA_GLOB}" \
  --text_col "${TEXT_COL}" \
  --tokenizer_dir ./outputs/tokenizer \
  --num_proc 4 \
  --model_size "${MODEL_SIZE}" \
  --block_size "${BLOCK_SIZE}" \
  --batch_size "${BATCH_SIZE}" \
  --grad_accum "${GRAD_ACCUM}" \
  --num_train_epochs 2 \
  --learning_rate 6e-4 \
  --output_dir "./outputs/gpt2_zh_${MODEL_SIZE}_a10" \
  ${EXTRA_ARGS}

echo ">>> [4/4] 中文续写效果测试"
python src/generate.py \
  --model_dir "./outputs/gpt2_zh_${MODEL_SIZE}_a10/final_model"
