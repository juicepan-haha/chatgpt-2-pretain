# 中文 GPT-2 从头预训练实验（ModelScope + AMD MI300X 192G）

本仓库用于完整体验**从头预训练（Pre-training from Scratch）中文 GPT-2** 的全流程：

1. 从 ModelScope 下载中文纯文本数据集
2. 从头训练中文 Byte-Level BPE 分词器（32k 词表）
3. 文本分词与定长打包（Packing）
4. 随机初始化 GPT-2（支持 `tiny` / `small` / `medium` / `large`）并启用 **BF16** 预训练
5. 计算验证集困惑度（Perplexity）并进行中文续写测试

---

## 目录结构

```text
gpt2-zh-pretrain/
├── requirements.txt        # 依赖（不重装 torch，保留镜像预装的 PyTorch）
├── scripts/
│   ├── run_mi300x.sh       # AMD MI300X 192G 一键运行脚本
│   └── run_a10_24g.sh      # NVIDIA A10 24G 一键运行脚本
└── src/
    ├── download_data.py    # ModelScope 数据集下载
    ├── train_tokenizer.py  # 中文 BPE 分词器训练
    ├── pretrain.py         # GPT-2 随机初始化与从头预训练
    ├── generate.py         # 批量续写推理脚本
    ├── test_model.py       # 交互式流式续写 + 困惑度(PPL)基准测试脚本
    └── bench_gpu.py        # 硬件规格查询与 GPU 算力/带宽实测脚本
```

---

## 在 ModelScope MI300X Notebook 上运行

### 1. 拉取代码并安装依赖

```bash
git clone https://github.com/juicepan-haha/chatgpt-2-pretain.git
cd chatgpt-2-pretain
pip install -r requirements.txt
```

> 注意：ModelScope 的 MI300X 镜像已预装 PyTorch-ROCm，请勿额外 `pip install torch` 覆盖。

### 2. 一键运行（默认使用中文维基百科 `AI-ModelScope/wikipedia-cn-20230720-filtered`）

* **AMD MI300X 192GB**：
  ```bash
  bash scripts/run_mi300x.sh
  ```
* **NVIDIA A10 24GB**（`batch_size=8` + `grad_accum=8`，等效总 batch=64，原生 BF16）：
  ```bash
  bash scripts/run_a10_24g.sh
  # 如果想在 A10 24G 上跑 GPT-2 Medium (335M)，开启梯度检查点即可：
  MODEL_SIZE=medium BATCH_SIZE=4 GRAD_ACCUM=16 GRAD_CKPT=1 bash scripts/run_a10_24g.sh
  ```

### 3. 或分步执行（推荐，方便观察每一步输出）

#### 第一步：下载中文维基百科数据集（约 524MB，25.4 万条）
```bash
python src/download_data.py \
  --dataset_id AI-ModelScope/wikipedia-cn-20230720-filtered \
  --mode snapshot \
  --allow_patterns "*.json*" \
  --local_dir ./data/raw
```

#### 第二步：从头训练中文 BPE 分词器
```bash
python src/train_tokenizer.py \
  --data_format json \
  --data_files "./data/raw/*.json*" \
  --text_col completion \
  --vocab_size 32000 \
  --output_dir ./outputs/tokenizer
```

#### 第三步：从头预训练 GPT-2
```bash
python src/pretrain.py \
  --data_format json \
  --data_files "./data/raw/*.json*" \
  --text_col completion \
  --tokenizer_dir ./outputs/tokenizer \
  --model_size small \
  --block_size 1024 \
  --batch_size 64 \
  --num_train_epochs 2 \
  --learning_rate 6e-4 \
  --output_dir ./outputs/gpt2_zh_small
```

> MI300X 192G 显存下，也可以直接尝试 `--model_size medium`（335M）或 `--model_size large`（750M）。

#### 第四步：测试生成效果（交互式流式输出 + PPL 检验）
```bash
# 自动定位最新训练好的模型，先跑 5 道中文百科测试 + PPL 对比，随后进入交互模式
python src/test_model.py

# 也可手动指定任意 checkpoint 对比
python src/test_model.py --model_dir ./outputs/gpt2_zh_medium/checkpoints/checkpoint-1000
```
