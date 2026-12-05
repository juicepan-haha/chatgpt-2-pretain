"""从头预训练中文 GPT-2（适配 AMD MI300X 192G / ROCm BF16）。"""

import argparse
import glob
import math
import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    GPT2Config,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
)

MODEL_PRESETS = {
    "tiny": {"n_embd": 384, "n_layer": 6, "n_head": 6},       # ~20M（极速验证流程）
    "small": {"n_embd": 768, "n_layer": 12, "n_head": 12},    # ~110M（标准 GPT-2 Small）
    "medium": {"n_embd": 1024, "n_layer": 24, "n_head": 16},  # ~335M（标准 GPT-2 Medium）
    "large": {"n_embd": 1280, "n_layer": 36, "n_head": 20},   # ~750M（标准 GPT-2 Large）
}


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain Chinese GPT-2 from scratch")
    # 数据与分词器
    parser.add_argument("--data_format", type=str, choices=["json", "parquet", "text"], default="json")
    parser.add_argument("--data_files", type=str, required=True, help="数据文件 glob 路径")
    parser.add_argument("--text_col", type=str, default="text", help="纯文本列名")
    parser.add_argument("--tokenizer_dir", type=str, default="./outputs/tokenizer", help="分词器目录")
    parser.add_argument("--max_samples", type=int, default=0, help="最多使用多少条文档（0 表示全量）")
    parser.add_argument("--min_chars", type=int, default=20, help="过滤短于该字符数的文本")
    parser.add_argument("--eval_ratio", type=float, default=0.02, help="验证集比例")
    parser.add_argument("--num_proc", type=int, default=8, help="数据预处理多进程数")

    # 模型结构
    parser.add_argument("--model_size", type=str, choices=list(MODEL_PRESETS.keys()), default="small")
    parser.add_argument("--block_size", type=int, default=1024, help="上下文窗口长度")

    # 训练超参（默认针对 MI300X 192G 优化）
    parser.add_argument("--output_dir", type=str, default="./outputs/gpt2_zh_small")
    parser.add_argument("--num_train_epochs", type=float, default=2.0)
    parser.add_argument("--batch_size", type=int, default=64, help="单卡 per_device_train_batch_size")
    parser.add_argument("--grad_accum", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--learning_rate", type=float, default=6e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--save_total_limit", type=int, default=5)
    parser.add_argument("--bf16", action="store_true", default=True, help="启用 BF16（MI300X / A10 强烈推荐）")
    parser.add_argument("--no_bf16", action="store_false", dest="bf16", help="关闭 BF16")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False,
                        help="开启梯度检查点以大幅降低显存占用（适合 24G 卡跑 medium 模型）")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="断点续训路径")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _is_modelscope_meta_json(path: str) -> bool:
    name = os.path.basename(path)
    if name in {"configuration.json", "dataset_infos.json", "dataset_info.json"} or name.endswith("_meta.json"):
        return True
    try:
        if os.path.getsize(path) < 10 * 1024:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                head = f.read(256).lstrip()
            if head.startswith('{"default"') or head.startswith("{'default'"):
                return True
    except OSError:
        pass
    return False


def main():
    args = parse_args()

    if torch.cuda.is_available():
        print(f"[Device] 检测到加速卡: {torch.cuda.get_device_name(0)} (count={torch.cuda.device_count()})")
    else:
        print("[Device] 未检测到 GPU，将在 CPU 上运行并自动关闭 bf16")
        args.bf16 = False

    # 1. 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_id = tokenizer.eos_token_id
    print(f"[Tokenizer] 词表大小: {len(tokenizer)}, 理论上随机初始化初始 Loss ≈ {math.log(len(tokenizer)):.2f}")

    # 2. 加载并切分数据
    matched = sorted(glob.glob(args.data_files, recursive=True))
    if args.data_format == "json":
        matched = [p for p in matched if not _is_modelscope_meta_json(p)]
    if not matched:
        raise FileNotFoundError(f"未找到匹配的数据文件: {args.data_files}")
    print(f"[Data] 匹配到 {len(matched)} 个语料文件，首文件: {matched[0]} ({os.path.getsize(matched[0]) / 1e6:.1f} MB)")

    raw_ds = load_dataset(args.data_format, data_files=matched, split="train")
    if args.text_col not in raw_ds.column_names:
        raise ValueError(f"列名 '{args.text_col}' 不存在，可用列: {raw_ds.column_names}")

    if args.max_samples > 0 and len(raw_ds) > args.max_samples:
        raw_ds = raw_ds.select(range(args.max_samples))

    raw_ds = raw_ds.filter(
        lambda x: isinstance(x[args.text_col], str) and len(x[args.text_col].strip()) >= args.min_chars,
        num_proc=args.num_proc,
    )
    split_ds = raw_ds.train_test_split(test_size=args.eval_ratio, seed=args.seed)
    train_raw, eval_raw = split_ds["train"], split_ds["test"]
    print(f"[Data] 过滤后训练文档: {len(train_raw)}, 验证文档: {len(eval_raw)}")

    # 3. 分词与定长打包 (Packing)
    def tokenize_fn(examples):
        out = tokenizer(examples[args.text_col], add_special_tokens=False)
        out["input_ids"] = [ids + [eos_id] for ids in out["input_ids"]]
        return {"input_ids": out["input_ids"]}

    tok_train = train_raw.map(
        tokenize_fn, batched=True, num_proc=args.num_proc, remove_columns=train_raw.column_names
    )
    tok_eval = eval_raw.map(
        tokenize_fn, batched=True, num_proc=args.num_proc, remove_columns=eval_raw.column_names
    )

    block_size = args.block_size

    def group_texts(examples):
        concatenated = sum(examples["input_ids"], [])
        total_len = (len(concatenated) // block_size) * block_size
        chunks = [concatenated[i : i + block_size] for i in range(0, total_len, block_size)]
        return {"input_ids": chunks, "labels": [c.copy() for c in chunks]}

    lm_train = tok_train.map(group_texts, batched=True, num_proc=args.num_proc)
    lm_eval = tok_eval.map(group_texts, batched=True, num_proc=args.num_proc)
    total_tokens_m = len(lm_train) * block_size / 1e6
    print(f"[Data] 打包完成: 训练块={len(lm_train)} (~{total_tokens_m:.1f}M tokens), 验证块={len(lm_eval)}")

    # 4. 随机初始化 GPT-2 模型
    preset = MODEL_PRESETS[args.model_size]
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=block_size,
        n_embd=preset["n_embd"],
        n_layer=preset["n_layer"],
        n_head=preset["n_head"],
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = GPT2LMHeadModel(config)
    print(f"[Model] GPT-2 {args.model_size} 随机初始化完成，总参数量: {model.num_parameters() / 1e6:.2f}M")

    # 5. 训练配置与启动（手动换算整数 warmup_steps，兼容 transformers v4 & v5）
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    world_size = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    steps_per_epoch = max(1, math.ceil(len(lm_train) / (args.batch_size * args.grad_accum * world_size)))
    total_steps = max(1, int(steps_per_epoch * args.num_train_epochs))
    warmup_steps = int(total_steps * args.warmup_ratio)
    print(f"[Train] 预计总步数: {total_steps}, Warmup 步数: {warmup_steps}")

    training_args = TrainingArguments(
        output_dir=ckpt_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        adam_beta1=0.9,
        adam_beta2=0.95,
        max_grad_norm=1.0,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        dataloader_num_workers=4,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=lm_train,
        eval_dataset=lm_eval,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # 6. 保存最终模型并评估困惑度
    final_dir = os.path.join(args.output_dir, "final_model")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    eval_metrics = trainer.evaluate()
    eval_loss = eval_metrics["eval_loss"]
    ppl = math.exp(eval_loss) if eval_loss < 20 else float("inf")
    print(f"[Eval] Final Eval Loss: {eval_loss:.4f} | Perplexity (PPL): {ppl:.2f}")
    print(f"[Done] 最终模型已保存至: {final_dir}")


if __name__ == "__main__":
    main()
