"""从头训练中文 Byte-Level BPE 分词器。"""

import argparse
import glob
import os
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Chinese Byte-Level BPE tokenizer from scratch")
    parser.add_argument("--data_format", type=str, choices=["json", "parquet", "text"], default="json",
                        help="数据文件格式：json(含jsonl) / parquet / text")
    parser.add_argument("--data_files", type=str, required=True, help="数据文件 glob 路径，如 './data/raw/*.jsonl'")
    parser.add_argument("--text_col", type=str, default="text", help="纯文本所在列名")
    parser.add_argument("--max_samples", type=int, default=50000, help="用于训练分词器的最大样本数（0 表示全量，5万条足够覆盖32k词表）")
    parser.add_argument("--vocab_size", type=int, default=32000, help="词表大小，中文推荐 32000")
    parser.add_argument("--min_frequency", type=int, default=3, help="最小词频")
    parser.add_argument("--output_dir", type=str, default="./outputs/tokenizer", help="分词器保存目录")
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
    matched = sorted(glob.glob(args.data_files, recursive=True))
    if args.data_format == "json":
        matched = [p for p in matched if not _is_modelscope_meta_json(p)]
    if not matched:
        raise FileNotFoundError(f"未找到匹配的数据文件: {args.data_files}")
    print(f"[Tokenizer] 匹配到 {len(matched)} 个语料文件，首文件: {matched[0]} ({os.path.getsize(matched[0]) / 1e6:.1f} MB)")

    ds = load_dataset(args.data_format, data_files=matched, split="train")
    if args.text_col not in ds.column_names:
        raise ValueError(f"列名 '{args.text_col}' 不存在，可用列: {ds.column_names}")

    if args.max_samples and args.max_samples > 0 and len(ds) > args.max_samples:
        ds = ds.select(range(args.max_samples))
    print(f"[Tokenizer] 使用 {len(ds)} 条文本训练 BPE 分词器 (vocab_size={args.vocab_size})")

    def batch_iterator(batch_size=2000):
        for i in range(0, len(ds), batch_size):
            batch = ds[i : i + batch_size][args.text_col]
            yield [t for t in batch if isinstance(t, str) and t.strip()]

    bpe = Tokenizer(models.BPE())
    # 先按标点切分，避免无空格中文长句产生千万级超长“词”导致训练分词器时 CPU 内存 OOM
    bpe.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Punctuation(),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    bpe.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=["<|endoftext|>", "<|pad|>"],
    )
    bpe.train_from_iterator(batch_iterator(), trainer=trainer)

    os.makedirs(args.output_dir, exist_ok=True)
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=bpe,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
    )
    hf_tokenizer.save_pretrained(args.output_dir)

    sample = "人工智能技术正在快速发展，大语言模型深刻改变了信息处理方式。"
    ids = hf_tokenizer.encode(sample)
    print(f"[Done] 分词器已保存至: {args.output_dir} (实际词表大小: {len(hf_tokenizer)})")
    print(f"[Check] 示例句 token 数: {len(ids)} | 还原结果: {hf_tokenizer.decode(ids)}")


if __name__ == "__main__":
    main()
