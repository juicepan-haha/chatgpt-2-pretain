"""从 ModelScope 下载中文纯文本数据集到本地。"""

import argparse
import os
from modelscope.hub.snapshot_download import snapshot_download


def parse_args():
    parser = argparse.ArgumentParser(description="Download Chinese text dataset from ModelScope")
    parser.add_argument("--dataset_id", type=str, required=True, help="ModelScope 数据集 ID，如 namespace/dataset_name")
    parser.add_argument("--mode", type=str, choices=["snapshot", "msdataset"], default="snapshot",
                        help="snapshot: 下载原始文件（推荐，支持通配符挑分片）；msdataset: 通过 MsDataset 导出为 jsonl")
    parser.add_argument("--allow_patterns", type=str, nargs="*", default=None,
                        help="snapshot 模式下仅下载匹配的文件，如 '*.jsonl' 'data/train-00000*.parquet'")
    parser.add_argument("--subset_name", type=str, default=None, help="msdataset 模式下的子集名")
    parser.add_argument("--split", type=str, default="train", help="msdataset 模式下的切分名")
    parser.add_argument("--max_samples", type=int, default=None, help="msdataset 模式下最多导出条数")
    parser.add_argument("--local_dir", type=str, default="./data/raw", help="本地保存目录")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.local_dir, exist_ok=True)

    if args.mode == "snapshot":
        print(f"[Download] 使用 snapshot_download 拉取 {args.dataset_id} -> {args.local_dir}")
        path = snapshot_download(
            repo_id=args.dataset_id,
            repo_type="dataset",
            local_dir=args.local_dir,
            allow_patterns=args.allow_patterns,
        )
        print(f"[Done] 数据已保存到: {path}")
    else:
        from modelscope.msdatasets import MsDataset

        print(f"[Download] 使用 MsDataset 加载 {args.dataset_id} (split={args.split})")
        kwargs = {"split": args.split}
        if args.subset_name:
            kwargs["subset_name"] = args.subset_name
        ms_ds = MsDataset.load(args.dataset_id, **kwargs)
        hf_ds = ms_ds.to_hf_dataset()
        if args.max_samples and len(hf_ds) > args.max_samples:
            hf_ds = hf_ds.select(range(args.max_samples))
        out_path = os.path.join(args.local_dir, "train.jsonl")
        hf_ds.to_json(out_path, force_ascii=False)
        print(f"[Done] 已导出 {len(hf_ds)} 条数据到: {out_path}")
        print(f"[Info] 字段列表: {hf_ds.column_names}")


if __name__ == "__main__":
    main()
