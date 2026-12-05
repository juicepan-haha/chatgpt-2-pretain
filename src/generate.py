"""加载预训练好的 GPT-2 模型（或指定 checkpoint）进行中文续写测试。"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Chinese text with pretrained GPT-2")
    parser.add_argument("--model_dir", type=str, required=True, help="模型目录或 checkpoint 路径")
    parser.add_argument("--tokenizer_dir", type=str, default=None, help="分词器路径（默认与 model_dir 相同）")
    parser.add_argument("--prompts", type=str, nargs="+",
                        default=["人工智能的发展", "在中国古代历史上，", "今天天气非常好，"],
                        help="测试提示词列表")
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)
    return parser.parse_args()


def main():
    args = parse_args()
    tok_dir = args.tokenizer_dir or args.model_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir).to(device)
    model.eval()

    print(f"[Generate] 模型: {args.model_dir} | 设备: {device}\n" + "=" * 60)
    for prompt in args.prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print(f"[Prompt]: {prompt}\n[Output]: {text}\n" + "-" * 60)


if __name__ == "__main__":
    main()
