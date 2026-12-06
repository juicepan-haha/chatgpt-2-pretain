"""中文 GPT-2 预训练模型测试与交互式续写工具。

功能：
1. 自动查找已训练好的 final_model 或最新 checkpoint（也可手动 --model_dir 指定）
2. 流式打字机输出（TextStreamer）
3. 内置中文维基百科续写基准测试 & 句子困惑度 (PPL) 对比
4. 终端交互式实时续写，支持动态调参 (/temp, /len, /ppl, /bench)
"""

import argparse
import glob
import math
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

DEFAULT_BENCH_PROMPTS = [
    "人工智能",
    "北京是中华人民共和国的",
    "唐朝是中国历史上",
    "量子力学是研究",
    "中国古代四大发明",
]

DEFAULT_PPL_SAMPLES = [
    ("正常百科句", "北京是中华人民共和国的首都，位于华北平原北部，是一座拥有悠久历史的文化名城。"),
    ("正常日常句", "今天天气非常晴朗，很多人选择在周末去公园散步或者爬山锻炼身体。"),
    ("语序错乱句", "首都历史天气公园今天中国是晴朗爬山北京的锻炼非常文化。"),
]


def find_default_model_dir() -> str:
    candidates = [
        "./outputs/gpt2_zh_medium/final_model",
        "./outputs/gpt2_zh_small/final_model",
        "./outputs/gpt2_zh_small_a10/final_model",
        "./outputs/gpt2_zh_large/final_model",
        "./outputs/gpt2_zh_tiny/final_model",
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path

    # 回退到最新的 checkpoint
    ckpts = glob.glob("./outputs/*/checkpoints/checkpoint-*")
    if ckpts:
        ckpts.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return ckpts[0]

    raise FileNotFoundError(
        "未在 ./outputs 下找到已训练好的模型，请使用 --model_dir 手动指定路径。"
    )


def resolve_tokenizer_dir(model_dir: str, tokenizer_dir: str | None) -> str:
    if tokenizer_dir:
        return tokenizer_dir
    if os.path.exists(os.path.join(model_dir, "tokenizer.json")):
        return model_dir
    if os.path.exists("./outputs/tokenizer/tokenizer.json"):
        return "./outputs/tokenizer"
    return model_dir


def calc_ppl(model, tokenizer, text: str, device: str) -> float:
    inputs = tokenizer(text, return_tensors="pt").to(device)
    if inputs["input_ids"].shape[1] < 2:
        return float("nan")
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss.item()
    return math.exp(loss) if loss < 20 else float("inf")


def generate_stream(
    model,
    tokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    streamer = TextStreamer(tokenizer, skip_prompt=False, skip_special_tokens=True)
    with torch.no_grad():
        model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            streamer=streamer,
        )


def run_benchmark(model, tokenizer, device: str, max_new_tokens: int, temperature: float, top_p: float, repetition_penalty: float):
    print("\n" + "=" * 66)
    print("【1/2】句子困惑度 (PPL) 检验（正常句 PPL 应远低于错乱句）")
    print("=" * 66)
    for label, text in DEFAULT_PPL_SAMPLES:
        ppl = calc_ppl(model, tokenizer, text, device)
        print(f"  - {label:8s} | PPL = {ppl:8.2f} | {text}")

    print("\n" + "=" * 66)
    print("【2/2】中文维基百科续写基准测试")
    print("=" * 66)
    for idx, prompt in enumerate(DEFAULT_BENCH_PROMPTS, 1):
        print(f"\n[{idx}/{len(DEFAULT_BENCH_PROMPTS)}] Prompt: {prompt}")
        print("-" * 50)
        generate_stream(
            model, tokenizer, prompt, device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive & benchmark tester for pretrained Chinese GPT-2")
    parser.add_argument("--model_dir", type=str, default=None, help="模型目录（不填则自动寻找最新的 final_model/checkpoint）")
    parser.add_argument("--tokenizer_dir", type=str, default=None, help="分词器目录（默认自动检测）")
    parser.add_argument("--max_new_tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--bench_only", action="store_true", help="只跑基准测试后退出，不进入交互模式")
    parser.add_argument("--no_bench", action="store_true", help="跳过基准测试，直接进入交互模式")
    return parser.parse_args()


def main():
    args = parse_args()
    model_dir = args.model_dir or find_default_model_dir()
    tok_dir = resolve_tokenizer_dir(model_dir, args.tokenizer_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[Load] 模型目录: {model_dir}")
    print(f"[Load] 分词器目录: {tok_dir} | 设备: {device}")

    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_dir).to(device=device, dtype=dtype)
    model.eval()
    print(f"[Ready] 参数量: {model.num_parameters() / 1e6:.2f}M | 精度: {dtype}")

    if not args.no_bench:
        run_benchmark(
            model, tokenizer, device,
            args.max_new_tokens, args.temperature, args.top_p, args.repetition_penalty,
        )

    if args.bench_only:
        return

    temperature = args.temperature
    max_new_tokens = args.max_new_tokens
    top_p = args.top_p
    repetition_penalty = args.repetition_penalty

    print("\n" + "=" * 66)
    print("进入交互续写模式（输入任意中文开头，回车生成）")
    print("快捷命令: /temp 0.6 | /len 200 | /rep 1.2 | /ppl <句子> | /bench | q 退出")
    print("=" * 66)

    while True:
        try:
            prompt = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not prompt:
            continue
        if prompt.lower() in {"q", "quit", "exit"}:
            print("已退出。")
            break
        if prompt.startswith("/temp "):
            try:
                temperature = float(prompt.split(maxsplit=1)[1])
                print(f"[设置] temperature = {temperature}")
            except ValueError:
                print("[错误] 用法示例: /temp 0.6")
            continue
        if prompt.startswith("/len "):
            try:
                max_new_tokens = int(prompt.split(maxsplit=1)[1])
                print(f"[设置] max_new_tokens = {max_new_tokens}")
            except ValueError:
                print("[错误] 用法示例: /len 200")
            continue
        if prompt.startswith("/rep "):
            try:
                repetition_penalty = float(prompt.split(maxsplit=1)[1])
                print(f"[设置] repetition_penalty = {repetition_penalty}")
            except ValueError:
                print("[错误] 用法示例: /rep 1.2")
            continue
        if prompt.startswith("/ppl "):
            text = prompt.split(maxsplit=1)[1].strip()
            ppl = calc_ppl(model, tokenizer, text, device)
            print(f"[PPL] {ppl:.2f}")
            continue
        if prompt == "/bench":
            run_benchmark(model, tokenizer, device, max_new_tokens, temperature, top_p, repetition_penalty)
            continue

        generate_stream(
            model, tokenizer, prompt, device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )


if __name__ == "__main__":
    main()
