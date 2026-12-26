"""Prepare conversations for AISBench's native MultiTurnGenInferencer."""
import json
import random
from pathlib import Path

from generate_dataset import _truncate_or_pad_text, sample_target_length


def _messages(items, role_key, text_key, roles):
    if not isinstance(items, list):
        raise ValueError("消息必须为数组")
    prompts, answers = [], []
    for index, item in enumerate(items):
        expected = roles[index % 2]
        if not isinstance(item, dict) or item.get(role_key) != expected:
            raise ValueError(f"第 {index + 1} 条消息应为 {expected}")
        (answers if index % 2 else prompts).append(item.get(text_key))
    if len(answers) < len(prompts):
        answers.append("")  # 最后一个问题可不带答案
    return prompts, answers


def read_dialogues(path):
    """Accept MTBench, ShareGPT and text-only chat messages, one record per session."""
    with open(path, encoding="utf-8-sig") as source:
        first = next((line.lstrip() for line in source if line.strip()), "")
        source.seek(0)
        rows = json.load(source) if first.startswith("[") else (
            json.loads(line) for line in source if line.strip()
        )
        for index, row in enumerate(rows, 1):
            try:
                if not isinstance(row, dict):
                    raise ValueError("会话必须为 JSON 对象")
                if "conversations" in row:
                    yield _messages(row["conversations"], "from", "value", ("human", "gpt"))
                elif "messages" in row:
                    yield _messages(row["messages"], "role", "content", ("user", "assistant"))
                else:
                    yield row.get("prompt", row.get("turns")), row.get("reference")
            except ValueError as error:
                raise ValueError(f"会话 {index}: {error}") from error


def gsm8k_questions(path):
    with open(path, encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)["question"]


def generate_dialogues(args, tokenizer, first_questions=None):
    """Sample only the new messages. AISBench builds the history at request time."""
    rng = random.Random(args.seed)
    corpus = list(gsm8k_questions(Path(__file__).with_name("GSM8K.jsonl")))

    def sample(length, prefix=""):
        # 解码再编码时词边界可能变化，换一道题重试，避免实际长度随重复次数漂移。
        for _ in range(10):
            text = _truncate_or_pad_text(tokenizer, prefix + rng.choice(corpus) + "\n", length)
            if text.strip() and len(tokenizer.encode(text, add_special_tokens=False)) == length:
                return text
        raise ValueError(f"无法生成 {length} token 的多轮文本，请检查 tokenizer 和目标长度")

    for index in range(args.data_num):
        if first_questions is None:
            size = sample_target_length(rng, args.input_len, args.length_mean, args.length_std,
                                        args.length_min, args.length_max)
            # 避免会话数超过 GSM8K 语料数后大量首问完全相同。
            first = sample(size, f"{index} ")
        else:
            first = next(first_questions, None)
            if first is None:
                raise ValueError("首轮数据集条数小于 --data_num")
        prompts = [first] + [sample(args.turn_input_len) for _ in range(args.turns - 1)]
        answers = None
        if args.infer_mode != "every":
            answers = [sample(args.output_len) for _ in range(args.turns - 1)] + [""]
        yield prompts, answers


def write_dialogues(path, dialogues, mode):
    """Normalize to MTBench so reference lengths never override max_out_len."""
    sessions = turns = 0
    with open(path, "w", encoding="utf-8") as dest:
        for sessions, (prompts, answers) in enumerate(dialogues, 1):
            if not isinstance(prompts, list) or not prompts or not all(
                isinstance(q, str) and q.strip() for q in prompts
            ):
                raise ValueError(f"会话 {sessions}: prompt 必须是非空问题字符串数组")
            row = {"question_id": sessions, "prompt": prompts}
            if answers is not None:
                if (not isinstance(answers, list) or len(answers) != len(prompts)
                        or not all(isinstance(a, str) for a in answers)):
                    raise ValueError(f"会话 {sessions}: reference 必须与 prompt 等长且为字符串数组")
                row["reference"] = answers
            if mode != "every" and len(prompts) > 1 and (
                not answers or not all(a.strip() for a in answers[:-1])
            ):
                raise ValueError(f"会话 {sessions}: {mode} 需要每个历史轮次的参考回答")
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")
            turns += len(prompts)
    if not sessions:
        raise ValueError("多轮数据集为空")
    return dict(infer_mode=mode, sessions=sessions, turns=turns,
                expected_requests=sessions if mode == "last" else turns)


def write_configs(root, dataset, mode, model, *, collect_usage=False, history_mode="text", capture_id=False):
    """Use private task configs without replacing AISBench's built-in files."""
    (root / "models").mkdir(exist_ok=True)
    (root / "datasets").mkdir(exist_ok=True)
    if history_mode == "token_ids":
        module, chat = "aisbench_cache_chat", "TokenIDChat"
    elif "strict_lengths" in model:
        module, chat = "aisbench_cache_chat", "StrictTokenChat"
    elif collect_usage:
        module, chat = "aisbench_cache_chat", "CacheUsageChat"
    elif model.get("turn_interval") or capture_id:
        module, chat = "aisbench_cache_chat", "TurnIntervalChat"
    else:
        module, chat = "ais_bench.benchmark.models", "VLLMCustomAPIChat"
    (root / "models/mt_chat.py").write_text(
        f"from {module} import {chat}\n"
        f"models = [dict(type={chat}, **{model!r})]\n", encoding="utf-8")
    # AISBench 3.1.20260630 的 infer_last 拼接 list + PromptList 会递归。
    # GenInferencer 一次渲染整个多轮模板，保留历史并省略最后一个 BOT。
    inferencer = ("mtbench_datasets[0]['infer_cfg']['inferencer'] = dict(type=GenInferencer)\n"
                  if mode == "last" else
                  f"mtbench_datasets[0]['infer_cfg']['inferencer']['infer_mode'] = {mode!r}\n")
    (root / "datasets/mt_dialogues.py").write_text(
        "from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer\n"
        "from mmengine.config import read_base\n\n"
        "with read_base():\n"
        "    from ais_bench.benchmark.configs.datasets.mtbench.mtbench_gen import mtbench_datasets\n\n"
        f"mtbench_datasets[0]['path'] = {str(dataset.resolve())!r}\n"
        f"{inferencer}",
        encoding="utf-8")
