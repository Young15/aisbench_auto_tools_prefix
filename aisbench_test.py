import os, errno
import sys
import argparse
import re
import logging
import math
from pathlib import Path
import shlex
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import AutoTokenizer

import multiturn
from strict_tokens import verify_run
from config import *
from generate_dataset import create_multi_prefix_dataset, parse_prefix_ratio
from save_file import experiment_folder, get_data, save_csv, save_log
from cal_prefix_hit_rate import *
logging.getLogger().setLevel(logging.INFO)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_len', type=int, default=3500, help="input token length")
    parser.add_argument("--output_len", type=str, default="1500", help="output token length")
    parser.add_argument("--data_num", type=int, default=8192, help="dataset number")
    parser.add_argument("--concurrency", type=str, default="2048", help="max concurrency")
    parser.add_argument("--request_rate", type=str, default="0", help="request rate")
    parser.add_argument("--test_type", type=str, default="stream", help="text or stream")
    parser.add_argument("--dataset", type=str, default="none", help="dataset path")
    parser.add_argument("--repeat", type=int, default=1, help="number of test repeat times")
    parser.add_argument("--enable_think", action='store_true', help="enable thinking in the chat template (default: off)")
    parser.add_argument("--test_accuracy", action='store_true', default=False, help="test accuracy")
    parser.add_argument("--npu_num", type=int, default=1, help="npu numbers")
    parser.add_argument("--dataset_type", choices=("normal", "prefix_cache", "multiturn", "multi_turn"),
                        default="normal", help="normal, prefix_cache or multiturn")
    parser.add_argument("--ttft_out", type=Path, help="多轮流式正式测试结束后，输出逐轮 TTFT 报告到此目录")
    parser.add_argument("--turns", type=int, help="turns per generated session (multiturn default: 3)")
    parser.add_argument("--turn_input_len", type=int, help="new user tokens after turn 1 (default: input_len)")
    parser.add_argument("--turn_interval", type=float, default=0.0,
                        help="seconds to wait between turns of the same session (default: 0)")
    parser.add_argument("--strict_token_length", action="store_true",
                        help="fit full chat prompts and verify server usage and token-ID history (every mode)")
    parser.add_argument("--history_mode", choices=("text", "token_ids"), default="text",
                        help="replay chat text or exact server token IDs (token_ids implies strict every mode)")
    parser.add_argument("--infer_mode", choices=("every", "every_with_gt", "last"),
                        help="multiturn history mode (default: every)")
    parser.add_argument("--prefix_num", type=int, default=1, help="prefix numbers")
    parser.add_argument("--repeat_rate", type=str, default="0", help="dataset repeat rate")
    parser.add_argument("--prefix_test", action='store_true', default=False, help="test prefix dataset firstly")
    metrics = parser.add_mutually_exclusive_group()
    metrics.add_argument("--prefix_metrics", action="store_true", default=None,
                         help="collect prefix cache metrics (default for multiturn and prefix warmup)")
    metrics.add_argument("--no_prefix_metrics", dest="prefix_metrics", action="store_false",
                         help="skip prefix cache metrics without changing warmup")
    parser.add_argument("--seed", type=int, default=1, help="dataset random seed")
    parser.add_argument("--dp", type=int, default=1, help="dp size")
    parser.add_argument("--length_mean", type=int, default=None, help="gaussian mean for variable length")
    parser.add_argument("--length_std", type=float, default=None, help="gaussian std for variable length")
    parser.add_argument("--length_min", type=int, default=None, help="min length for uniform range or gaussian clip")
    parser.add_argument("--length_max", type=int, default=None, help="max length for uniform range or gaussian clip")
    parser.add_argument("--reset_corpus", action='store_true', default=False,
                        help="clear the corpus usage record (picked_ids.txt) before generating")
    parser.add_argument("--reverse_dataset", action='store_true', default=False,
                        help="generate a reversed-order dataset copy (block = prefix_num)")
    args = parser.parse_args(argv)
    args.multiturn = args.dataset_type in ("multiturn", "multi_turn") or args.turns is not None
    if args.ttft_out and (not args.multiturn or args.test_type != "stream"):
        parser.error("--ttft_out 仅支持多轮 --test_type stream")
    if not math.isfinite(args.turn_interval) or args.turn_interval < 0:
        parser.error("--turn_interval 必须是非负有限秒数")
    if args.turn_interval and not args.multiturn:
        parser.error("--turn_interval 需要 --dataset_type multiturn 或 --turns")
    if args.history_mode == "token_ids":
        if not args.multiturn or args.infer_mode not in (None, "every"):
            parser.error("--history_mode token_ids 仅支持多轮 every 测试")
        args.strict_token_length = True
    if args.prefix_metrics is None:
        args.prefix_metrics = args.multiturn or (args.dataset_type == "prefix_cache" and args.prefix_test)
    if not args.multiturn:
        if args.strict_token_length:
            parser.error("--strict_token_length 需要 --dataset_type multiturn 或 --turns")
        if args.turn_input_len is not None or args.infer_mode is not None:
            parser.error("--turn_input_len 和 --infer_mode 需要 --dataset_type multiturn 或 --turns")
        return args
    validate_multiturn_args(args, parser)
    return args


def validate_multiturn_args(args, parser):
    if args.dataset_type != "prefix_cache":
        args.dataset_type = "multiturn"
    if args.test_accuracy:
        parser.error("多轮对话仅支持性能测试，不能使用 --test_accuracy")
    if args.strict_token_length:
        if args.infer_mode not in (None, "every"):
            parser.error("--strict_token_length 需要 every 模式，使用上一轮真实回答校验历史")
        if any(v is not None for v in (args.length_mean, args.length_std, args.length_min, args.length_max)):
            parser.error("--strict_token_length 与变长参数 --length_* 不兼容")
        if args.turn_input_len is None:
            args.turn_input_len = args.input_len
    if args.dataset != "none" and (args.turns is not None
                                  or (args.turn_input_len is not None and not args.strict_token_length)
                                  or args.dataset_type == "prefix_cache"):
        parser.error("指定多轮数据集时按文件读取完整会话，不能设置生成轮数、轮长或前缀")
    if args.prefix_test and args.dataset_type != "prefix_cache":
        parser.error("多轮前缀预热请使用 --dataset_type prefix_cache --turns N --prefix_test")
    try:
        ratio = parse_prefix_ratio(args.repeat_rate)
    except ValueError as error:
        parser.error(str(error))
    if args.dataset_type == "prefix_cache" and ratio <= 0:
        parser.error("多轮 prefix_cache 需要指定正的 --repeat_rate")
    if args.dataset_type != "prefix_cache" and ratio:
        parser.error("设置公共前缀比例请使用 --dataset_type prefix_cache --turns N")
    if args.test_type not in ("text", "stream"):
        parser.error("--test_type 仅支持 text 或 stream")
    try:
        args.output_len = int(args.output_len)
        args.concurrency = int(args.concurrency)
        args.request_rate = float(args.request_rate)
    except ValueError:
        parser.error("多轮测试要求 --output_len 和 --concurrency 为整数，--request_rate 为数值")
    if not math.isfinite(args.request_rate) or args.request_rate < 0:
        parser.error("--request_rate 必须是非负有限数值")
    args.infer_mode = args.infer_mode or "every"
    if args.dataset == "none":
        if args.turns is None:
            args.turns = 3
        if args.turns < 2:
            parser.error("多轮测试需要 --turns >= 2")
        if args.turn_input_len is None:
            args.turn_input_len = args.input_len
    for key in ("output_len", "concurrency", "repeat", "npu_num", "data_num", "input_len",
                "turn_input_len", "prefix_num", "dp"):
        value = getattr(args, key)
        if value is not None and value < 1:
            parser.error(f"--{key} 必须为正整数")


def symlink_force(target, link_name):
    logging.info(f"make symlink: {link_name} ==> {target}")
    try:
        os.symlink(target, link_name)
    except OSError as e:
        if e.errno == errno.EEXIST:
            os.remove(link_name)
            os.symlink(target, link_name)
        else:
            raise e

def create_gsm8k_dataset(dataset_type, input_len, data_num, model_path, dataset_path, prefix_num, repeat_rate, seed,
                         length_mean=None, length_std=None, length_min=None, length_max=None, dp=1):
    if not os.path.exists(dataset_path):
        logging.warning(f"dataset work path {dataset_path} not exist. creating it automatically.")
        os.makedirs(dataset_path, exist_ok=True)
        logging.info(f"dataset work path {dataset_path} created.")

    base_name = os.path.basename(os.path.normpath(model_path))
    if dataset_type == "prefix_cache":
        prefix_jsonl_path, dataset_jsonl_path = create_multi_prefix_dataset(model_path,input_len,data_num,dataset_path,1,dp,repeat_rate,seed,prefix_num,
                                                                             length_mean, length_std, length_min, length_max)
        logging.info("[完成] 数据集已生成：")
        logging.info(f"  - 公共前缀：{prefix_jsonl_path}  (行数={dp*prefix_num})")
        logging.info(f"  - 数据集：  {dataset_jsonl_path} (行数={data_num})")
        logging.info("[信息] 配置：")
        logging.info(f"  tokens(单条长度)={input_len}, prefix_ratio(前缀重复率)={repeat_rate}")
        if length_mean is not None and length_std is not None:
            logging.info(f"  length_dist=gaussian(mean={length_mean}, std={length_std}, min={length_min}, max={length_max})")
        elif length_min is not None and length_max is not None:
            logging.info(f"  length_dist=uniform_int([{length_min}, {length_max}])")
        else:
            logging.info("  length_dist=fixed")
    else:
        dataset_name = "GSM8K-in" + str(input_len) + "-num" + str(data_num) + "-" + base_name + ".jsonl"
        logging.info(f"dataset_name: {dataset_name}")
        dataset_jsonl_path = os.path.join(dataset_path, dataset_name)
        prefix_jsonl_path = ""
        # 判断数据集是否存在
        if not os.path.exists(dataset_jsonl_path):
            logging.warning(f"Dataset {dataset_name} is not exist. Start create dataset")
            # create_data(input_len, data_num, model_path, dataset_path)
            prefix_jsonl_path, dataset_jsonl_path = create_multi_prefix_dataset(model_path,input_len,data_num,dataset_path,0,dp,0,seed,prefix_num,
                                                                                 length_mean, length_std, length_min, length_max)
            logging.info(f"Dataset {dataset_name} created.")
        else:
            logging.info(f"Dataset {dataset_name} exist.")
    return prefix_jsonl_path, dataset_jsonl_path

def generate_aisbench_command(DEFAULT_PERFORMANCE_TEST):
    if test_accuracy:
        ais_bench_cmd = f"ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf --work-dir {OUTPUT_DIR} --dump-eval-details"
    else:
        ais_bench_cmd = f"ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf --mode perf --summarizer {DEFAULT_PERFORMANCE_TEST} --work-dir {OUTPUT_DIR} --debug --num-warmups 0 2>&1 | tee -a aisbench.log | tee -a aisbench_all.log"
    return ais_bench_cmd

def write_reversed_dataset(src_file, block, dst_dir=None):
    """按 block 行分块，第 1、3、5… 块整块逆序（首组即逆序），写出副本（只缓冲一块，不整包读入）"""
    name = os.path.splitext(os.path.basename(src_file))[0] + ".reversed.jsonl"
    try:
        out = open(os.path.join(dst_dir or DATASET_PATH, name), "wb")
    except OSError:
        # 数据集目录不可写时回退到当前目录；仍不可写则直接抛出，不做顺序降级
        out = open(os.path.join(os.getcwd(), name), "wb")
        logging.warning(f"数据集目录 {DATASET_PATH} 不可写，副本改写到当前目录")
    out_file = out.name
    buf, block_index, n_rows = [], 0, 0
    with open(src_file, "rb") as src, out:
        for raw in src:
            if not raw.strip():
                continue
            buf.append(raw)
            n_rows += 1
            if len(buf) == block:
                out.writelines(buf if block_index % 2 else reversed(buf))
                buf, block_index = [], block_index + 1
        if buf:
            out.writelines(buf if block_index % 2 else reversed(buf))
    logging.info(f"[逆序数据集] {src_file} -> {out_file} ({n_rows} 行, 块大小={block})")
    return out_file


def generate_test_dataset(src_file, dst_dir, reverse_dataset=False, block_size=1):
    dst_file = os.path.join(dst_dir, "test.jsonl")
    logging.info(f"src_file: {src_file}")
    if reverse_dataset:
        src_file = write_reversed_dataset(src_file, block_size)
    logging.info(f"dst_file: {dst_file}")
    # 使用软连接
    symlink_force(src_file, dst_file)
    return dst_file

def save_result(request_rate, npu_num, repeat_rate, *, dialogue_stats=None, log_offset=0):
    aisbench_log_dir = "aisbench.log"
    filename = "aisbench_result.csv"
    ans, log_dir = get_data(aisbench_log_dir, request_rate, npu_num, repeat_rate,
                            log_offset=log_offset, multiturn=dialogue_stats is not None)
    save_log(aisbench_log_dir, log_dir)
    if dialogue_stats:
        ans.update(dialogue_stats)
        if ans["total_req"] is None:
            raise RuntimeError("未解析到本次 AISBench 的 Total Requests，请检查 aisbench.log")
        if DEFAULT_PERFORMANCE_TEST == "default_perf" and ans["total_req"] != ans["expected_requests"]:
            logging.warning("多轮请求数与预期不符，实际 %s，预期 %s，请检查失败请求和日志",
                            ans["total_req"], ans["expected_requests"])
    save_csv(ans, filename)


def run_logged(command):
    """将输出同步到控制台和两份日志，保留 AISBench 退出码。"""
    # AISBench 子进程也需要能够导入封装提供的 CacheUsageChat。
    env = os.environ.copy()
    module_dir = str(Path(__file__).resolve().parent)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (module_dir, env.get("PYTHONPATH"))))
    folder = None
    with open("aisbench.log", "a", encoding="utf-8", buffering=1) as log, \
            open("aisbench_all.log", "a", encoding="utf-8", buffering=1) as all_log, \
            subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            folder = experiment_folder(line) or folder
            sys.stdout.write(line)
            log.write(line)
            all_log.write(line)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return folder


def run_multiturn_phase(args, root, dataset, stats, repeat_rate, warmup=False):
    warmup_concurrency = args.prefix_num if args.dp == 1 else args.dp
    concurrency = warmup_concurrency if warmup else args.concurrency
    rate = 0 if warmup else args.request_rate
    generation = dict(temperature=0, ignore_eos=True,
                      chat_template_kwargs=dict(enable_thinking=args.enable_think))
    model = dict(attr="service", abbr=f"vllm-multiturn-{args.test_type}", path=MODEL_PATH,
                 model=MODEL_NAME, api_key=API_KEY, host_ip=HOST_IP, host_port=int(HOST_PORT),
                 url=URL, stream=args.test_type == "stream", request_rate=rate, retry=2,
                 max_out_len=1 if warmup else args.output_len, batch_size=concurrency,
                 generation_kwargs=generation)
    collect_usage = args.prefix_metrics and not warmup
    strict = args.strict_token_length and not warmup
    history_mode = "text" if warmup else args.history_mode
    interval = 0.0 if warmup or stats["infer_mode"] == "last" else args.turn_interval
    if interval:
        model["turn_interval"] = interval
    stats = dict(stats, history_mode=history_mode, turn_interval=interval)
    if history_mode == "token_ids":
        logging.info("原始 ID 回填使用 /v1/completions，请确保服务及代理支持整数 prompt 和 return_token_ids")
        model["abbr"] = f"vllm-multiturn-ids-{args.test_type}"
    if strict:
        model["strict_lengths"] = [args.input_len, args.turn_input_len]
        # A retry could mix partial streaming IDs from two independent generations.
        model["retry"] = 1
        logging.info("严格校验每轮完整输入、输出和历史 token IDs，服务及代理需支持 return_token_ids")
    multiturn.write_configs(root, dataset, stats["infer_mode"], model,
                            collect_usage=collect_usage, history_mode=history_mode,
                            capture_id=bool(args.ttft_out and not warmup))
    command = ["ais_bench", "--config-dir", str(root), "--models", "mt_chat", "--datasets",
               "mt_dialogues", "--mode", "perf", "--summarizer", DEFAULT_PERFORMANCE_TEST,
               "--work-dir", OUTPUT_DIR, "--debug", "--num-warmups", "0"]
    logging.info("多轮%s %s，数据集 %s", "预热" if warmup else "测试", stats, dataset)
    logging.info("执行 %s", shlex.join(command))
    folders = []
    with prefix_cache_metrics(args.prefix_metrics):
        for index in range(1 if warmup else args.repeat):
            logging.info("Execution rounds: %s", index + 1)
            offset = os.path.getsize("aisbench.log")
            folders.append(run_logged(command))
    if collect_usage:
        summary = turn_cache_summary(folders, model["abbr"], stats["infer_mode"])
        print(summary)
        append_cache_log(summary)
    if args.ttft_out and not warmup:
        from ttft_analysis import analyze

        analyze(folders, args.ttft_out, run_id=Path(folders[0]).name if folders[0] else args.ttft_out.name,
                model_abbr=model["abbr"], infer_mode=stats["infer_mode"], history_mode=history_mode,
                turn_interval=interval, concurrency=concurrency, strict=strict, model=MODEL_NAME,
                input_len=args.input_len if args.dataset == "none" or strict else None,
                turn_input_len=args.turn_input_len, output_len=args.output_len, request_rate=rate,
                warmup_enabled=args.prefix_test, turns=args.turns)
    if strict:
        for repeat, folder in enumerate(folders, 1):
            if not folder or folder in folders[:repeat - 1]:
                raise RuntimeError(f"第 {repeat} 次测试缺少独立的 AISBench 输出目录，无法校验")
            details = Path(folder) / "performances" / model["abbr"] / "mtbench_details.jsonl"
            verify_run(details, stats, args.input_len, args.turn_input_len, args.output_len)
        stats = dict(stats, strict_token_length=True)
    save_result(rate, args.npu_num, repeat_rate, dialogue_stats=stats, log_offset=offset)


def run_multiturn(args, repeat_rate, reverse_block):
    with tempfile.TemporaryDirectory(prefix="aisbench-multiturn-") as tmp:
        root = Path(tmp)
        if args.dataset != "none":
            dataset = root / "dialogues.jsonl"
            dialogues = multiturn.read_dialogues(args.dataset)
        else:
            Path(DATASET_PATH).mkdir(parents=True, exist_ok=True)
            first_questions = None
            if args.dataset_type == "prefix_cache":
                prefix, first = create_gsm8k_dataset(
                    args.dataset_type, args.input_len, args.data_num, MODEL_PATH, DATASET_PATH,
                    args.prefix_num, repeat_rate, args.seed, args.length_mean, args.length_std,
                    args.length_min, args.length_max, dp=args.dp)
                first_questions = multiturn.gsm8k_questions(first)
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
            dialogues = multiturn.generate_dialogues(args, tokenizer, first_questions)
            dataset = Path(DATASET_PATH) / f"{root.name}-{args.data_num}x{args.turns}.jsonl"
        stats = multiturn.write_dialogues(dataset, dialogues, args.infer_mode)
        if args.reverse_dataset:
            dataset = Path(write_reversed_dataset(dataset, reverse_block, dataset.parent))
        if args.prefix_test:
            warmup = root / "warmup.jsonl"
            questions = (([q], None) for q in multiturn.gsm8k_questions(prefix))
            warmup_stats = multiturn.write_dialogues(warmup, questions, "every")
            run_multiturn_phase(args, root, warmup, warmup_stats, repeat_rate, warmup=True)
        run_multiturn_phase(args, root, dataset, stats, repeat_rate)


def modify_aisbench_api(concurrency, output_len, request_rate_param=None):
    if request_rate_param is None:
        request_rate_param = request_rate
    file_default = open("default_api.py", 'r+')
    file_temp = open("temp_api.py", 'w+')
    logging.info("Api config file:")
    for ss in file_default.readlines():
        tt = re.sub("model_path_for_replace", MODEL_PATH, ss)
        tt = re.sub("model_name_for_replace", MODEL_NAME, tt)
        tt = re.sub("api_key_for_replace", API_KEY, tt)
        tt = re.sub("rr_for_replace", request_rate_param, tt)
        tt = re.sub("test_type_for_replace", api_test_type, tt)
        tt = re.sub("test_abbr_for_replace", api_test_abbr, tt)
        tt = re.sub("ip_for_replace", HOST_IP, tt)
        tt = re.sub("port_for_replace", HOST_PORT, tt)
        tt = re.sub("url_for_replace", URL, tt)
        tt = re.sub("outputlen_for_replace", output_len, tt)
        tt = re.sub("concurrency_for_replace", concurrency, tt)
        if test_accuracy:
            generation_kwargs = "temperature=0.6,\n\t\t\ttop_p = 0.95"
        else:
            generation_kwargs = "temperature=0,\n\t\t\tignore_eos=True"
        generation_kwargs += f",\n\t\t\tchat_template_kwargs=dict(enable_thinking={enable_think})"
        tt = tt.replace("thinking_for_replace", str(enable_think))
        tt = re.sub("generation_kwargs_for_replace", generation_kwargs.expandtabs(4), tt)
        print(tt, end='')
        file_temp.write(tt)
    file_default.close()
    file_temp.close()
    symlink_force(
        os.path.join(os.getcwd(), "temp_api.py"),
        os.path.join(WORK_PATH, "ais_bench/benchmark/configs/models/vllm_api/vllm_api_chat_temp.py")
    )

def _fetch_pod_metrics(pod):
    if pod.startswith('['):
        # IPv6 格式: [ip]:port
        ip = pod.split(']:')[0][1:]
        port = pod.split(']:')[1]
    elif pod.count(':') > 1:
        # IPv6 格式无方括号: ip:port
        ip, port = pod.rsplit(':', 1)
    else:
        # IPv4 格式: ip:port
        ip, port = pod.split(":")
    query_token, query_external, hit_token, hit_external = get_prefix_cache_snapshot(ip, port, MODEL_NAME)
    return pod, query_token, query_external, hit_token, hit_external

def get_pod_metrics_info(pod_info):
    query_tokens, query_tokens_external, hit_tokens, hit_tokens_external = {}, {}, {}, {}
    with ThreadPoolExecutor(max_workers=len(pod_info)) as executor:
        futures = {executor.submit(_fetch_pod_metrics, pod): pod for pod in pod_info}
        for future in as_completed(futures):
            try:
                pod, q_n, q_e, h_n, h_e = future.result()
            except (ValueError, IndexError, AttributeError) as error:
                logging.warning("无法解析 POD_INFO 中的节点 %r，跳过采样：%s", futures[future], error)
                continue
            query_tokens[pod] = q_n
            query_tokens_external[pod] = q_e
            hit_tokens[pod] = h_n
            hit_tokens_external[pod] = h_e
    return query_tokens, query_tokens_external, hit_tokens, hit_tokens_external


@contextmanager
def prefix_cache_metrics(enabled):
    """每个测试阶段独立采样，正式测试的统计窗口覆盖全部 repeat。"""
    if not enabled:
        yield
        return
    pods = POD_INFO or [f"{HOST_IP}:{HOST_PORT}"]
    logging.info("pod_info: %s", pods)
    before = get_pod_metrics_info(pods)
    yield
    cal_prefix_hit_info(*before, *get_pod_metrics_info(pods))


def cal_prefix_hit_info(query_tokens, query_tokens_external, hit_tokens, hit_tokens_external, query_tokens_new,
                        query_tokens_external_new, hit_tokens_new, hit_tokens_external_new):
    # 输出格式
    line_width = 118
    scope_width, hbm_rate_width, hbm_detail_width, external_rate_width = 35, 19, 21, 21
    headers = ["scope", "hbm_hit_rate", "hbm(hit/query)", "external_hit_rate", "external(hit/query)"]
    header = (f"{headers[0]:<{scope_width}}{headers[1]:<{hbm_rate_width}}"
              f"{headers[2]:<{hbm_detail_width}}{headers[3]:<{external_rate_width}}{headers[4]}")

    def format_rate(hits, queries):
        return "0.00%" if queries == 0 else format(hits / queries, ".2%")

    def build_row(scope, hbm_hits, hbm_queries, external_hits, external_queries):
        return (f"{scope:<{scope_width}}{format_rate(hbm_hits, hbm_queries):<{hbm_rate_width}}"
                f"{f'{hbm_hits}/{hbm_queries}':<{hbm_detail_width}}"
                f"{format_rate(external_hits, external_queries):<{external_rate_width}}"
                f"{external_hits}/{external_queries}")

    total_hbm_queries = total_hbm_hits = total_external_queries = total_external_hits = 0
    pod_sections, skipped_pods = [], []

    for pod, engines in sorted(query_tokens.items()):
        # 八类指标必须全部存在，且 engine_id 完全一致；
        # 否则无法可靠计算"测试后累计值 - 测试前累计值"，跳过该 POD
        metrics = [query_tokens.get(pod), query_tokens_external.get(pod), hit_tokens.get(pod),
                   hit_tokens_external.get(pod), query_tokens_new.get(pod), query_tokens_external_new.get(pod),
                   hit_tokens_new.get(pod), hit_tokens_external_new.get(pod)]

        if not all(metrics):
            skipped_pods.append(pod)
            continue

        engine_ids = set(engines)
        if any(set(metric) != engine_ids for metric in metrics[1:]):
            skipped_pods.append(pod)
            continue

        # 按 engine_id 升序遍历，为每个 engine 单独生成一行
        engine_rows = []
        for engine_id in sorted(engine_ids):
            engine_scope = f"{pod}/engine{engine_id}"
            engine_hbm_queries = query_tokens_new[pod][engine_id] - query_tokens[pod][engine_id]
            engine_hbm_hits = hit_tokens_new[pod][engine_id] - hit_tokens[pod][engine_id]
            engine_external_queries = query_tokens_external_new[pod][engine_id] \
                - query_tokens_external[pod][engine_id]
            engine_external_hits = hit_tokens_external_new[pod][engine_id] \
                - hit_tokens_external[pod][engine_id]
            engine_rows.append(build_row(engine_scope, engine_hbm_hits, engine_hbm_queries,
                                         engine_external_hits, engine_external_queries))

        # 合并当前 POD 下所有 engine_id 的指标增量，用于 ALL_PODS 汇总
        pod_hbm_queries = sum(query_tokens_new[pod][engine_id] - query_tokens[pod][engine_id]
                              for engine_id in engine_ids)
        pod_hbm_hits = sum(hit_tokens_new[pod][engine_id] - hit_tokens[pod][engine_id]
                           for engine_id in engine_ids)
        pod_external_queries = sum(query_tokens_external_new[pod][engine_id]
                                   - query_tokens_external[pod][engine_id] for engine_id in engine_ids)
        pod_external_hits = sum(hit_tokens_external_new[pod][engine_id]
                                - hit_tokens_external[pod][engine_id] for engine_id in engine_ids)

        # 每个 POD 按 engine 升序输出，POD 之间用分隔线隔开
        pod_sections.append(engine_rows)
        total_hbm_queries += pod_hbm_queries
        total_hbm_hits += pod_hbm_hits
        total_external_queries += pod_external_queries
        total_external_hits += pod_external_hits

    if not pod_sections:
        print("Prefix cache hit summary\nN/A (no valid prefix cache metrics)")
        logging.warning(f"No valid prefix cache metrics found. Skipped PODs: {', '.join(skipped_pods)}")
        return

    all_pods_row = build_row("ALL_PODS", total_hbm_hits, total_hbm_queries,
                             total_external_hits, total_external_queries)
    skipped_pods_line = f"Skipped PODs: {', '.join(skipped_pods)}" if skipped_pods else None

    # 控制台只输出所有有效 POD 的汇总
    console_lines = ["=" * line_width, "Prefix cache hit summary", "=" * line_width, header,
                     "-" * line_width, all_pods_row, "=" * line_width]

    # 日志输出每个 POD 下所有 engine 的详细信息，POD 之间用分隔线隔开
    log_lines = ["=" * line_width, "Prefix cache hit detail", "=" * line_width, header,
                 "-" * line_width]
    for idx, section in enumerate(pod_sections):
        if idx > 0:
            log_lines.append("-" * line_width)
        log_lines.extend(section)
    log_lines.extend(["-" * line_width, all_pods_row, "=" * line_width])

    if skipped_pods_line:
        console_lines.append(skipped_pods_line)
        log_lines.append(skipped_pods_line)

    print("\n".join(console_lines))
    append_cache_log("\n".join(log_lines))


def append_cache_log(text):
    try:
        with open("aisbench.log", "a", encoding="utf-8") as log_file:
            log_file.write("\n" + text + "\n")
        with open("aisbench_all.log", "a", encoding="utf-8") as all_log_file:
            all_log_file.write("\n" + text + "\n")
    except OSError as error:
        logging.error(f"Failed to write prefix cache information to log files: {error}")

def setup_logging():
    """配置 Python logging：同时输出到控制台、aisbench.log 和 aisbench_all.log"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # 清除已有 handlers（避免重复），但保留会输出到控制台的 StreamHandler
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    # 控制台输出
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 写入 aisbench.log（本次运行日志）
    file_handler = logging.FileHandler("aisbench.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 写入 aisbench_all.log（所有运行累积日志）
    all_file_handler = logging.FileHandler("aisbench_all.log", mode="a", encoding="utf-8")
    all_file_handler.setFormatter(formatter)
    logger.addHandler(all_file_handler)

if __name__ == '__main__':
    args = parse_arguments()
    input_len = args.input_len
    output_len = args.output_len
    data_num = args.data_num
    concurrency = args.concurrency
    request_rate = args.request_rate
    test_type = args.test_type
    dataset_path_input = args.dataset
    test_times = args.repeat
    enable_think = args.enable_think
    test_accuracy = args.test_accuracy
    npu_num = args.npu_num
    prefix_num = args.prefix_num
    repeat_rate = parse_prefix_ratio(args.repeat_rate)
    prefix_test = args.prefix_test
    dataset_type = args.dataset_type
    seed = args.seed
    dp = args.dp
    length_mean = args.length_mean
    length_std = args.length_std
    length_min = args.length_min
    length_max = args.length_max
    reset_corpus = args.reset_corpus
    reverse_dataset = args.reverse_dataset
    # 逆序分块：正常情况请求集按 prefix_num 循环；repeat_rate=100% 时请求集直接
    # 循环含 dp 副本的 prefix_dataset，周期变成 dp*prefix_num，块大小必须跟着变
    reverse_block = dp * prefix_num if repeat_rate >= 1 else prefix_num

    # 初始化日志文件：清空 aisbench.log（新运行覆盖），aisbench_all.log 添加分隔符（续写）
    with open("aisbench.log", "w", encoding="utf-8") as f:
        f.write("")
    with open("aisbench_all.log", "a", encoding="utf-8") as f:
        f.write(f"\n\n{'='*50}\n")
        f.write(f"New run started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'='*50}\n\n")

    # 配置日志输出到控制台 + aisbench.log + aisbench_all.log
    setup_logging()
    logging.info("aisbench.log has been cleared for this run.")
    logging.info("aisbench_all.log separator added for this run.")

    # 清理语料池使用记录（只删 picked_ids.txt，不动已生成的数据集）
    if reset_corpus:
        if os.path.exists("./picked_ids.txt"):
            os.remove("./picked_ids.txt")
            logging.info("语料池使用记录已清理: ./picked_ids.txt")
        else:
            logging.info("语料池使用记录不存在，无需清理")

    # 变长参数校验
    if (length_mean is None) ^ (length_std is None):
        raise ValueError("length_mean 和 length_std 必须同时提供或同时不提供")
    if (length_min is None) ^ (length_max is None):
        raise ValueError("length_min 和 length_max 必须同时提供或同时不提供")
    if length_mean is not None and length_mean < 1:
        raise ValueError("length_mean 必须 >= 1")
    if length_std is not None and length_std < 0:
        raise ValueError("length_std 必须 >= 0")
    if length_min is not None and length_min < 1:
        raise ValueError("length_min 必须 >= 1")
    if length_max is not None and length_max < 1:
        raise ValueError("length_max 必须 >= 1")

    logging.info(f"input token length: {input_len}")
    logging.info(f"output token length: {output_len}")
    logging.info(f"number of dataset: {data_num}")
    logging.info(f"concurrency: {concurrency}")
    logging.info(f"request rate: {request_rate}")
    logging.info(f"test type: {test_type}")
    logging.info(f"test_times: {test_times}")
    logging.info(f"v3.1 enable_think: {enable_think}")
    logging.info(f"accuracy test: {test_accuracy}")
    logging.info(f"npu numbers: {npu_num}")
    logging.info(f"prefix numbers: {prefix_num}")
    logging.info(f"dataset repeat rate: {repeat_rate}")
    logging.info(f"test prefix dataset: {prefix_test}")
    logging.info(f"prefix cache metrics: {args.prefix_metrics}")
    logging.info(f"dataset type: {dataset_type}")
    logging.info(f"seed: {seed}")
    logging.info(f"dp size: {dp}")
    logging.info(f"length_mean: {length_mean}")
    logging.info(f"length_std: {length_std}")
    logging.info(f"length_min: {length_min}")
    logging.info(f"length_max: {length_max}")

    if args.multiturn:
        run_multiturn(args, repeat_rate, reverse_block)
        sys.exit(0)

    # 区分流式和非流式
    if test_type == "text":
        api_test_type = "VLLMCustomAPIChat"
        api_test_abbr = "vllm-api-general-chat"
    elif test_type == "stream":
        api_test_type = "VLLMCustomAPIChatStream"
        api_test_abbr = "vllm-api-stream-chat"
    else:
        api_test_type = "VLLMCustomAPIChatStream"
        api_test_abbr = "vllm-api-stream-chat"

    if dataset_path_input == "none":
        src_file_prefix,src_file_data = create_gsm8k_dataset(dataset_type, input_len, data_num, MODEL_PATH, DATASET_PATH, prefix_num, repeat_rate, seed,
                                                              length_mean, length_std, length_min, length_max, dp=dp)
    else:
        # 指定数据集路径逻辑
        if not os.path.exists(dataset_path_input):
            logging.error(f"Dataset {dataset_path_input} is not exist.")
            sys.exit(1)
        src_file_data = dataset_path_input
        src_file_prefix = ""

    dst_dir = os.path.join(WORK_PATH, "ais_bench/datasets/gsm8k")

    # 判断 aisbench 的 gsm8k 文件夹是否存在在
    if not os.path.exists(dst_dir):
        logging.info("dataset work path not exist. creating.")
        os.makedirs(dst_dir)
        logging.info("dataset work path created.")
    # 判断 aisbench 的 gsm8k 文件夹是否存在在 train.jsonl 文件
    train_dataset = os.path.join(dst_dir, "train.jsonl")
    if not os.path.exists(train_dataset):
        logging.info("train dataset not exist. creating.")
        file = open(train_dataset, 'w')
        file.close()
        logging.info("train dataset created.")    
    
    # 生成 aisbench 命令
    ais_bench_cmd = generate_aisbench_command(DEFAULT_PERFORMANCE_TEST)
    logging.info(f"test start, use command: {ais_bench_cmd}")
    
    # 执行命令
    if dataset_type == "prefix_cache" and prefix_test:
        # 前缀数据集测试
        logging.info(f"[开始] 前缀数据集测试")
        # 前缀测试: request rate 固定为 0
        warmup_concurrency = prefix_num if dp == 1 else dp
        modify_aisbench_api(str(warmup_concurrency), "1", request_rate_param="0")
        dst_file = generate_test_dataset(src_file_prefix, dst_dir)

        # 命中率计算
        with prefix_cache_metrics(args.prefix_metrics):
            subprocess.run(ais_bench_cmd, shell=True, check=True)
        logging.info(f"[完成] 前缀数据集测试完成，结果保存在aisbench_result.csv")
        # 保存前缀测试结果
        save_result(0, npu_num, repeat_rate)

    logging.info(f"[开始] 全量数据集测试")
    modify_aisbench_api(concurrency, str(output_len))
    dst_file = generate_test_dataset(src_file_data, dst_dir,
                                     reverse_dataset=reverse_dataset,
                                     block_size=reverse_block)
    # 命中率计算
    with prefix_cache_metrics(args.prefix_metrics):
        # 执行测试命令
        if dataset_type != "prefix_cache" and test_times > 1:
            for test_time in range(test_times):
                logging.info(f"Execution rounds: {test_time + 1}")
                subprocess.run(ais_bench_cmd, shell=True, check=True)
        else:
            subprocess.run(ais_bench_cmd, shell=True, check=True)
    logging.info(f"[完成] 全量数据集测试完成，结果保存在aisbench_result.csv")

    # 保存结果
    save_result(request_rate, npu_num, repeat_rate)
