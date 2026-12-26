# SPDX-License-Identifier: Apache-2.0
"""Reconstruct multi-turn TTFT and optionally join single-host 1P1D server traces."""

import argparse
import ast
import csv
import hashlib
import io
import json
import logging
import math
import sqlite3
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from cal_prefix_hit_rate import turn_number, valid_cache_counts
from ttft_trace import SERVER_COLUMNS, attach_traces

logger = logging.getLogger(__name__)
MODES = ("every", "every_with_gt", "last")
GROUP = (
    "model_abbr",
    "model",
    "infer_mode",
    "history_mode",
    "strict",
    "concurrency",
    "turn_interval",
    "request_rate",
    "input_len",
    "turn_input_len",
    "output_len",
    "turns",
    "warmup_enabled",
    "topology",
    "cache_config",
)


def _snapshot(root, abbr):
    """Read literal settings from the wrapper's MMEngine snapshot without executing it."""
    files = list((root / "configs").glob("*.py"))
    if not files:
        return {}
    if len(files) != 1:
        raise ValueError(f"{root}: 配置快照不唯一")
    tree = ast.parse(files[0].read_text(encoding="utf-8"))
    settings = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name not in ("models", "datasets") or not isinstance(node.value, ast.List):
            continue
        for entry in node.value.elts:
            if not isinstance(entry, ast.Call):
                continue
            fields = {k.arg: k.value for k in entry.keywords}
            if "abbr" in fields and ast.literal_eval(fields["abbr"]) != (
                abbr if name == "models" else "mtbench"
            ):
                continue
            if name == "datasets":
                settings["warmup"] = (
                    "path" in fields and Path(ast.literal_eval(fields["path"])).name == "warmup.jsonl"
                )
                for field in ast.walk(entry):
                    if isinstance(field, ast.keyword) and field.arg == "infer_mode":
                        settings["infer_mode"] = ast.literal_eval(field.value)
                    if isinstance(field, ast.Constant) and str(field.value).endswith(".GenInferencer"):
                        settings["infer_mode"] = "last"
            else:
                for src, dst in (
                    ("batch_size", "concurrency"),
                    ("stream", "stream"),
                    ("turn_interval", "turn_interval"),
                    ("max_out_len", "output_len"),
                    ("request_rate", "request_rate"),
                    ("model", "model"),
                ):
                    if src in fields:
                        settings[dst] = ast.literal_eval(fields[src])
                if "strict_lengths" in fields:
                    settings["strict"] = True
                    settings["input_len"], settings["turn_input_len"] = ast.literal_eval(
                        fields["strict_lengths"]
                    )
    return settings


def _experiment(root, model_abbr, options):
    base = root / "performances"
    if model_abbr is None:
        matches = list(base.glob("*/mtbench_details.jsonl"))
        if len(matches) != 1:
            raise ValueError(f"{root}: 需唯一的 mtbench_details.jsonl，或指定 --model-abbr")
        model_abbr = matches[0].parent.name
    if Path(model_abbr).name != model_abbr or model_abbr == "..":
        raise ValueError("model_abbr 必须是目录名")
    path = base / model_abbr / "mtbench_details.jsonl"
    if not path.is_file():
        raise ValueError(f"缺少多轮明细 {path}")
    settings = _snapshot(root, model_abbr)
    if settings.get("warmup") or model_abbr.endswith("-text") or settings.get("stream") is False:
        logger.warning("跳过预热或非流式目录 %s", root)
        return None
    if not model_abbr.endswith("-stream") and settings.get("stream") is not True:
        raise ValueError(f"{root}: 无法确认 stream=True")
    settings["model_abbr"] = model_abbr
    if model_abbr in ("vllm-multiturn-ids-stream", "vllm-multiturn-stream"):
        settings["history_mode"] = "token_ids" if model_abbr.endswith("-ids-stream") else "text"
    for key, value in options.items():
        if value is not None:
            if key in settings and settings[key] != value:
                raise ValueError(f"{root}: {key} 与配置快照冲突")
            settings[key] = value
    if settings.get("infer_mode") not in MODES:
        raise ValueError(f"{root}: 请指定 --infer-mode")
    if settings.get("history_mode") == "token_ids":
        if settings["infer_mode"] != "every":
            raise ValueError("token_ids 只支持 every")
        settings["strict"] = True
    for k in GROUP:
        if settings.get(k) is not None and not isinstance(settings[k], (str, int, float)):
            raise ValueError(f"{root}: 不支持的分组参数 {k}")
    return path, {k: settings.get(k) for k in GROUP}


def _points(row, path, connections, stack):
    points = row.get("time_points")
    if isinstance(points, dict):
        ref = points.get("__db_ref__")
        name = row.get("db_name")
        if (
            type(ref) is not int
            or not 0 < ref < 2**63
            or not isinstance(name, str)
            or not name
            or Path(name).name != name
        ):
            raise ValueError("invalid_ref")
        if name not in connections:
            db = path.parent / "db_data" / name
            if not db.is_file():
                raise ValueError("missing_db")
            conn = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
            stack.callback(conn.close)
            connections[name] = conn
        record = connections[name].execute("SELECT arr_blob FROM numpy_store WHERE id=?", (ref,)).fetchone()
        if not record:
            raise ValueError("missing_ref")
        if not isinstance(record[0], bytes) or not record[0].startswith(np.lib.format.MAGIC_PREFIX):
            raise ValueError("invalid_points")
        points = np.load(io.BytesIO(record[0]), allow_pickle=False)
    arr = np.asarray(points)
    if (
        arr.ndim != 1
        or arr.size < 2
        or arr.dtype.kind not in "iuf"
        or not np.isfinite(arr).all()
        or (arr[1:] < arr[:-1]).any()
    ):
        raise ValueError("invalid_points")
    return float(arr[0]), float(arr[1]), float(arr[-1])


def _read_rows(path, config):
    """Keep only scalar diagnostics. SQLite IDs are local to a single experiment and DB."""
    rows, fingerprints, connections = {}, {}, {}
    with ExitStack() as stack, path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("%s:%d 无效 JSON，跳过", path, line_no)
                continue
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_no} 明细必须为对象")
            uid, turn = row.get("uuid"), row.get("turn_id")
            if not isinstance(uid, str) or not uid or type(turn) is not int or turn < 0:
                raise ValueError(f"{path}:{line_no} 缺少有效 uuid/turn_id，无法唯一关联")
            key = (uid, turn)
            digest = hashlib.sha256(line.strip().encode()).digest()
            if key in rows:
                logger.warning("%s:%d 重复会话轮次", path, line_no)
                if fingerprints[key] != digest:
                    rows[key] = {
                        "uuid": uid,
                        "turn_id": turn,
                        "turn": turn + 1 if config["infer_mode"] != "last" else "unknown",
                        "success": False,
                        "time_status": "duplicate_conflict",
                    }
                continue
            fingerprints[key] = digest
            extra = row.get("extra_perf_data")
            extra = extra if isinstance(extra, dict) else {}
            check = extra.get("strict_tokens")
            if isinstance(check, dict):
                config["strict"] = True
            output = row.get("output_tokens")
            if type(output) is not int or output < 0:
                output = None
            prompt = extra.get("usage_prompt_tokens") or row.get("input_tokens")
            if type(prompt) is not int or prompt < 0:
                prompt = None
            result = {
                "uuid": uid,
                "turn_id": turn,
                "turn": turn_number(row, config["infer_mode"]) or "unknown",
                "success": row.get("success") is True,
                "time_status": "failed",
                "output_tokens": output,
                "prompt_tokens": prompt,
                "cached_tokens": extra.get("cached_tokens"),
                "usage_prompt_tokens": extra.get("usage_prompt_tokens"),
                "server_request_id": extra.get("server_request_id"),
                "id_status": extra.get("id_status"),
                "attempt": extra.get("attempt"),
                "check": check,
            }
            rows[key] = result
            if result["success"]:
                try:
                    start, first, end = _points(row, path, connections, stack)
                except (ValueError, TypeError, EOFError, OSError, sqlite3.Error) as exc:
                    result["time_status"] = (
                        str(exc)
                        if str(exc) in {"invalid_ref", "missing_db", "missing_ref", "invalid_points"}
                        else "invalid_points"
                    )
                    logger.warning("%s:%d %s", path, line_no, result["time_status"])
                    continue
                result.update(time_status="ok", ttft_ms=(first - start) * 1000, e2el_ms=(end - start) * 1000)
                if type(output) is int and output >= 0:
                    result["has_decode"] = output > 1
                    result["tpot_ms"] = (end - first) * 1000 / (output - 1) if output > 1 else 0.0
    return rows


def _history(row, prev, config):
    """Check replay boundaries before attributing any hits to a previous answer."""
    check = row.pop("check", None)
    strict = config["strict"]
    valid = isinstance(check, dict)
    check = check if valid else {}
    start = check.get("previous_prompt_tokens")
    end = check.get("history_tokens")
    matched = check.get("matched_tokens")
    status = "missing" if strict else "not_checked"
    followup = row["turn_id"] > 0 and config["infer_mode"] != "last"
    if valid:
        passed = (
            check.get("errors") == []
            and matched == end
            and (not followup or (type(end) is int and end > 0 and type(matched) is int))
            and type(row.get("prompt_tokens")) is int
            and type(row.get("output_tokens")) is int
            and check.get("prompt_tokens") == row.get("prompt_tokens")
            and check.get("completion_tokens") == row.get("output_tokens")
        )
        status = "passed" if passed else "failed"
    row.update(
        strict_status=status,
        history_tokens=end,
        matched_tokens=matched,
        id_status=row.get("id_status") or ("present" if row.get("server_request_id") else "missing"),
        stage_status="client_only",
    )
    if followup:
        if not prev:
            row["history_status"] = "missing_turn"
        elif not prev["success"]:
            row["history_status"] = "previous_failed"
        elif prev["time_status"] == row["time_status"] == "ok":
            row["delta_ttft_ms"] = row["ttft_ms"] - prev["ttft_ms"]
    if type(end) is int and end > 0 and type(matched) is int and 0 <= matched <= end:
        row["history_match"] = matched / end
    if not row["success"] or (strict and status != "passed"):
        return
    # Use the same paired service counters as the existing prefix report.
    hits, prompts = row.get("cached_tokens"), row.get("usage_prompt_tokens")
    if valid_cache_counts(hits, prompts):
        row["api_hit_rate"] = hits / prompts
    if not (
        followup
        and config["history_mode"] == "token_ids"
        and prev
        and prev["success"]
        and prev["strict_status"] == "passed"
        and status == "passed"
    ):
        return
    prior = prev.get("prompt_tokens")
    generated = prev.get("output_tokens")
    if not (
        type(prior) is int
        and prior > 0
        and type(generated) is int
        and generated > 0
        and type(end) is int
        and prior + generated == end
        and end <= row["prompt_tokens"]
        and (start is None or start == prior)
    ):
        row["history_status"] = "length_mismatch"
        row["strict_status"] = "failed"
        row.pop("api_hit_rate", None)
        return
    row.update(
        previous_prompt_tokens=prior,
        previous_prompt_source="derived" if start is None else "reported",
        history_status="verified",
    )
    if "api_hit_rate" in row:
        credited = max(0, min(hits, end) - prior)
        row.update(
            prev_answer_hits=credited, prev_answer_tokens=generated, prev_answer_coverage=credited / generated
        )


def _stats(values):
    if not values:
        return None, None, None
    p90, p99 = np.percentile(values, [90, 99])
    return float(np.mean(values)), float(p90), float(p99)


def _aggregate(rows):
    """Pool requests, never repeat-level means or percentiles."""
    summary, slow = [], []
    groups = defaultdict(list)
    sessions = defaultdict(set)
    missing = defaultdict(int)
    for row in rows:
        config = tuple(row[key] for key in GROUP)
        for repeat in (row["repeat_id"], "ALL"):
            groups[repeat, config, row["turn"]].append(row)
            if row["turns"] and row["infer_mode"] != "last":
                sessions[repeat, config].add((row["repeat_id"], row["uuid"]))

    # With variable-length datasets, a missing suffix cannot be distinguished from
    # a shorter conversation. Never invent requests to fill the expected turns.
    for (repeat, config), ids in sessions.items():
        for turn in range(1, config[GROUP.index("turns")] + 1):
            key = repeat, config, turn
            missing[key] = max(0, len(ids) - len(groups[key]))

    def order(key):
        repeat, _, turn = key
        return (repeat == "ALL", repeat, turn == "unknown", turn)

    for repeat, config, turn in sorted(groups, key=order):
        items = groups[repeat, config, turn]
        metrics = dict(zip(GROUP, config))
        metrics.update(
            run_id=rows[0]["run_id"],
            repeat_id=repeat,
            turn=turn,
            requests=len(items),
            success_n=sum(r["success"] for r in items),
            failed_n=sum(r["time_status"] == "failed" for r in items),
            conflict_n=sum(r["time_status"] == "duplicate_conflict" for r in items),
            invalid_time_n=sum(r["success"] and r["time_status"] != "ok" for r in items),
            strict_n=sum(r["strict_status"] == "passed" for r in items),
            strict_failed_n=sum(r["strict_status"] == "failed" for r in items),
            missing_turn_n=missing.get((repeat, config, turn)),
            broken_history_n=sum(r.get("history_status") in ("missing_turn", "previous_failed") for r in items),
            decode_n=sum(bool(r.get("has_decode")) for r in items),
            pd_matched_n=0,
        )
        for metric in ("ttft", "tpot", "e2el"):
            values = [r[metric + "_ms"] for r in items if metric + "_ms" in r]
            metrics[metric + "_n"] = len(values)
            for stat, value in zip(("avg", "p90", "p99"), _stats(values)):
                metrics[f"{metric}_{stat}_ms"] = value
        for name, numerator, denominator, count in (
            ("api_hit_rate", "cached_tokens", "usage_prompt_tokens", "usage_n"),
            ("prev_answer_coverage", "prev_answer_hits", "prev_answer_tokens", "prev_answer_n"),
        ):
            valid = [r for r in items if name in r]
            metrics[count] = len(valid)
            metrics[name] = (
                sum(r[numerator] for r in valid) / sum(r[denominator] for r in valid) if valid else None
            )
        for key in ("prompt_tokens", "output_tokens", "history_match", "delta_ttft_ms"):
            values = [r[key] for r in items if r["success"] and r.get(key) is not None]
            metrics[key + "_avg"] = float(np.mean(values)) if values else None
        metrics["stage_status"] = (
            "client_only" if all(r["stage_status"] == "client_only" for r in items) else "traced"
        )
        metrics["pd_matched_n"] = sum(r["stage_status"] == "ok" for r in items)
        metrics["proxy_n"] = sum(r.get("proxy_ms") is not None for r in items)
        metrics["partial_n"] = sum(r["stage_status"] == "partial" for r in items)
        for key in (
            "p",
            "d_first",
            "p_lookup_wait",
            "yr_get_work",
            "p_forward_device_max",
            "pd_read_union",
            "d_first_forward_device_max",
            "p_unobserved",
            "d_unobserved",
            "p_forward_host",
            "d_first_forward_host",
            "pd_ready",
            "pd_to_forward_gap",
            "p_store_submit",
            "d_store_submit",
            "p_remote_wait",
            "d_lookup_activity",
        ):
            samples = [r[key + "_ms"] for r in items if r.get(key + "_ms") is not None]
            metrics[key + "_avg_ms"] = float(np.mean(samples)) if samples else None
            metrics[key + "_n" if key != "yr_get_work" else "yr_get_n"] = len(samples)
        summary.append(metrics)
        if repeat == "ALL" and metrics["ttft_n"]:
            for row in items:
                if row.get("ttft_ms", -1) >= metrics["ttft_p90_ms"]:
                    deltas = {
                        name + "_delta_ms": row[name + "_ms"] - metrics[name + "_avg_ms"]
                        for name in ("p", "d_first", "p_lookup_wait", "yr_get_work")
                        if row.get(name + "_ms") is not None
                    }
                    slow.append(
                        dict(
                            row,
                            **deltas,
                            turn_p90_ms=metrics["ttft_p90_ms"],
                            turn_p99_ms=metrics["ttft_p99_ms"],
                            ge_p99=int(row["ttft_ms"] >= metrics["ttft_p99_ms"]),
                            delta_vs_turn_avg_ms=row["ttft_ms"] - metrics["ttft_avg_ms"],
                        )
                    )
    return summary, sorted(slow, key=lambda row: -row["ttft_ms"])


def _write(path, records, columns):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def analyze(folders, out, *, run_id, model_abbr=None, logs=None, tp_size=4, **options):
    """Report formal experiments and optionally join same-host serial PD traces."""
    for key in ("concurrency", "turns", "input_len", "turn_input_len", "output_len"):
        if options.get(key) is not None and options[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    for key in ("request_rate", "turn_interval"):
        value = options.get(key)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{key} 必须为非负有限数")
    seen, requests = set(), []
    for repeat, folder in enumerate(folders, 1):
        if not folder or not Path(folder).is_dir():
            logger.warning("第 %d 次输出目录缺失，跳过", repeat)
            continue
        root = Path(folder).resolve()
        if root in seen:
            logger.warning("第 %d 次输出目录重复，跳过 %s", repeat, root)
            continue
        seen.add(root)
        experiment = _experiment(root, model_abbr, options)
        if experiment is None:
            continue
        path, config = experiment
        rows = _read_rows(path, config)
        if not rows:
            logger.warning("%s 没有有效明细记录", path)
            continue
        for uid, turn in sorted(rows):
            row = rows[uid, turn]
            _history(row, rows.get((uid, turn - 1)), config)
            requests.append(dict(run_id=run_id, repeat_id=repeat, experiment=root.name, **config, **row))
        # AISBench rounds in seconds before converting to ms for its whole-run CSV.
        times = [r["ttft_ms"] / 1000 for r in rows.values() if "ttft_ms" in r]
        if times:
            avg, p90, p99 = [round(x, 4) * 1000 for x in _stats(times)]
            print(
                f"repeat={repeat} {root.name} TTFT n={len(times)} avg={avg:.1f} P90={p90:.1f} P99={p99:.1f} ms"
            )
    if not requests:
        raise ValueError("没有可分析的正式流式多轮明细")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if logs:
        if options.get("topology") != "serial" or tp_size < 1:
            raise ValueError("--logs 需要 --topology serial 且 --tp-size 为正整数")
        attach_traces(requests, logs, tp_size, out / "ttft_timeline.html")
    summary, slow = _aggregate(requests)
    columns = [
        "run_id",
        "repeat_id",
        "experiment",
        "uuid",
        "turn_id",
        "turn",
        *GROUP,
        "success",
        "time_status",
        "ttft_ms",
        "delta_ttft_ms",
        "tpot_ms",
        "has_decode",
        "e2el_ms",
        "prompt_tokens",
        "output_tokens",
        "usage_prompt_tokens",
        "cached_tokens",
        "api_hit_rate",
        "strict_status",
        "history_status",
        "history_tokens",
        "matched_tokens",
        "history_match",
        "previous_prompt_tokens",
        "previous_prompt_source",
        "prev_answer_hits",
        "prev_answer_tokens",
        "prev_answer_coverage",
        "server_request_id",
        "id_status",
        "attempt",
        "stage_status",
        *SERVER_COLUMNS,
    ]
    _write(out / "ttft_requests.csv", requests, columns)
    _write(out / "ttft_by_turn.csv", summary, list(summary[0]))
    _write(
        out / "ttft_slow_requests.csv",
        slow,
        columns
        + [
            "turn_p90_ms",
            "turn_p99_ms",
            "ge_p99",
            "delta_vs_turn_avg_ms",
            "p_delta_ms",
            "d_first_delta_ms",
            "p_lookup_wait_delta_ms",
            "yr_get_work_delta_ms",
        ],
    )
    print(
        f"TTFT 报告 {out}，请求 {len(requests)}，有效 {sum('ttft_ms' in r for r in requests)}，慢请求 {len(slow)}"
    )


def main():
    """Run the offline analyzer without loading model code or contacting a service."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        action="append",
        dest="folders",
        required=True,
        type=Path,
        help="含 performances/ 的正式实验目录，每次 repeat 指定一次",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-abbr")
    parser.add_argument("--infer-mode", choices=MODES)
    parser.add_argument("--history-mode", choices=("text", "token_ids"))
    parser.add_argument("--topology", choices=("serial", "layerwise", "direct"))
    parser.add_argument("--logs", action="append", type=Path, help="本次单机串行 PD 采集日志或目录，可重复指定")
    parser.add_argument("--tp-size", type=int, default=4, help="P、D 各自的 TP 数，默认 4")
    parser.add_argument("--model")
    parser.add_argument("--cache-config", help="同组缓存配置的标识")
    parser.add_argument("--strict", action="store_true", default=None)
    parser.add_argument("--warmup-enabled", action="store_true", default=None)
    for key in ("turn-interval", "request-rate"):
        parser.add_argument("--" + key, type=float)
    for key in ("concurrency", "turns", "input-len", "turn-input-len", "output-len"):
        parser.add_argument("--" + key, type=int)
    args = parser.parse_args()
    try:
        analyze(**vars(args))
    except (OSError, ValueError, TypeError, SyntaxError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
