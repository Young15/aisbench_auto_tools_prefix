# SPDX-License-Identifier: Apache-2.0
"""Offline join for the single-host Qwen3 serial PD proxy and MooncakeConnectorV1."""

import json
import logging
import math
from collections import Counter, defaultdict

logger = logging.getLogger(__name__)
MS = 1_000_000
LEG_FIELDS = (
    "before_forward_ms",
    "after_forward_ms",
    "lookup_activity_ms",
    "lookup_wait_ms",
    "remote_wait_ms",
    "store_submit_ms",
    "h2d_ms",
    "d2h_ms",
    "hit_tokens",
    "external_tokens",
    "retrieve_selected",
    "unobserved_ms",
    "overlap_ms",
    "observed_ms",
    "lookup_status",
    "d2h_window_ms",
    "h2d_window_ms",
    "yr_get_work_ms",
    "host_copy_work_ms",
    "yr_loaded_bytes",
    "yr_exist_work_ms",
    "prefetch_ms",
    "l1_keys",
    "l2_keys",
    "prefetch_wait_ms",
    "prefetch_lookup_ms",
    "prefetch_plan_ms",
    "prefetch_load_ms",
    "prefetch_finish_ms",
    "yr_load_queue_ms",
    "yr_requested_bytes",
    "trace_errors",
)
SERVER_COLUMNS = (
    "proxy_ms",
    "edge_ms",
    "proxy_self_ms",
    "p_ms",
    "d_first_ms",
    "p_id",
    "d_id",
    "p_forward_host_ms",
    "p_forward_device_max_ms",
    "p_forward_ranks",
    "d_first_forward_host_ms",
    "d_first_forward_device_max_ms",
    "d_first_forward_ranks",
    "pd_read_union_ms",
    "p_d2h_pd_read_overlap_ms",
    "pd_read_work_ms",
    "pd_read_ranks",
    "pd_read_bytes",
    "pd_task_union_ms",
    "pd_ready_ms",
    "pd_to_forward_gap_ms",
    "pd_queue_max_ms",
    "p_run_to_output_ms",
    "h2d_ms",
    "yr_get_work_ms",
    "host_copy_work_ms",
    "yr_loaded_bytes",
    *(leg + "_" + key for leg in ("p", "d") for key in LEG_FIELDS),
)


def _records(paths):
    """Deduplicate copies of the same structured record, independent of log order."""
    files = set()
    for path in paths:
        if path.is_file():
            files.add(path.resolve())
        elif path.is_dir():
            files.update(
                p.resolve()
                for p in path.rglob("*")
                if p.is_file() and p.suffix in (".log", ".txt", ".jsonl", ".out")
            )
        else:
            raise ValueError(f"找不到日志 {path}")
    decoder = json.JSONDecoder()
    seen = set()
    for path in sorted(files):
        with path.open(encoding="utf-8", errors="replace") as source:
            for number, line in enumerate(source, 1):
                _, marker, payload = line.partition("TTFT_TRACE ")
                if not marker:
                    continue
                try:
                    record, _ = decoder.raw_decode(payload.lstrip())
                    if not isinstance(record, dict) or not isinstance(record.get("event"), str):
                        raise ValueError
                    if any(
                        isinstance(v, (list, dict)) or isinstance(v, float) and not math.isfinite(v)
                        for v in record.values()
                    ):
                        raise ValueError
                except ValueError:
                    logger.warning("%s:%d 无效 TTFT_TRACE", path.name, number)
                    continue
                identity = json.dumps(record, sort_keys=True)
                if identity not in seen:
                    seen.add(identity)
                    yield record


class TraceIndex:
    """Join on IDs emitted by the participants, never by timestamp or ID suffix."""

    def __init__(self, paths):
        self.proxies = defaultdict(list)
        self.bindings = defaultdict(list)
        self.engine = defaultdict(list)
        self.tasks = defaultdict(list)
        self.prefetch = defaultdict(list)
        for e in _records(paths):
            name = e["event"]
            if name == "proxy":
                self.proxies[e.get("response_id")].append(e)
            elif name == "bind":
                self.bindings[e.get("p_id")].append(e)
                self.engine[e.get("rid")].append(e)
            elif name in ("task", "prefetch_done"):
                self.prefetch[e.get("instance"), e.get("pf")].append(e)
            elif name in ("yr_load", "yr_lookup"):
                self.tasks[e.get("instance"), e.get("adapter"), e.get("task"), name].append(e)
            elif e.get("rid"):
                self.engine[e["rid"]].append(e)
        if not self.proxies:
            logger.warning("未发现 TTFT_TRACE proxy 事件，保留客户端数据")

    def lookup_details(self, rid):
        events = list(self.engine[rid])
        for link in self.engine[rid]:
            if link["event"] != "prefetch":
                continue
            instance = link["instance"]
            for task in self.prefetch[instance, link["pf"]]:
                if task["event"] == "prefetch_done":
                    events.append(task)
                else:
                    key = instance, task["adapter"], task["task"], "yr_" + task["op"]
                    events.extend(self.tasks[key])
        return events


def _span(e):
    start, end = e["start_ns"], e["end_ns"]
    if not (type(start) is int and type(end) is int and 0 <= start <= end):
        raise ValueError("invalid interval")
    return start, end


def _union(intervals):
    """Return the width of the union of half-open intervals, in milliseconds."""
    right = total = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, right))
        right = max(end, right)
    return total / MS


def _rank_max(events):
    """Maximum of per-rank device work sums. Device durations have no host origin."""
    totals = defaultdict(float)
    for e in events:
        duration = e.get("device_ms")
        if duration is None or not math.isfinite(duration) or duration < 0:
            return None
        totals[e["worker_instance"] if "worker_instance" in e else e["rank"]] += duration
    return max(totals.values(), default=None)


def _leg(row, leg, events, low, high, tp, bars):
    """Only host intervals inside this leg can reduce its uncovered time."""
    groups = defaultdict(list)
    used = []
    row[leg + "_trace_errors"] = sum(e.get("ok") is False for e in events)
    for e in events:
        if e.get("event") == "device_transfer" and not low <= e["start_ns"] < high:
            # Later decode stores belong to throughput analysis, not the first SSE.
            continue
        groups[e["event"]].append(e)

    def activity(label, intervals, *, diagnostic=False):
        clipped = [(max(low, s), min(high, t)) for s, t in intervals if t > low and s < high]
        if clipped:
            bars.append((leg.upper() + " " + label, clipped, diagnostic))
            if not diagnostic:
                used.extend(clipped)
            return _union(clipped)
        return None

    lookup = groups["lookup"]
    if lookup:
        row[leg + "_lookup_activity_ms"] = activity("Lookup", map(_span, lookup))
        if all("first_check_ns" in e for e in lookup):
            waits = [(e["first_check_ns"], e["end_ns"]) for e in lookup if e["first_check_ns"] is not None]
            if all(low <= s <= t <= high for s, t in waits):
                row[leg + "_lookup_wait_ms"] = _union(waits)
        if len(lookup) == 1:
            row[leg + "_hit_tokens"] = lookup[0]["hit_tokens"]
            row[leg + "_lookup_status"] = lookup[0].get("status")
    if len(groups["allocation"]) == 1:
        alloc = groups["allocation"][0]
        row[leg + "_external_tokens"] = alloc["external_tokens"]
        row[leg + "_retrieve_selected"] = alloc["retrieve"]
    for name, label, key in (
        ("retrieve", "Retrieve observed", "remote_wait_ms"),
        ("store_submit", "Store submit", "store_submit_ms"),
    ):
        row[leg + "_" + key] = activity(label, map(_span, groups[name]))
    for direction in ("H2D", "D2H"):
        transfers = [e for e in groups["device_transfer"] if e["direction"] == direction]
        key = leg + "_" + direction.lower()
        row[key + "_ms"] = _rank_max(transfers)
        row[key + "_window_ms"] = activity(direction + " callback", map(_span, transfers), diagnostic=True)
    for name, label, fields in (
        ("yr_lookup", "Exist task", {"sdk_ms": "yr_exist_work_ms"}),
        (
            "yr_load",
            "Load task",
            {"sdk_ms": "yr_get_work_ms", "copy_ms": "host_copy_work_ms", "loaded_bytes": "yr_loaded_bytes"},
        ),
    ):
        tasks = groups[name]
        if tasks:
            activity(label, map(_span, tasks), diagnostic=True)
            for src, dst in fields.items():
                row[leg + "_" + dst] = sum(t[src] for t in tasks)
    if groups["yr_load"]:
        for key, source in (("yr_load_queue_ms", "queue_ms"), ("yr_requested_bytes", "requested_bytes")):
            if all(source in t for t in groups["yr_load"]):
                row[leg + "_" + key] = sum(t[source] for t in groups["yr_load"])
    if groups["prefetch_done"]:
        for k in ("wait_ms", "lookup_ms", "plan_ms", "load_ms", "finish_ms"):
            row[leg + "_prefetch_" + k] = sum(e[k] for e in groups["prefetch_done"])
        for key in ("l1_keys", "l2_keys"):
            row[leg + "_" + key] = sum(e[key] for e in groups["prefetch_done"])
        row[leg + "_prefetch_ms"] = sum(
            e[k]
            for e in groups["prefetch_done"]
            for k in ("wait_ms", "lookup_ms", "plan_ms", "load_ms", "finish_ms")
        )

    # D may have many decode forwards. Select its earliest real computation per rank.
    forwards = []
    ranks = set()
    for e in sorted(groups["forward"], key=_span):
        s, t = _span(e)
        if s < low or t > high or (leg == "d" and e["rank"] in ranks):
            continue
        ranks.add(e["rank"])
        forwards.append(e)
    prefix = "p_forward" if leg == "p" else "d_first_forward"
    row[prefix + "_ranks"] = len(ranks)
    row[prefix + "_host_ms"] = activity("Forward host", map(_span, forwards))
    row[prefix + "_device_max_ms"] = _rank_max(forwards)
    complete = ranks == set(range(tp)) and row[prefix + "_device_max_ms"] is not None
    if forwards:
        row[leg + "_before_forward_ms"] = (min(e["start_ns"] for e in forwards) - low) / MS
        row[leg + "_after_forward_ms"] = (high - max(e["end_ns"] for e in forwards)) / MS
    if leg == "d":
        reads = [
            e
            for e in groups["pd_read"]
            if e["p_id"] == row["p_id"] and low <= _span(e)[0] <= e["end_ns"] <= high
        ]
        ok = [e for e in reads if e["ok"]]
        row["pd_read_ranks"] = len({e["rank"] for e in ok})
        if reads:
            row["pd_read_union_ms"] = activity("Mooncake read", map(_span, reads))
            row["pd_read_work_ms"] = sum(e["end_ns"] - e["start_ns"] for e in reads) / MS
            row["pd_read_bytes"] = sum(e["nbytes"] for e in ok)
        # This outer window includes queueing, setup, read and optional reformat.
        tasks = [e for e in groups["pd_task"] if e["p_id"] == row["p_id"]]
        row["pd_task_union_ms"] = activity(
            "PD queue + receive", [(e["queued_ns"], e["end_ns"]) for e in tasks], diagnostic=True
        )
        if tasks:
            row["pd_queue_max_ms"] = max(e["start_ns"] - e["queued_ns"] for e in tasks) / MS
            ready = [e for e in tasks if e["ready"] and e["ok"]]
            binds = groups["bind"]
            if {e["rank"] for e in ready} == set(range(tp)) and binds:
                last_ready = max(e["end_ns"] for e in ready)
                bound = binds[0]["ts_ns"]
                if low <= bound <= last_ready <= high:
                    row["pd_ready_ms"] = (last_ready - bound) / MS
                    if forwards:
                        gap = min(e["start_ns"] for e in forwards) - last_ready
                        if gap >= 0:
                            row["pd_to_forward_gap_ms"] = gap / MS
        complete &= (
            {e["rank"] for e in ok} == set(range(tp)) and len(ok) == len(reads) and all(e["ok"] for e in tasks)
        )
    covered = _union(used)
    row[leg + "_observed_ms"] = covered
    row[leg + "_unobserved_ms"] = max(0, (high - low) / MS - covered)
    row[leg + "_overlap_ms"] = max(0, sum(e - s for s, e in used) / MS - covered)
    return complete


def _join(row, index, tp, bars):
    identity = row.get("server_request_id")
    if row.get("id_status") == "id_conflict":
        return "ambiguous"
    if not identity:
        return "missing_id"
    proxies = index.proxies[identity]
    if not proxies:
        return "missing_proxy"
    if len(proxies) != 1:
        return "ambiguous"
    proxy = proxies[0]
    if proxy.get("retried"):
        return "retried"
    points = [proxy[k] for k in ("r0", "p0", "p1", "d0", "d1", "r1")]
    if not all(type(x) is int and x > 0 for x in points) or points != sorted(points):
        return "boundary_error"
    r0, p0, p1, d0, d1, r1 = points
    proxy_ms = (r1 - r0) / MS
    if proxy_ms > row["ttft_ms"] + 1e-6:
        return "boundary_error"
    row.update(
        proxy_ms=proxy_ms,
        edge_ms=max(0, row["ttft_ms"] - proxy_ms),
        proxy_self_ms=(p0 - r0 + d0 - p1 + r1 - d1) / MS,
        p_ms=(p1 - p0) / MS,
        d_first_ms=(d1 - d0) / MS,
    )
    bars.extend(
        [("Proxy", [(r0, r1)], False), ("P HTTP", [(p0, p1)], False), ("D first SSE", [(d0, d1)], False)]
    )
    p = proxy.get("p_id")
    if not p:
        return "missing_p_id"
    row["p_id"] = p
    ready = _leg(row, "p", index.lookup_details(p), p0, p1, tp, bars)
    for name in ("h2d_ms", "yr_get_work_ms", "host_copy_work_ms", "yr_loaded_bytes"):
        row[name] = row.get("p_" + name)
    links = index.bindings[p]
    if not links:
        return "missing_bind"
    if len(links) != 1:
        return "ambiguous"
    row["d_id"] = links[0]["rid"]
    if row["d_id"] == p or not row["d_id"]:
        return "ambiguous"
    d_events = index.lookup_details(row["d_id"])
    d_ready = _leg(row, "d", d_events, d0, d1, tp, bars)
    # This callback window bounds asynchronous Store activity. It is not DMA occupancy.
    stores = [
        _span(e)
        for e in index.engine[p]
        if e["event"] == "device_transfer" and e["direction"] == "D2H" and p0 <= e["start_ns"] < p1
    ]
    if stores:
        tails = [(max(s, p1), min(t, r1)) for s, t in stores if t > p1]
        if tails:
            bars.append(("P D2H tail", tails, True))
        reads = [
            _span(e)
            for e in d_events
            if e["event"] == "pd_read" and e["p_id"] == p and d0 <= e["start_ns"] <= e["end_ns"] <= d1
        ]
        if reads:
            row["p_d2h_pd_read_overlap_ms"] = _union(
                (max(s, a), min(t, b)) for s, t in stores for a, b in reads if max(s, a) < min(t, b)
            )
    if row["p_trace_errors"] or row["d_trace_errors"]:
        return "partial"
    return "ok" if ready and d_ready else "partial"


def attach_traces(rows, paths, tp_size, output):
    """Enrich rows in place, leaving client measurements intact on missing evidence."""
    index = TraceIndex(paths)
    counts = Counter(r.get("server_request_id") for r in rows if r["success"])
    diagrams = []
    for row in rows:
        bars = []
        if row["time_status"] != "ok":
            row["stage_status"] = "invalid_client"
        elif row.get("server_request_id") and counts[row["server_request_id"]] != 1:
            row["stage_status"] = "ambiguous"
        else:
            try:
                result = row.copy()
                status = _join(result, index, tp_size, bars)
                row.update(result, stage_status=status)
            except (KeyError, TypeError, ValueError, OverflowError):
                row["stage_status"] = "malformed_trace"
                bars = []
        diagrams.append((row, bars))
    _timeline(output, diagrams)


def _timeline(path, diagrams):
    """Draw the selected request on the proxy's monotonic axis. Never invent device timestamps."""

    def compact(row, bars):
        fields = (
            "uuid",
            "turn",
            "repeat_id",
            "server_request_id",
            "stage_status",
            "ttft_ms",
            "edge_ms",
            "proxy_self_ms",
            "p_ms",
            "d_first_ms",
            "p_forward_device_max_ms",
            "d_first_forward_device_max_ms",
            "pd_read_union_ms",
            "p_unobserved_ms",
            "d_unobserved_ms",
            "p_h2d_ms",
            "d_h2d_ms",
            "p_d2h_ms",
            "d_d2h_ms",
            "pd_ready_ms",
            "pd_to_forward_gap_ms",
            "p_d2h_pd_read_overlap_ms",
            "yr_loaded_bytes",
            "yr_get_work_ms",
        )
        view = {k: row.get(k) for k in fields}
        if bars:
            origin = bars[0][1][0][0]
            view["bars"] = [
                [
                    label,
                    [(round((s - origin) / MS, 5), round((e - s) / MS, 5)) for s, e in intervals],
                    diag,
                    _union(intervals),
                ]
                for label, intervals, diag in bars
            ]
        return view

    data = [compact(r, b) for r, b in sorted(diagrams, key=lambda pair: -pair[0].get("ttft_ms", 0))]
    payload = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    path.write_text(
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>1P1D · 单轮 TTFT</title>
<style>
body{margin:3% auto;padding:0 22px;max-width:1120px;font:15px/1.6 system-ui;color:#152b44;background:#f5f8fc}
h1{font-size:25px}p{color:#506779}select{max-width:100%;padding:9px}section{background:white;padding:18px;border-radius:12px;margin-top:16px}
.line{display:grid;grid-template-columns:156px 1fr 90px;align-items:center;min-height:32px;font-size:13px}
.lane{height:17px;position:relative;background:repeating-linear-gradient(90deg,#edf1f5 0 1px,transparent 1px 10%)}
i{position:absolute;top:0;height:100%;border-radius:3px;min-width:1px}b{text-align:right;font-variant-numeric:tabular-nums}
#stats{display:flex;flex-wrap:wrap;gap:12px}#stats span{padding:8px 12px;background:#edf4fb;border-radius:6px}
#id{overflow-wrap:anywhere}small{color:#53667c}
</style>
<h1>单机 1P1D · 单轮 TTFT</h1><label>按客户端 TTFT 降序选择请求 <select id="pick"></select></label>
<section><strong id="id"></strong><p id="account"></p><div id="chart"></div>
<small>横轴为代理入口至转发首条 SSE，单位 ms。悬停查看各段起止。蓝色为 P，绿色为 D，橙色为同步 Store 提交，灰色为诊断区间。D2H 回调窗口含排队和等待，交叠不代表设备争用。同行各 Rank 取并集，跨行可能重叠。</small></section>
<section><div id="stats"></div><p>Forward 主机条带只覆盖调用窗口。设备 Event 按 Rank 累计后取最大值，不定位到主机时间轴。H2D/D2H 包含搬运内核。异步写入、子项和设备时间不再加到 TTFT。</p>
<small>未覆盖表示主机条带以外的时间，可能包含设备执行、调度或网络。缺项显示 —。首包按 AISBench 事件定义，可能为空内容。</small></section>
<script>
const data="""
        + payload
        + """;
const el=id=>document.getElementById(id), f=n=>n==null?'—':n.toFixed(2);
const pick=el('pick');
data.forEach((r,i)=>pick.add(new Option(f(r.ttft_ms)+' ms · repeat '+r.repeat_id+' · 轮 '+r.turn+' · '+r.uuid,i)));
function show(){
 const r=data[pick.selectedIndex];
 el('id').textContent=(r.server_request_id||'未获取响应 ID')+' · '+r.stage_status;
 el('account').textContent='TTFT '+f(r.ttft_ms)+' ms ｜ 客户端与链路余量 '+f(r.edge_ms)+' ｜ 代理自身 '+f(r.proxy_self_ms)+' ｜ P '+f(r.p_ms)+' ｜ D 至首包 '+f(r.d_first_ms);
 const chart=el('chart');chart.replaceChildren();
 const total=r.bars?.[0][1][0][1]||1;
 for(const [name,intervals,diag,duration] of r.bars||[]){
   const row=document.createElement('div'),lane=document.createElement('div'),num=document.createElement('b');
   row.className='line';lane.className='lane';num.textContent=f(duration);
   for(const [start,len] of intervals){
     const bar=document.createElement('i');bar.style.left=start/total*100+'%';bar.style.width=len/total*100+'%';
     bar.style.background=diag?'#93a4b2':name.includes('Store')?'#d67522':name==='Proxy'?'#243c54':name.startsWith('P ')?'#3176c5':'#008778';
     bar.title=f(start)+' – '+f(start+len)+' ms';lane.append(bar);
   }
   row.append(name,lane,num);chart.append(row);
 }
 el('stats').replaceChildren();
 for(const [name,key] of Object.entries({'P Forward 设备':'p_forward_device_max_ms','Mooncake 读并集':'pd_read_union_ms','D 首次 Forward 设备':'d_first_forward_device_max_ms','D 授权至接收就绪':'pd_ready_ms','就绪至 D 首次调用':'pd_to_forward_gap_ms','P 写回回调窗口与 PD 读交叠':'p_d2h_pd_read_overlap_ms','P 未覆盖':'p_unobserved_ms','D 未覆盖':'d_unobserved_ms','P Get 累计':'yr_get_work_ms','P H2D':'p_h2d_ms','P D2H':'p_d2h_ms','D H2D':'d_h2d_ms','D D2H':'d_d2h_ms'})){
   const tag=document.createElement('span');tag.textContent=name+'  '+f(r[key])+' ms';el('stats').append(tag);
 }
}
pick.onchange=show;show();
</script></html>""",
        encoding="utf-8",
    )
