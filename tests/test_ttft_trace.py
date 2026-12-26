# SPDX-License-Identifier: Apache-2.0
"""Verify the single-host trace contract through the analysis CLI."""

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

MS = 1_000_000


def events():
    yield dict(
        event="proxy",
        response_id="cmpl-q",
        p_id="p-random",
        r0=10 * MS,
        p0=20 * MS,
        p1=120 * MS,
        d0=130 * MS,
        d1=190 * MS,
        r1=200 * MS,
    )
    yield dict(event="bind", rid="d-random", p_id="p-random", tokens=256)
    for rank in (0, 1):
        for rid, start in [("p-random", 50), ("d-random", 165), ("d-random", 176)]:
            yield dict(
                event="forward",
                rid=rid,
                rank=rank,
                start_ns=start * MS,
                end_ns=(start + 5 + rank) * MS,
                device_ms=10 + rank,
            )
        yield dict(
            event="pd_read",
            rid="d-random",
            p_id="p-random",
            rank=rank,
            ok=True,
            start_ns=(140 + rank) * MS,
            end_ns=(150 + rank) * MS,
            nbytes=64,
        )
    yield dict(event="lookup", rid="p-random", start_ns=25 * MS, end_ns=45 * MS, hit_tokens=128)
    yield dict(event="store_submit", rid="p-random", start_ns=54 * MS, end_ns=60 * MS, rank=0)
    yield dict(event="prefetch", rid="p-random", instance="S", pf=7)
    yield dict(event="task", instance="S", pf=7, adapter=9, task=8, op="load")
    for instance in ("S", "other"):
        yield dict(
            event="yr_load",
            instance=instance,
            adapter=9,
            task=8,
            sdk_ms=7,
            copy_ms=3,
            loaded_bytes=128,
            start_ns=30 * MS,
            end_ns=40 * MS,
        )


class ReportTest(unittest.TestCase):
    def report(self, logs, ids=("cmpl-q",)):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        details = root / "performances/vllm-multiturn-stream"
        details.mkdir(parents=True)
        (details / "mtbench_details.jsonl").write_text(
            "".join(
                json.dumps(
                    dict(
                        success=True,
                        uuid=str(i),
                        turn_id=0,
                        time_points=[0, 0.21, 0.3],
                        extra_perf_data=dict(server_request_id=rid),
                    )
                )
                + "\n"
                for i, rid in enumerate(ids)
            )
        )
        log = root / "trace.log"
        log.write_text("not a span\n" + "".join("INFO TTFT_TRACE " + json.dumps(row) + "\n" for row in logs))
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve().parents[1] / "ttft_analysis.py"),
                "--run-id",
                "test",
                "--experiment",
                str(root),
                "--infer-mode",
                "every",
                "--topology",
                "serial",
                "--tp-size",
                "2",
                "--logs",
                str(log),
                "--out",
                str(root),
            ],
            check=True,
        )
        with (root / "ttft_requests.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertIn("cmpl-q", (root / "ttft_timeline.html").read_text())
        return rows

    def test_exact_ids_overlap_dedup_and_first_decode(self):
        data = list(events())
        row, missing = self.report(list(reversed(data)) + data, ("cmpl-q", "no-match"))
        self.assertEqual(row["stage_status"], "ok")
        self.assertEqual(float(row["edge_ms"]), 20)
        self.assertEqual(float(row["proxy_self_ms"]), 30)
        self.assertEqual(sum(float(row[k]) for k in ("proxy_self_ms", "edge_ms", "p_ms", "d_first_ms")), 210)
        self.assertEqual(float(row["p_forward_host_ms"]), 6)
        self.assertEqual(float(row["d_first_forward_host_ms"]), 6)
        self.assertEqual(float(row["p_forward_device_max_ms"]), 11)
        self.assertEqual(float(row["pd_read_union_ms"]), 11)
        self.assertEqual(float(row["pd_read_work_ms"]), 20)
        self.assertEqual(int(row["pd_read_bytes"]), 128)
        self.assertEqual(float(row["p_store_submit_ms"]), 6)
        self.assertEqual(float(row["yr_get_work_ms"]), 7)
        self.assertEqual(int(row["yr_loaded_bytes"]), 128)
        self.assertEqual(float(row["p_unobserved_ms"]), 70)
        self.assertEqual(float(row["d_unobserved_ms"]), 43)
        self.assertEqual(missing["stage_status"], "missing_proxy")
        self.assertEqual(missing["pd_read_union_ms"], "")

    def test_ambiguous_ids_invalid_clocks_and_missing_ranks(self):
        data = list(events())
        (row,) = self.report(data + [dict(data[1], rid="different")])
        self.assertEqual(row["stage_status"], "ambiguous")
        self.assertEqual(row["d_first_forward_host_ms"], "")
        (row,) = self.report([dict(data[0], r1=999 * MS)])
        self.assertEqual(row["stage_status"], "boundary_error")
        self.assertEqual(row["edge_ms"], "")
        (row,) = self.report([e for e in data if e.get("rank") != 1])
        self.assertEqual(row["stage_status"], "partial")
        self.assertEqual(row["pd_read_ranks"], "1")

    def test_arrival_windows_and_store_crossing_first_sse(self):
        data = list(events())
        data[1]["ts_ns"] = 135 * MS
        for rank in (0, 1):
            data.append(
                dict(
                    event="pd_task",
                    rid="d-random",
                    p_id="p-random",
                    rank=rank,
                    queued_ns=136 * MS,
                    start_ns=138 * MS,
                    end_ns=(154 + rank) * MS,
                    ready=True,
                    ok=True,
                )
            )
        data.extend(
            [
                dict(
                    event="device_transfer",
                    rid="p-random",
                    worker_instance=1,
                    direction="D2H",
                    transfer_key="p#1",
                    start_ns=58 * MS,
                    end_ns=160 * MS,
                    device_ms=35,
                ),
                dict(
                    event="device_transfer",
                    rid="d-random",
                    worker_instance=1,
                    direction="D2H",
                    transfer_key="d#2",
                    start_ns=210 * MS,
                    end_ns=220 * MS,
                    device_ms=8,
                ),
            ]
        )
        (row,) = self.report(data)
        self.assertEqual(float(row["pd_ready_ms"]), 20)
        self.assertEqual(float(row["pd_to_forward_gap_ms"]), 10)
        self.assertEqual(float(row["p_d2h_pd_read_overlap_ms"]), 11)
        self.assertEqual(float(row["p_d2h_ms"]), 35)
        self.assertEqual(row["d_d2h_ms"], "")
        self.assertEqual(float(row["d_after_forward_ms"]), 19)
        self.assertEqual(float(row["p_before_forward_ms"]), 30)


@unittest.skipUnless(importlib.util.find_spec("ais_bench"), "requires AISBench")
class ResponseIdTest(unittest.IsolatedAsyncioTestCase):
    async def test_stream_identity_is_independent_of_usage(self):
        from ais_bench.benchmark.models.output import RequestOutput
        from aisbench_cache_chat import CacheUsageChat

        model = CacheUsageChat(path="mock", model="mock", generation_kwargs={}, stream=True)
        o = RequestOutput(True)
        await model.parse_stream_response({"id": "chatcmpl-1", "choices": []}, o)
        await model.parse_stream_response({"usage": {"completion_tokens": 4}, "choices": []}, o)
        self.assertEqual(o.extra_perf_data["server_request_id"], "chatcmpl-1")
        await model.parse_stream_response({"id": "chatcmpl-2", "choices": []}, o)
        self.assertEqual(o.extra_perf_data["id_status"], "id_conflict")
        self.assertIsNone(o.extra_perf_data["server_request_id"])
