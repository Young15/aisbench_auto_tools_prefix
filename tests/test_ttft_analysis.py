# SPDX-License-Identifier: Apache-2.0
"""Offline CSV contract for AISBench multi-turn results."""

import csv
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import aisbench_test as wrapper

SCRIPT = Path(__file__).resolve().parents[1] / "ttft_analysis.py"
CHAT = "vllm-multiturn-stream"
IDS = "vllm-multiturn-ids-stream"


def request(uid, turn, points, **fields):
    row = {
        "uuid": uid,
        "turn_id": turn,
        "success": True,
        "time_points": points,
        "input_tokens": 100,
        "output_tokens": 4,
        "prediction": "private message",
    }
    row.update(fields)
    return row


class TTFTTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "reports"

    def experiment(self, name, rows, model=CHAT, config=None):
        root = self.root / name
        path = root / "performances" / model
        path.mkdir(parents=True)
        (path / "mtbench_details.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
        if config:
            (root / "configs").mkdir()
            (root / "configs/run.py").write_text(config, encoding="utf-8")
        return root

    def analyze(self, *folders, options=(), ok=True):
        cmd = [sys.executable, "-B", str(SCRIPT), "--run-id", "trial", "--out", str(self.out)]
        for folder in folders:
            cmd.extend(["--experiment", str(folder)])
        result = subprocess.run(cmd + list(options), text=True, capture_output=True, check=False)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                {p.name for p in self.out.iterdir()},
                {"ttft_requests.csv", "ttft_by_turn.csv", "ttft_slow_requests.csv"},
            )
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def read(self, table):
        with (self.out / f"ttft_{table}.csv").open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def test_repeat_weighting_slow_ties_and_turn_order(self):
        rows = [
            request("a", 1, [1, 1.25, 1.625]),
            request("a", 0, [0, 0.125, 0.25], extra_perf_data={"cached_tokens": 0, "usage_prompt_tokens": 10}),
            request("b", 0, [0, 0.25], extra_perf_data={"cached_tokens": 30, "usage_prompt_tokens": 30}),
        ]
        first = self.experiment("first", rows)
        second = self.experiment("second", [request("a", 0, [0, 0.25], output_tokens=1)])
        result = self.analyze(first, second, first, options=["--infer-mode", "every"])
        self.assertIn("重复", result.stderr)
        items = self.read("requests")
        self.assertEqual(len(items), 4)
        self.assertNotIn("private message", str(items))
        self.assertEqual(items[0]["stage_status"], "client_only")
        self.assertEqual(items[0]["p_ms"], "")
        followup = next(x for x in items if x["turn"] == "2")
        self.assertEqual(float(followup["delta_ttft_ms"]), 125)
        self.assertEqual(float(followup["tpot_ms"]), 125)
        last = next(x for x in items if x["repeat_id"] == "2")
        self.assertEqual(float(last["tpot_ms"]), 0)
        self.assertEqual(last["delta_ttft_ms"], "")
        by_turn = self.read("by_turn")
        self.assertEqual(len(by_turn), 5)
        summary = next(x for x in by_turn if x["repeat_id"] == "ALL" and x["turn"] == "1")
        self.assertAlmostEqual(float(summary["ttft_avg_ms"]), 625 / 3, places=5)
        self.assertEqual(float(summary["api_hit_rate"]), 0.75)
        self.assertEqual(summary["usage_n"], "2")
        slow = self.read("slow_requests")
        self.assertEqual(len(slow), 3)
        self.assertTrue(all(float(x["ttft_ms"]) == 250 for x in slow))

    def test_sqlite_replay_strict_coverage_and_failure(self):
        def usage(prompt, hits, history, matched):
            return {
                "usage_prompt_tokens": prompt,
                "cached_tokens": hits,
                "strict_tokens": {
                    "errors": [],
                    "prompt_tokens": prompt,
                    "completion_tokens": 4,
                    "history_tokens": history,
                    "matched_tokens": matched,
                },
            }

        rows = [
            request("a", 0, {"__db_ref__": 1}, db_name="x.db", extra_perf_data=usage(100, 0, None, None)),
            request("a", 1, [0, 0.2], input_tokens=120, extra_perf_data=usage(120, 102, 104, 104)),
            request("a", 2, [0, 0.3], input_tokens=140, extra_perf_data=usage(140, 80, 124, 110)),
        ]
        root = self.experiment("ids", rows, IDS)
        folder = root / "performances" / IDS / "db_data"
        folder.mkdir()
        buf = io.BytesIO()
        np.save(buf, [10, 10.125, 10.25], allow_pickle=False)
        with sqlite3.connect(folder / "x.db") as db:
            db.execute("CREATE TABLE numpy_store(id INTEGER PRIMARY KEY,arr_blob BLOB)")
            db.execute("INSERT INTO numpy_store VALUES (1,?)", (buf.getvalue(),))
        self.analyze(root, options=["--infer-mode", "every", "--history-mode", "token_ids"])
        first, second, third = self.read("requests")
        self.assertEqual(float(first["ttft_ms"]), 125)
        self.assertEqual(second["previous_prompt_source"], "derived")
        self.assertEqual(float(second["prev_answer_coverage"]), 0.5)
        self.assertEqual(third["strict_status"], "failed")
        self.assertEqual(third["api_hit_rate"], "")
        self.assertEqual(float(third["ttft_ms"]), 300)

    def test_invalid_and_missing_timing_never_become_zero(self):
        missing = request("a", 0, {"__db_ref__": 1}, db_name="missing.db")
        rows = [
            missing,
            missing,
            request("b", 0, [1, 0]),
            request("c", 0, [0]),
            request("d", 0, [0, float("nan")]),
            request("e", 0, [0, 0.1], success=False),
            request("f", 0, [0, 0.3]),
            request("f", 0, [0, 0.2]),
            request("e", 1, [0, 0.4]),
            request("g", 2, [0, 0.5]),
        ]
        root = self.experiment("damaged", rows)
        self.analyze(root, options=["--infer-mode", "every"])
        self.assertFalse(list(root.rglob("*.db")))
        results = self.read("requests")
        self.assertEqual(len(results), 8)
        self.assertEqual(sum(bool(r["ttft_ms"]) for r in results), 2)
        self.assertIn("duplicate_conflict", [r["time_status"] for r in results])
        self.assertTrue(all(not r["delta_ttft_ms"] for r in results))
        self.assertTrue(all(r["turn"] != "1" for r in self.read("slow_requests")))

    def test_configs_are_read_as_data_and_split_modes(self):
        def snapshot(mode, path="dialogues.jsonl", interval=1):
            return (
                f"raise RuntimeError('must never execute')\n"
                f"datasets=[dict(path='{path}', infer_cfg=dict(inferencer=dict(infer_mode='{mode}')))]\n"
                f"models=[dict(abbr='{CHAT}',stream=True,batch_size=2,turn_interval={interval})]\n"
            )

        rows = [request("a", 0, [0, 0.1])]
        gt = self.experiment("gt", rows, config=snapshot("every_with_gt"))
        gt2 = self.experiment("gt2", rows, config=snapshot("every_with_gt", interval=2))
        warm = self.experiment("warm", rows, config=snapshot("every", "warmup.jsonl"))
        text = self.experiment("text", rows, "vllm-multiturn-text")
        self.analyze(gt, gt2, warm, text)
        self.assertEqual(len(self.read("requests")), 2)
        self.assertEqual(len([r for r in self.read("by_turn") if r["repeat_id"] == "ALL"]), 2)
        self.assertEqual(self.read("requests")[0]["infer_mode"], "every_with_gt")
        self.analyze(text, ok=False)

    def test_stopped_session_has_missing_turns_but_no_phantom_requests(self):
        root = self.experiment("fail", [request("a", 0, [], success=False)])
        self.analyze(root, options=["--infer-mode", "every", "--turns", "3"])
        self.assertEqual(len(self.read("requests")), 1)
        self.assertFalse(self.read("slow_requests"))
        summary = [r for r in self.read("by_turn") if r["repeat_id"] == "ALL"]
        self.assertEqual([r["missing_turn_n"] for r in summary], ["0", "1", "1"])
        self.assertTrue(all(r["ttft_avg_ms"] == "" for r in summary))

    def test_inconsistent_history_does_not_contribute_hits(self):
        extra = {
            "usage_prompt_tokens": 120,
            "cached_tokens": 65,
            "strict_tokens": {
                "prompt_tokens": 120,
                "completion_tokens": 4,
                "history_tokens": 105,
                "matched_tokens": 105,
                "errors": [],
            },
        }
        root = self.experiment(
            "mismatch",
            [
                request(
                    "a",
                    0,
                    [0, 0.1],
                    extra_perf_data={
                        "usage_prompt_tokens": 100,
                        "cached_tokens": 0,
                        "strict_tokens": {"prompt_tokens": 100, "completion_tokens": 4, "errors": []},
                    },
                ),
                request("a", 1, [1, 1.5], input_tokens=120, extra_perf_data=extra),
            ],
            IDS,
        )
        self.analyze(root, options=["--infer-mode", "every"])
        followup = self.read("requests")[1]
        self.assertEqual(followup["history_status"], "length_mismatch")
        self.assertEqual(followup["api_hit_rate"], "")
        self.assertEqual(float(followup["ttft_ms"]), 500)

    def test_last_is_actual_history_length(self):
        folder = self.experiment(
            "last",
            [request("a", 0, [0, 0.1], input=[{"role": "user"}, {"role": "assistant"}, {"role": "user"}])],
        )
        self.analyze(folder, options=["--infer-mode", "last"])
        self.assertEqual(self.read("requests")[0]["turn"], "2")

    def test_wrapper_runs_only_on_formal_stream_repeats(self):
        args = wrapper.parse_arguments(
            ["--turns", "3", "--repeat", "2", "--no_prefix_metrics"] + ["--ttft_out", str(self.out)]
        )
        rows = [request("a", 0, [0, 0.125])]
        runs = [self.experiment(str(i), rows) for i in range(3)]
        with (
            patch.object(wrapper, "run_logged", side_effect=runs),
            patch.object(wrapper, "save_result"),
            patch.object(wrapper.os.path, "getsize", return_value=0),
        ):
            for warmup in (True, False):
                wrapper.run_multiturn_phase(
                    args, self.root, self.root / "input.jsonl", {"infer_mode": "every"}, 0, warmup
                )
                if warmup:
                    self.assertFalse(self.out.exists())
        self.assertEqual([r["repeat_id"] for r in self.read("requests")], ["1", "2"])


if __name__ == "__main__":
    unittest.main()
