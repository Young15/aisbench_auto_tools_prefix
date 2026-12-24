"""Multi-turn wrapper regression tests. No model, service or AISBench CLI required."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, mock_open, patch

import aisbench_test as wrapper
import multiturn
from save_file import get_data


class CharTokenizer:
    def encode(self, text, add_special_tokens):
        return list(text)

    def decode(self, tokens, skip_special_tokens):
        return "".join(tokens)


class MultiturnTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "conversations.jsonl"

    def test_single_turn_defaults_are_unchanged(self):
        for argv in ([], ["--dataset_type", "prefix_cache"], ["--test_accuracy"]):
            args = wrapper.parse_arguments(argv)
            self.assertFalse(args.multiturn)
            self.assertFalse(args.prefix_metrics)
            self.assertEqual(args.output_len, "1500")

    def test_turn_interval_cli(self):
        self.assertEqual(wrapper.parse_arguments(["--turns", "3"]).turn_interval, 0)
        self.assertEqual(wrapper.parse_arguments(["--turns", "3", "--turn_interval", "0.25"]).turn_interval, 0.25)
        for value in ("-1", "inf", "nan"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                wrapper.parse_arguments(["--turns", "3", "--turn_interval", value])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            wrapper.parse_arguments(["--turn_interval", "1"])

    def test_interval_config_for_unmetered_chat_warmup_and_last(self):
        for mode, warmup, expected in (("every_with_gt", False, 1), ("every", True, 0), ("last", False, 0)):
            args = wrapper.parse_arguments(["--turns", "3", "--turn_interval", "1", "--infer_mode", mode,
                                            "--no_prefix_metrics"])
            with self.subTest(mode=mode), patch.object(wrapper, "run_logged"), \
                    patch.object(wrapper.os.path, "getsize", return_value=0), patch.object(wrapper, "save_result") as save:
                wrapper.run_multiturn_phase(args, self.root, self.path, {"infer_mode": mode}, 0, warmup)
                self.assertEqual(save.call_args.kwargs["dialogue_stats"]["turn_interval"], expected)
                model = (self.root / "models/mt_chat.py").read_text()
                self.assertIn("TurnIntervalChat" if expected else "VLLMCustomAPIChat", model)
                self.assertEqual("turn_interval" in model, bool(expected))

    def test_prefix_metrics_independent_of_warmup(self):
        for options, enabled, warmup in (
            ("--dataset_type multiturn", True, False),
            ("--turns 2 --dataset_type prefix_cache --repeat_rate 50%", True, False),
            ("--dataset_type prefix_cache --prefix_test", True, True),
            ("--prefix_metrics", True, False),
            ("--dataset_type prefix_cache --prefix_metrics", True, False),
            ("--dataset_type multiturn --no_prefix_metrics", False, False),
            ("--dataset_type prefix_cache --turns 2 --repeat_rate 50% --prefix_test --no_prefix_metrics",
             False, True),
        ):
            with self.subTest(options=options):
                args = wrapper.parse_arguments(options.split())
                self.assertEqual((args.prefix_metrics, args.prefix_test), (enabled, warmup))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            wrapper.parse_arguments(["--prefix_metrics", "--no_prefix_metrics"])

    def test_warmup_and_formal_metrics_use_separate_deltas(self):
        pod = "worker:8000"
        snapshots = [tuple({pod: {0: n}} for n in counts) for counts in (
            (10, 20, 5, 5), (20, 30, 5, 5), (30, 40, 10, 10), (130, 120, 85, 30))]
        console = io.StringIO()
        with patch.object(wrapper, "POD_INFO", [pod]), \
                patch.object(wrapper, "get_pod_metrics_info", side_effect=snapshots) as fetch, \
                patch("builtins.open", mock_open()) as logs, redirect_stdout(console):
            with wrapper.prefix_cache_metrics(True):
                self.assertEqual(fetch.call_count, 1)
            with wrapper.prefix_cache_metrics(True):
                self.assertEqual(fetch.call_count, 3)
        self.assertEqual(fetch.call_args_list, [call([pod])] * 4)
        self.assertEqual(console.getvalue().count("Prefix cache hit summary"), 2)
        self.assertIn("75.00%", console.getvalue())
        self.assertIn("25.00%", console.getvalue())
        self.assertIn("75/100", console.getvalue())
        self.assertIn("20/80", console.getvalue())
        self.assertEqual(logs().write.call_count, 4)

    def test_metrics_disabled_or_unavailable(self):
        console = io.StringIO()
        with patch.object(wrapper, "POD_INFO", []), \
                patch.object(wrapper, "get_prefix_cache_snapshot", return_value=({}, {}, {}, {})) as fetch, \
                redirect_stdout(console):
            with wrapper.prefix_cache_metrics(False):
                pass
            fetch.assert_not_called()
            self.assertEqual(console.getvalue(), "")
            with wrapper.prefix_cache_metrics(True):
                self.assertEqual(fetch.call_count, 1)
        self.assertEqual(fetch.call_args_list, [call(wrapper.HOST_IP, str(wrapper.HOST_PORT), wrapper.MODEL_NAME)] * 2)
        self.assertIn("Prefix cache hit summary", console.getvalue())
        self.assertIn("N/A", console.getvalue())
        self.assertNotIn("0.00%", console.getvalue())

    def test_bad_endpoint_does_not_prevent_valid_pod_sampling(self):
        with patch.object(wrapper, "get_prefix_cache_snapshot", return_value=({0: 10}, {0: 8}, {0: 2}, {0: 1})):
            with self.assertLogs(level="WARNING") as warnings:
                queries, _, hits, _ = wrapper.get_pod_metrics_info(["bad-address", "worker:8000"])
        self.assertIn("bad-address", warnings.output[0])
        self.assertEqual(queries, {"worker:8000": {0: 10}})
        self.assertEqual(hits, {"worker:8000": {0: 2}})

    def test_synthetic_lengths_seed_and_request_count(self):
        args = wrapper.parse_arguments("--dataset_type multiturn --data_num 2 --input_len 32 "
                                       "--turn_input_len 8 --output_len 4".split())
        dialogues = list(multiturn.generate_dialogues(args, CharTokenizer()))
        self.assertEqual(dialogues, list(multiturn.generate_dialogues(args, CharTokenizer())))
        self.assertNotEqual(dialogues[0][0][0], dialogues[1][0][0])
        for prompts, answers in dialogues:
            self.assertEqual(list(map(len, prompts)), [32, 8, 8])
            self.assertIsNone(answers)
        stats = multiturn.write_dialogues(self.path, dialogues, args.infer_mode)
        self.assertEqual(stats, dict(infer_mode="every", sessions=2, turns=6, expected_requests=6))
        self.assertEqual(list(multiturn.read_dialogues(self.path)), dialogues)

    def test_generated_reference_history_and_first_turn_only_prefix(self):
        args = wrapper.parse_arguments("--dataset_type prefix_cache --turns 3 --repeat_rate 50% "
                                       "--input_len 16 --output_len 4 --data_num 2 --infer_mode last".split())
        first = ["prefix-A", "prefix-B"]
        dialogues = list(multiturn.generate_dialogues(args, CharTokenizer(), iter(first)))
        for (prompts, answers), expected in zip(dialogues, first):
            self.assertEqual(prompts[0], expected)
            self.assertEqual(list(map(len, prompts[1:])), [16, 16])
            self.assertEqual(list(map(len, answers)), [4, 4, 0])
        stats = multiturn.write_dialogues(self.path, dialogues, args.infer_mode)
        self.assertEqual(stats["expected_requests"], 2)
        self.assertEqual(stats["turns"], 6)

    def test_custom_formats_variable_turns_and_last_user_without_reply(self):
        source = self.root / "input.json"
        rows = [
            {"conversations": [{"from": "human", "value": "甲"}, {"from": "gpt", "value": "答"},
                               {"from": "human", "value": "乙"}]},
            {"messages": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}]},
            {"prompt": ["X", "Y", "Z"], "reference": ["a", "b", "c"]},
        ]
        source.write_text(json.dumps(rows), encoding="utf-8")
        stats = multiturn.write_dialogues(self.path, multiturn.read_dialogues(source), "every_with_gt")
        self.assertEqual((stats["sessions"], stats["expected_requests"]), (3, 6))
        self.assertEqual(list(multiturn.read_dialogues(self.path)), [
            (["甲", "乙"], ["答", ""]), (["A"], ["B"]), (["X", "Y", "Z"], ["a", "b", "c"])])
        self.assertEqual(json.loads(source.read_text()), rows)

    def test_invalid_input_does_not_drop_turns(self):
        source = self.root / "input.jsonl"
        for row in ([], [{"prompt": "not a list"}], [{"prompt": ["", "x"]}],
                    [{"prompt": ["a", "b"], "reference": ["x"]}],
                    [{"conversations": [{"from": "gpt", "value": "a"}]}]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                source.write_text(json.dumps(row))
                multiturn.write_dialogues(self.path, multiturn.read_dialogues(source), "every")
        for mode in ("last", "every_with_gt"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "参考回答"):
                multiturn.write_dialogues(self.path, [(["a", "b"], None)], mode)

    def test_invalid_options_rejected(self):
        for options in ("--turns 0", "--turns 1", "--turns 2 --turn_input_len 0",
                        "--turns 2 --test_accuracy", "--turns 2 --dataset data.json",
                        "--dataset_type multiturn --prefix_test", "--turns 2 --request_rate nan",
                        "--infer_mode last", "--turns 2 --dataset_type prefix_cache"):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                wrapper.parse_arguments(options.split())

    def test_external_dataset_uses_private_config_and_repeats_full_sessions(self):
        self.path.write_text('{"prompt":["a","b"]}\n{"prompt":["c","d","e"]}\n')
        args = wrapper.parse_arguments(["--dataset_type", "multiturn", "--dataset", str(self.path),
                                        "--test_type", "text", "--output_len", "9", "--repeat", "2"])
        calls = []

        def capture(command):
            self.assertEqual(fetch.call_count, 1)
            root = Path(command[command.index("--config-dir") + 1])
            model = (root / "models/mt_chat.py").read_text()
            dataset = (root / "datasets/mt_dialogues.py").read_text()
            self.assertIn("'stream': False", model)
            self.assertIn("'enable_thinking': False", model)
            self.assertIn("CacheUsageChat", model)
            self.assertIn("'max_out_len': 9", model)
            self.assertIn("mtbench_datasets", dataset)
            self.assertIn("['infer_mode'] = 'every'", dataset)
            self.assertNotIn("gsm8k", " ".join(command))
            calls.append(list(multiturn.read_dialogues(root / "dialogues.jsonl")))
            return f"exp{len(calls)}"

        with patch.object(wrapper, "run_logged", side_effect=capture), \
                patch.object(wrapper, "get_pod_metrics_info", return_value=({}, {}, {}, {})) as fetch, \
                patch.object(wrapper, "cal_prefix_hit_info") as summarize, \
                patch.object(wrapper, "turn_cache_summary", return_value="by turn") as by_turn, \
                patch.object(wrapper, "append_cache_log") as append, \
                patch.object(wrapper.os.path, "getsize", return_value=12), \
                patch.object(wrapper, "save_result") as save, \
                patch.object(wrapper, "symlink_force", side_effect=AssertionError):
            wrapper.run_multiturn(args, 0, 1)
        self.assertEqual(fetch.call_count, 2)
        summarize.assert_called_once()
        by_turn.assert_called_once_with(["exp1", "exp2"], "vllm-multiturn-text", "every")
        append.assert_called_once_with("by turn")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        save.assert_called_once()
        self.assertEqual(save.call_args.kwargs["dialogue_stats"]["expected_requests"], 5)

    def test_warmup_and_disabled_metrics_skip_usage_collection(self):
        for warmup, extra in ((True, []), (False, ["--no_prefix_metrics"])):
            args = wrapper.parse_arguments(["--turns", "2", *extra])
            with self.subTest(warmup=warmup), \
                    patch.object(wrapper, "run_logged"), patch.object(wrapper, "save_result"), \
                    patch.object(wrapper.os.path, "getsize", return_value=0), \
                    patch.object(wrapper, "prefix_cache_metrics"), patch.object(wrapper, "turn_cache_summary") as report:
                wrapper.run_multiturn_phase(args, self.root, self.path, {"infer_mode": "every"}, 0, warmup)
                self.assertIn("VLLMCustomAPIChat", (self.root / "models/mt_chat.py").read_text())
                report.assert_not_called()

    def test_replay_config_uses_strict_adapter_with_thinking_opt_in(self):
        args = wrapper.parse_arguments("--turns 3 --history_mode token_ids --enable_think --no_prefix_metrics "
                                       "--turn_interval 1".split())
        with patch.object(wrapper, "run_logged", return_value="exp"), patch.object(wrapper, "save_result"), \
                patch.object(wrapper.os.path, "getsize", return_value=0), patch.object(wrapper, "verify_run") as verify:
            wrapper.run_multiturn_phase(args, self.root, self.path, {"infer_mode": "every"}, 0)
        model = (self.root / "models/mt_chat.py").read_text()
        self.assertIn("TokenIDChat", model)
        self.assertIn("'turn_interval': 1.0", model)
        self.assertIn("'enable_thinking': True", model)
        self.assertIn("'retry': 1", model)
        verify.assert_called_once()

    def test_last_turn_uses_full_template_once(self):
        multiturn.write_configs(self.root, self.path, "last", {})
        config = (self.root / "datasets/mt_dialogues.py").read_text()
        self.assertIn("mtbench_gen import mtbench_datasets", config)
        self.assertIn("['inferencer'] = dict(type=GenInferencer)", config)

    def test_metrics_exclude_warmup_and_missing_values(self):
        before = "预热\n│ Total Requests │ total │ 2 │\n│ OutputTokens │ total │ 1.0 │\n"
        self.path.write_text(before + "│ Total Requests │ total │ 5 │\n│ Failed Requests │ total │ 1 │\n")
        data, _ = get_data(self.path, 1, 1, 0, log_offset=len(before.encode()), multiturn=True)
        self.assertEqual(data["total_req"], 5)
        self.assertEqual(data["failed_req"], 1)
        self.assertIsNone(data["output_len"])
        self.assertIsNone(data["TPOT avg"])


@unittest.skipUnless(importlib.util.find_spec("ais_bench"), "requires the AISBench Python package")
class TurnIntervalTests(unittest.IsolatedAsyncioTestCase):
    async def test_wait_only_before_followups(self):
        from ais_bench.benchmark.models.output import RequestOutput
        from aisbench_cache_chat import CacheUsageChat

        for interval in (0, 1):
            chat = CacheUsageChat(path="mock", model="mock", generation_kwargs={}, turn_interval=interval)
            with patch("aisbench_cache_chat.asyncio.sleep") as sleep, patch.object(chat, "text_infer") as send:
                for turn in (0, 1, 2, 0):
                    output = RequestOutput(True)
                    output.turn_id = turn
                    before = sleep.await_count
                    await chat.generate("question", 1, output, session=object())
                    self.assertEqual(sleep.await_count - before, int(interval > 0 and turn > 0))
                    self.assertNotIn("turn_interval", send.call_args.args[0])
                self.assertEqual(sleep.await_args_list, [call(1), call(1)] if interval else [])


if __name__ == "__main__":
    unittest.main()
