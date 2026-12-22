"""Multi-turn wrapper regression tests. No model, service or AISBench CLI required."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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
            self.assertEqual(args.output_len, "1500")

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
            root = Path(command[command.index("--config-dir") + 1])
            model = (root / "models/mt_chat.py").read_text()
            dataset = (root / "datasets/mt_dialogues.py").read_text()
            self.assertIn("'stream': False", model)
            self.assertIn("'max_out_len': 9", model)
            self.assertIn("mtbench_datasets", dataset)
            self.assertIn("['infer_mode'] = 'every'", dataset)
            self.assertNotIn("gsm8k", " ".join(command))
            calls.append(list(multiturn.read_dialogues(root / "dialogues.jsonl")))

        with patch.object(wrapper, "run_logged", side_effect=capture), \
                patch.object(wrapper.os.path, "getsize", return_value=12), \
                patch.object(wrapper, "save_result") as save, \
                patch.object(wrapper, "symlink_force", side_effect=AssertionError):
            wrapper.run_multiturn(args, 0, 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        save.assert_called_once()
        self.assertEqual(save.call_args.kwargs["dialogue_stats"]["expected_requests"], 5)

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


if __name__ == "__main__":
    unittest.main()
