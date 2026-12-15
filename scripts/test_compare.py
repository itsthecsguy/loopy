"""Host-only checks for live, rescored and merged token comparisons."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import compare  # noqa: E402


class BenchmarkSelectionTest(unittest.TestCase):
    def test_literal_binary_paths_and_commands(self):
        with tempfile.TemporaryDirectory() as work:
            binary = Path(work) / "path with spaces" / "loopy.exe"
            binary.parent.mkdir()
            binary.touch()
            self.assertEqual(compare.resolve_loopy_cmd(str(binary)), [str(binary.resolve())])
        self.assertEqual(compare.resolve_loopy_cmd("cargo run --"), ["cargo", "run", "--"])

    def test_default_prompts_follow_model_metadata(self):
        cases = [
            ("inkling2", False, "prompts_inkling2_base.json"),
            ("inkling2_loop", True, "prompts_inkling2.json"),
            ("qwen4exp", False, "prompts_qwen4.json"),
            ("gemma4", True, "prompts.json"),
        ]
        for arch, template, suite in cases:
            info = {"architecture": arch, "has_chat_template": template}
            with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 0, stdout=json.dumps(info))) as run:
                model = compare.model_info(["loopy"], Path("renamed.gguf"))
                self.assertEqual(run.call_args.args[0], ["loopy", "inspect", "renamed.gguf", "--json"])
            path = compare.default_prompts(model)
            self.assertEqual(path.name, suite)
            self.assertTrue(path.is_file())
        with self.assertRaisesRegex(ValueError, "prompts-json"):
            compare.default_prompts({"architecture": "inkling2"})


class TokenParityTest(unittest.TestCase):
    def setUp(self):
        self.base = dict(
            model_path=Path("mini.gguf"), prompts_json=Path("prompts.json"),
            prompts=[{"id": "p"}], loopy_cmd=["unused"], rounds=1,
            max_tokens=4, ctx_size=100, fp16_acc=False, no_pack=True, loopy_only=True,
        )
        self.reference = [1, 2, 3, 4]
        self.baseline = {"p": {"greedy_128_token_ids": self.reference}}
        self.exact = {"slot": 0, "prompt_id": "p", "token_ids": self.reference}

    def prompts(self, rows, baseline):
        with patch.object(compare, "run_loopy_bench", return_value={"prompts": rows}):
            return compare.run_single_stream_suite(
                **self.base, suite_name="test", assistant_path=None, loopy_specs=["mtp"],
                llama_modes=[], draft_len=2, draft_conf=None, draft_shortlist=None,
                skip_synthetic=True, skip_prompts=False, baseline_refs=baseline,
            )

    def batch(self, streams, baseline):
        payload = {"batches": {"batch2": {"streams": streams}}}
        with patch.object(compare, "run_loopy_bench", return_value=payload):
            return compare.run_batch_suite(**self.base, batch_size=2, baseline_refs=baseline)

    def test_short_long_empty_and_missing_prompts_fail(self):
        for ids in ([1], [1, 2, 3, 4, 5], [], [1, 3, 2, 4]):
            result = self.prompts([{"id": "p", "token_ids": ids}], self.baseline)
            self.assertFalse(result["all_loopy_greedy_parity_pass"])
        self.assertFalse(self.prompts([], self.baseline)["all_loopy_greedy_parity_pass"])
        missing = self.prompts([{"id": "p", "token_ids": self.reference}], {})
        self.assertFalse(missing["all_loopy_greedy_parity_pass"])
        self.assertEqual(compare.format_parity_label(missing["prompts"]["p"]["loopy:mtp"]["parity"]), "NO_REF")
        self.assertEqual(compare.check_reference_parity([1], {"token_ids": []}, 0.25)["status"], "no_ref")

    def test_only_requested_budget_shortens_reference(self):
        self.base["max_tokens"] = 2
        ok = self.prompts([{"id": "p", "token_ids": [1, 2]}], self.baseline)
        self.assertTrue(ok["all_loopy_greedy_parity_pass"])
        self.assertFalse(compare.score_prompt_rounds([{"token_ids": [1, 2]}], self.reference, 2, 2)["exact_match"])

    def test_live_prompt_ids_must_match_even_when_answers_agree(self):
        def fake_bench(**options):
            ids = [5, 6] if options["spec_mode"] == "off" else [5, 7]
            return {"prompts": [{"id": "p", "token_ids": self.reference, "prompt_token_ids": ids}]}

        with patch.object(compare, "run_loopy_bench", side_effect=fake_bench):
            result = compare.run_single_stream_suite(
                **self.base, suite_name="test", assistant_path=None, loopy_specs=["off", "mtp"],
                llama_modes=[], draft_len=2, draft_conf=None, draft_shortlist=None,
                skip_synthetic=True, skip_prompts=False, baseline_refs={},
            )
        stats = result["prompts"]["p"]["loopy:mtp"]
        self.assertTrue(stats["parity"]["exact_match"])
        self.assertFalse(stats["prompt_tokens_exact_match"])
        self.assertFalse(result["all_loopy_greedy_parity_pass"])
        lines = []
        compare.append_prompts_md(lines, "Test", result["prompts"])
        self.assertIn("FAIL prompt tokens", "\n".join(lines))
        stats["prompt_tokens_exact_match"] = True
        compare.rescore_prompt_parity(result, "loopy:off")
        self.assertFalse(stats["prompt_tokens_exact_match"])
        self.assertFalse(result["all_loopy_greedy_parity_pass"])

    def test_saved_prompt_ids_required_in_every_round_and_recomputed_on_rescore(self):
        self.base["rounds"] = 2
        row = {"id": "p", "token_ids": self.reference}
        valid = dict(row, prompt_token_ids=[8])
        self.baseline["p"]["prompt_token_ids"] = [8]
        with patch.object(compare, "run_loopy_bench", side_effect=[
            {"prompts": [valid]}, {"prompts": [row]}
        ]):
            result = compare.run_single_stream_suite(
                **self.base, suite_name="test", assistant_path=None, loopy_specs=["mtp"],
                llama_modes=[], draft_len=2, draft_conf=None, draft_shortlist=None,
                skip_synthetic=True, skip_prompts=False, baseline_refs=self.baseline,
            )
        self.assertFalse(result["all_loopy_greedy_parity_pass"])
        row["prompt_token_ids"] = [8]
        compare.rescore_prompt_parity(result, "saved", self.baseline)
        self.assertTrue(result["all_loopy_greedy_parity_pass"])
        self.baseline["p"]["prompt_token_ids"] = [9]
        compare.rescore_prompt_parity(result, "saved", self.baseline)
        self.assertFalse(result["all_loopy_greedy_parity_pass"])

    def test_duplicate_rows_cannot_replace_a_missing_round(self):
        self.base["rounds"] = 2
        row = {"id": "p", "token_ids": self.reference}
        with patch.object(compare, "run_loopy_bench", side_effect=[
            {"prompts": [row, row]}, {"prompts": []}
        ]):
            result = compare.run_single_stream_suite(
                **self.base, suite_name="test", assistant_path=None, loopy_specs=["mtp"],
                llama_modes=[], draft_len=2, draft_conf=None, draft_shortlist=None,
                skip_synthetic=True, skip_prompts=False, baseline_refs=self.baseline,
            )
        self.assertFalse(result["all_loopy_greedy_parity_pass"])

    def test_all_slots_count_even_without_references_or_output(self):
        for second in (dict(self.exact, slot=1, token_ids=[1]), dict(self.exact, slot=1, prompt_id="other"),
                       self.exact, None):
            streams = [self.exact, second] if second else [self.exact]
            batch = self.batch(streams, self.baseline)
            parity = batch["modes"]["loopy:batch2"]["slot_parity"]
            self.assertEqual((parity["passed_slots"], parity["total_slots"]), (1, 2))
            self.assertFalse(batch["all_loopy_batch_parity_pass"])
            self.assertIsNotNone(parity["first_failure"])
        streams = [dict(self.exact, slot=1), self.exact]
        self.assertTrue(self.batch(streams, self.baseline)["all_loopy_batch_parity_pass"])
        self.assertFalse(self.batch(streams, {})["all_loopy_batch_parity_pass"])

    def test_batch_input_check_covers_reused_prompts_and_incomplete_rounds(self):
        row = dict(self.exact, prompt_tokens=2)
        streams = [row, dict(row, slot=1)]
        ref = {"p": {"token_ids": self.reference, "prompt_token_ids": [5, 6]}}
        entry = {"streams": streams, "prompt_token_ids": {"p": [5, 6]}}
        good = compare.score_batch_slots([entry], ref, 4, 2)
        self.assertTrue(good["all_pass"])
        self.assertEqual(good["input_ids_checked_slots"], 2)
        for incomplete in ({"streams": streams}, dict(entry, prompt_token_ids={"p": [6, 5]})):
            parity = compare.score_batch_slots([entry, incomplete], ref, 4, 2)
            self.assertFalse(parity["all_pass"])
            self.assertEqual(parity["passed_slots"], 2)
            self.assertEqual(parity["first_failure"]["round"], 2)

        archived = {"streams": streams}
        result = compare.score_batch_slots([archived], ref, 4, 2)
        self.assertTrue(result["all_pass"])
        self.assertEqual(result["input_ids_checked_slots"], 0)
        row["prompt_tokens"] = 1
        self.assertFalse(compare.score_batch_slots([archived], ref, 4, 2)["all_pass"])

    def test_rescoring_updates_legacy_alias_and_overall_status(self):
        summary = {
            "max_tokens": 4, "rounds": 1,
            "raw_rounds": [{"prompts": {"loopy:off": [{"id": "p", "token_ids": self.reference}]}}],
            "batches": [self.batch([self.exact, dict(self.exact, slot=1, token_ids=[1])], self.baseline)],
            "all_loopy_greedy_parity_pass": True,
        }
        compare.rescore_batch_parity_single(summary)
        self.assertFalse(summary["all_loopy_greedy_parity_pass"])
        self.assertFalse(summary["batch"]["all_loopy_batch_parity_pass"])
        summary["batches"][0]["raw_rounds"][0]["loopy:batch2"]["streams"][1]["token_ids"] = self.reference
        compare.rescore_batch_parity_single(summary)
        self.assertTrue(summary["all_loopy_greedy_parity_pass"])
        summary["rounds"] = summary["batches"][0]["rounds"] = 2
        compare.rescore_batch_parity_single(summary)
        self.assertFalse(summary["all_loopy_greedy_parity_pass"])
        self.assertEqual(summary["batch"]["modes"]["loopy:batch2"]["slot_parity"]["total_slots"], 4)

    def test_rescore_without_precision_file_uses_recorded_greedy_runs(self):
        row = {"id": "p", "token_ids": self.reference, "prompt_token_ids": [5]}
        main = self.prompts([row], self.baseline)
        main.update(rounds=1, max_tokens=4, generated_at_utc="2026-01-01", assistant_model=None,
                    parity_reference="live loopy:off")
        main["raw_rounds"][0]["prompts"]["loopy:off"] = [dict(row)]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "bench.json"
            cmd = [
                sys.executable, "-B", compare.__file__, "--rescore", src,
                "--precision-reference", Path(tmp) / "no_precision_ref",
            ]
            for prompt_ids, expected in (([5], 0), ([6], 2)):
                row["prompt_token_ids"] = prompt_ids
                src.write_text(json.dumps(main), encoding="utf-8")
                result = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                scored = json.loads(src.with_suffix(".rescored.json").read_text(encoding="utf-8"))
                self.assertEqual(scored["all_loopy_greedy_parity_pass"], expected == 0)
            missing = subprocess.run(cmd + ["--baseline-json", Path(tmp) / "missing"], capture_output=True, text=True)
            self.assertEqual(missing.returncode, 2)
            self.assertIn("--baseline-json file does not exist", missing.stderr)

    def test_merge_rejects_truncated_overrides_and_writes_diagnostics(self):
        row = {"id": "p", "token_ids": self.reference}
        main = self.prompts([row], self.baseline)
        main.update(rounds=1, max_tokens=4, generated_at_utc="2026-01-01", assistant_model=None)
        main["raw_rounds"][0]["prompts"].update({"llama:none": [row], "loopy:off": [row]})
        batch = self.batch([self.exact, dict(self.exact, slot=1)], self.baseline)
        override = self.prompts([dict(row, token_ids=[1])], self.baseline)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, result in [("main", main), ("batch", {"batch": batch}), ("override", override)]:
                (root / name).write_text(json.dumps(result), encoding="utf-8")
            cmd = [
                sys.executable, "-B", Path(compare.__file__).with_name("merge_compare.py"),
                root / "merged", "--main", root / "main", "--batch", root / "batch",
                "--reference", root / "no_precision_ref", "--loopy-override", root / "override",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            merged = json.loads((root / "merged.json").read_text(encoding="utf-8"))
            self.assertFalse(merged["all_loopy_greedy_parity_pass"])
            self.assertTrue(merged["batch"]["all_loopy_batch_parity_pass"])
            self.assertEqual(merged["prompts"]["p"]["loopy:mtp"]["parity"]["ref_len"], 4)


if __name__ == "__main__":
    unittest.main()
