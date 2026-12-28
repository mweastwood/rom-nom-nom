"""Unit tests for `tools/gcc_pass_coverage.py` gcov JSON parsing & diffing."""

import json
from pathlib import Path
import stat
import tempfile
import unittest

from tools import gcc_pass_coverage as cov


def _make_gcov_json(
    file_path: str,
    functions: list[dict],
    lines: list[dict],
    extra_files: list[dict] | None = None,
) -> str:
  files = [{"file": file_path, "functions": functions, "lines": lines}]
  if extra_files:
    files.extend(extra_files)
  return json.dumps({
      "format_version": "1",
      "gcc_version": "13.3.0",
      "current_working_directory": "/tmp",
      "data_file": "final.gcda",
      "files": files,
  })


class GccPassCoverageTest(unittest.TestCase):

  def test_parse_and_merge_across_shards_and_ignore_header_and_throw_branches(self):
    shard0_json = _make_gcov_json(
        file_path="/repo/toolchain/gcc-2.7.2-src/final.c",
        functions=[
            {"name": "final_scan_insn", "start_line": 100, "end_line": 120, "execution_count": 3},
        ],
        lines=[
            {"line_number": 102, "function_name": "final_scan_insn", "count": 5, "branches": []},
            {
                "line_number": 105,
                "function_name": "final_scan_insn",
                "count": 3,
                "branches": [
                    {"count": 3, "throw": False, "fallthrough": True},
                    {"count": 0, "throw": False, "fallthrough": False},
                    {"count": 99, "throw": True, "fallthrough": False},
                ],
            },
            {"line_number": 110, "function_name": "final_scan_insn", "count": 0, "branches": []},
        ],
        extra_files=[
            {
                "file": "/repo/toolchain/gcc-2.7.2-src/rtl.h",
                "functions": [{"name": "hdr_fn", "start_line": 1, "end_line": 5, "execution_count": 10}],
                "lines": [{"line_number": 2, "function_name": "hdr_fn", "count": 10, "branches": []}],
            }
        ],
    )
    shard1_json = _make_gcov_json(
        file_path="/repo/toolchain/gcc-2.7.2-src/final.c",
        functions=[
            {"name": "final_scan_insn", "start_line": 100, "end_line": 120, "execution_count": 7},
        ],
        lines=[
            {"line_number": 102, "function_name": "final_scan_insn", "count": 4, "branches": []},
            {
                "line_number": 105,
                "function_name": "final_scan_insn",
                "count": 2,
                "branches": [
                    {"count": 0, "throw": False, "fallthrough": True},
                    {"count": 2, "throw": False, "fallthrough": False},
                    {"count": 0, "throw": True, "fallthrough": False},
                ],
            },
            {"line_number": 110, "function_name": "final_scan_insn", "count": 0, "branches": []},
        ],
    )

    agg = cov.FileCoverage(src_rel="final.c")
    cov.merge_file_coverage(agg, cov.parse_gcov_json_text(shard0_json, "final.c"))
    cov.merge_file_coverage(agg, cov.parse_gcov_json_text(shard1_json, "final.c"))

    # Header `rtl.h` ignored; counts summed across shards; throw branch ignored.
    self.assertEqual(agg.line_counts, {102: 9, 105: 5, 110: 0})
    self.assertEqual(agg.total_lines(), 3)
    self.assertEqual(agg.executed_lines(), 2)
    self.assertEqual(agg.branch_counts, {(105, 0): 3, (105, 1): 2})
    self.assertEqual(agg.total_branches(), 2)
    self.assertEqual(agg.executed_branches(), 2)
    self.assertEqual(agg.functions["final_scan_insn"].execution_count, 10)

  def test_forward_vs_replay_diff_and_markdown_rendering(self):
    spec = cov.PassSpec("Stage 0 (MIPS Backend)", "config/mips/mips.c", "mips", True)
    fwd = cov.FileCoverage(
        src_rel="config/mips/mips.c",
        line_counts={10: 4, 11: 2, 12: 0, 20: 0, 21: 0},
        line_functions={10: "fn_a", 11: "fn_a", 12: "fn_a", 20: "fn_b", 21: "fn_b"},
        branch_counts={(10, 0): 4, (10, 1): 0, (11, 0): 2, (11, 1): 0},
        functions={
            "fn_a": cov.FunctionRecord("fn_a", 10, 15, 4),
            "fn_b": cov.FunctionRecord("fn_b", 20, 25, 0),
        },
    )
    rep = cov.FileCoverage(
        src_rel="config/mips/mips.c",
        line_counts={10: 3, 11: 0, 12: 1, 20: 0, 21: 0},
        line_functions={10: "fn_a", 11: "fn_a", 12: "fn_a", 20: "fn_b", 21: "fn_b"},
        branch_counts={(10, 0): 2, (10, 1): 1, (11, 0): 0, (11, 1): 0},
        functions={
            "fn_a": cov.FunctionRecord("fn_a", 10, 15, 3),
            "fn_b": cov.FunctionRecord("fn_b", 20, 25, 0),
        },
    )

    diff = cov.compute_forward_vs_replay_diff(spec, fwd, rep)
    self.assertEqual(diff.total_lines, 5)
    self.assertEqual(diff.forward_lines, 2)
    self.assertEqual(diff.replay_lines, 2)
    self.assertEqual(diff.both_lines, 1)
    self.assertEqual(diff.forward_only_lines, [11])
    self.assertEqual(diff.replay_only_lines, [12])
    self.assertEqual(diff.total_branches, 4)
    self.assertEqual(diff.forward_branches, 2)
    self.assertEqual(diff.replay_branches, 2)
    self.assertEqual(diff.both_branches, 1)
    self.assertEqual(diff.forward_only_branches, 1)
    self.assertEqual(diff.replay_only_branches, 1)

    md = cov.render_markdown_report(
        [diff],
        "python3 tools/gcc_pass_coverage.py",
        corpus_case_count=4627,
        num_workers=2,
        base_case_count=661,
        profile_count=7,
    )
    self.assertIn("# GCC 2.7.2 Per-Pass Line & Branch Coverage Baseline (Stages 0–7)", md)
    self.assertIn("Stages 0–7 right-inverse replay", md)
    self.assertIn("**Stages 0–7 Subtotal (11 files)**", md)
    self.assertIn("## 3. Stages 0–7 Per-Function Gap Analysis (`file:line` Citations)", md)
    self.assertIn(
        "- **Shared Corpus Size**: 4,627 cases "
        "(661 base C functions × 7 compiler/assembler flag profiles)",
        md,
    )
    self.assertNotIn("626 base C functions", md)
    self.assertIn("`config/mips/mips.c`", md)
    self.assertIn("`fn_a` (`config/mips/mips.c:10-15`)", md)
    self.assertIn("`fn_b` (`config/mips/mips.c:20-25`)", md)
    self.assertIn("Top Forward-Only Functions", md)
    self.assertIn("Top Replay-Only Functions", md)

    md_no_breakdown = cov.render_markdown_report(
        [diff], "python3 tools/gcc_pass_coverage.py", corpus_case_count=123, num_workers=2
    )
    self.assertIn("- **Shared Corpus Size**: 123 cases\n", md_no_breakdown)
    self.assertNotIn("626", md_no_breakdown)

  def test_pass_specs_stage_0_7_promotion_and_subtotal_filtering(self):
    stage_0_7_specs = [spec for spec in cov.PASS_SPECS if spec.is_stage_0_7]
    baseline_specs = [spec for spec in cov.PASS_SPECS if not spec.is_stage_0_7]
    self.assertEqual(len(stage_0_7_specs), 11)
    self.assertEqual([spec.src_rel for spec in baseline_specs], ["flow.c", "cse.c", "loop.c"])

    combine_specs = [spec for spec in cov.PASS_SPECS if spec.src_rel == "combine.c"]
    self.assertEqual(len(combine_specs), 1)
    self.assertEqual(combine_specs[0].stage_label, "Stage 7 (Combine)")
    self.assertTrue(combine_specs[0].is_stage_0_7)

    combine_cov = cov.FileCoverage(
        src_rel="combine.c",
        line_counts={100: 5, 101: 0},
        line_functions={100: "try_combine", 101: "try_combine"},
        branch_counts={(100, 0): 5, (100, 1): 0},
        functions={"try_combine": cov.FunctionRecord("try_combine", 100, 110, 5)},
    )
    flow_cov = cov.FileCoverage(
        src_rel="flow.c",
        line_counts={200: 3, 201: 2, 202: 0},
        line_functions={200: "propagate_block", 201: "propagate_block", 202: "propagate_block"},
        branch_counts={(200, 0): 3, (200, 1): 2},
        functions={"propagate_block": cov.FunctionRecord("propagate_block", 200, 210, 3)},
    )
    flow_spec = next(spec for spec in cov.PASS_SPECS if spec.src_rel == "flow.c")
    combine_diff = cov.compute_forward_vs_replay_diff(combine_specs[0], combine_cov, combine_cov)
    flow_diff = cov.compute_forward_vs_replay_diff(flow_spec, flow_cov, flow_cov)

    md = cov.render_markdown_report(
        [combine_diff, flow_diff],
        "python3 tools/gcc_pass_coverage.py --markdown-out=docs/gcc_pass_coverage_stages_0_7.md",
        corpus_case_count=4928,
        num_workers=8,
        base_case_count=704,
        profile_count=7,
    )
    # Stages 0-7 subtotal counts combine.c (2 total lines, 1 covered) and excludes flow.c (3 lines).
    self.assertIn(
        "| **Stages 0–7 Subtotal (11 files)** | — | **2** | **1 (50.0%)** | **1 (50.0%)** | "
        "**2** | **1 (50.0%)** | **1 (50.0%)** |",
        md,
    )
    self.assertIn(
        "| **All 14 Files Total** | — | **5** | **3 (60.0%)** | **3 (60.0%)** | "
        "**4** | **3 (75.0%)** | **3 (75.0%)** |",
        md,
    )
    self.assertIn("### `combine.c` — Stage 7 (Combine)", md)
    self.assertNotIn("### `flow.c`", md)

    serialized = cov._serialize_summary_json([combine_diff, flow_diff])
    self.assertEqual(serialized["files"][0]["is_stage_0_7"], True)
    self.assertEqual(serialized["files"][1]["is_stage_0_7"], False)
    self.assertNotIn("is_stage_0_6", serialized["files"][0])

  def test_parse_corpus_metadata_valid_and_invalid(self):
    parsed = cov.parse_corpus_metadata(
        '{"base_cases": 661, "profiles": 7, "total_cases": 4627}\n'
    )
    self.assertEqual(parsed, cov.CorpusMetadata(base_cases=661, profiles=7, total_cases=4627))

    zeros = cov.parse_corpus_metadata('{"base_cases": 0, "profiles": 0, "total_cases": 0}')
    self.assertEqual(zeros, cov.CorpusMetadata(base_cases=0, profiles=0, total_cases=0))

    invalid_payloads = [
        "",
        "not json",
        "[]",
        '{"base_cases": 10, "profiles": 7}',
        '{"base_cases": -1, "profiles": 7, "total_cases": 7}',
        '{"base_cases": true, "profiles": 7, "total_cases": 7}',
        '{"base_cases": "10", "profiles": 7, "total_cases": 70}',
    ]
    for payload in invalid_payloads:
      with self.subTest(payload=payload):
        with self.assertRaises(ValueError):
          cov.parse_corpus_metadata(payload)

  def test_query_corpus_metadata_uses_and_deletes_throwaway_gcov_prefix(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = Path(tmp)
      record_file = tmp_path / "recorded_env.json"
      fake_runner = tmp_path / "fake_runner.py"
      fake_runner.write_text(
          "#!/usr/bin/env python3\n"
          "import json, os, sys\n"
          "from pathlib import Path\n"
          "gcov_prefix = os.environ.get('GCOV_PREFIX', '')\n"
          "Path(gcov_prefix, 'dummy.gcda').write_text('gcda', encoding='utf-8')\n"
          f"Path({str(record_file)!r}).write_text(json.dumps({{\n"
          "    'argv': sys.argv[1:],\n"
          "    'gcov_prefix': gcov_prefix,\n"
          "    'gcov_prefix_strip': os.environ.get('GCOV_PREFIX_STRIP', ''),\n"
          "}), encoding='utf-8')\n"
          "print('{\"base_cases\": 650, \"profiles\": 7, \"total_cases\": 4550}')\n",
          encoding="utf-8",
      )
      fake_runner.chmod(fake_runner.stat().st_mode | stat.S_IXUSR)

      metadata = cov.query_corpus_metadata(tmp_path, fake_runner)
      self.assertEqual(
          metadata, cov.CorpusMetadata(base_cases=650, profiles=7, total_cases=4550)
      )

      recorded = json.loads(record_file.read_text(encoding="utf-8"))
      self.assertEqual(recorded["argv"], ["--mode=metadata"])
      self.assertEqual(recorded["gcov_prefix_strip"], "0")
      self.assertTrue(recorded["gcov_prefix"])
      # Throwaway GCOV_PREFIX directory must be deleted immediately on exit.
      self.assertFalse(Path(recorded["gcov_prefix"]).exists())

  def test_query_corpus_metadata_error_handling_cleans_up_gcov_prefix(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = Path(tmp)
      prefix_record = tmp_path / "fail_prefix.txt"
      failing_runner = tmp_path / "failing_runner.py"
      failing_runner.write_text(
          "#!/usr/bin/env python3\n"
          "import os, sys\n"
          "from pathlib import Path\n"
          "gcov_prefix = os.environ.get('GCOV_PREFIX', '')\n"
          f"Path({str(prefix_record)!r}).write_text(gcov_prefix, encoding='utf-8')\n"
          "Path(gcov_prefix, 'stray.gcda').write_text('gcda', encoding='utf-8')\n"
          "sys.stderr.write('boom metadata error\\n')\n"
          "sys.exit(3)\n",
          encoding="utf-8",
      )
      failing_runner.chmod(failing_runner.stat().st_mode | stat.S_IXUSR)

      with self.assertRaisesRegex(RuntimeError, "exit 3.*boom metadata error"):
        cov.query_corpus_metadata(tmp_path, failing_runner)

      recorded_prefix = prefix_record.read_text(encoding="utf-8")
      self.assertTrue(recorded_prefix)
      self.assertFalse(Path(recorded_prefix).exists())

      bad_json_runner = tmp_path / "bad_json_runner.py"
      bad_json_runner.write_text(
          "#!/usr/bin/env python3\n"
          "print('not-json')\n",
          encoding="utf-8",
      )
      bad_json_runner.chmod(bad_json_runner.stat().st_mode | stat.S_IXUSR)
      with self.assertRaises(ValueError):
        cov.query_corpus_metadata(tmp_path, bad_json_runner)

  def test_format_line_ranges_edge_cases(self):
    self.assertEqual(cov.format_line_ranges([]), "—")
    self.assertEqual(cov.format_line_ranges([5]), "5")
    self.assertEqual(cov.format_line_ranges([1, 2, 3, 7, 9, 10]), "1-3, 7, 9-10")
    self.assertEqual(
        cov.format_line_ranges([1, 3, 5, 7, 9], max_ranges=3),
        "1, 3, 5, ... (+2 more)",
    )

  def test_empty_coverage_has_zero_div_safety(self):
    spec = cov.PassSpec("Stage 0", "final.c", "final", True)
    empty = cov.FileCoverage(src_rel="final.c")
    diff = cov.compute_forward_vs_replay_diff(spec, empty, empty)
    self.assertEqual(diff.total_lines, 0)
    self.assertEqual(diff.total_branches, 0)
    md = cov.render_markdown_report([diff], "cmd", corpus_case_count=0, num_workers=1)
    self.assertIn("0.0%", md)

  def test_parse_shard_indices(self):
    self.assertEqual(cov.parse_shard_indices(None, 4), [0, 1, 2, 3])
    self.assertEqual(cov.parse_shard_indices("0,2", 4), [0, 2])
    self.assertEqual(cov.parse_shard_indices("1-3,1", 4), [1, 2, 3])
    with self.assertRaises(ValueError):
      cov.parse_shard_indices("4", 4)
    with self.assertRaises(ValueError):
      cov.parse_shard_indices("3-1", 4)
    with self.assertRaises(ValueError):
      cov.parse_shard_indices(", ,", 4)


if __name__ == "__main__":
  unittest.main()
