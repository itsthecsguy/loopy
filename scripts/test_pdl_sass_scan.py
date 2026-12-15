"""Verify that the SASS inspection cannot pass without examining the build."""

import contextlib
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdl_sass_scan as sass  # noqa: E402


class ScanTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.objects = Path(work.name)

    def scan(self, instructions, **opts):
        def extract(cmd, *, cwd, **kwargs):
            self.assertTrue(kwargs["check"])
            if opts.get("extraction_status"):
                raise subprocess.CalledProcessError(opts["extraction_status"], cmd)
            (cwd / "kernel.sm_120a.cubin").touch()

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(StringIO()), \
                patch.object(subprocess, "run", side_effect=extract), \
                patch.object(subprocess, "Popen") as start:
            proc = start.return_value.__enter__.return_value
            proc.stdout = instructions.splitlines(keepends=True)
            proc.wait.return_value = opts.get("tool_status", 0)
            return sass.scan(self.objects, Path(tmp), (".sm_120a.cubin",), "nvdisasm",
                             opts.get("summary", False), True)

    def test_cli_inspects_all_matches_and_rejects_misspelled_flags(self):
        for name in ["loopy-cuda-a", "loopy-cuda-b"]:
            (self.objects / name / "out").mkdir(parents=True)
        pattern = str(self.objects / "loopy-cuda-*" / "out")
        first = self.objects / "loopy-cuda-a" / "out"
        with patch.object(sass, "scan", side_effect=[1, 0]) as scan:
            argv = ["scan", pattern, str(first), "--arch", "120", "--suspects"]
            with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as result:
                sass.main()
            self.assertEqual(result.exception.code, 1)
            self.assertEqual(scan.call_count, 2)
            for call in scan.call_args_list:
                self.assertEqual(call.args[2], (".sm_120.cubin", ".sm_120a.cubin"))
                self.assertTrue(call.args[-1])
        for flags in [["--suspect"], ["--arch"], ["--arch", "x"], ["--arch", "120aa"]]:
            with patch.object(sys, "argv", ["scan", pattern, *flags]), contextlib.redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as result:
                    sass.main()
                self.assertEqual(result.exception.code, 2)

    def test_missing_and_failed_inspections(self):
        with self.assertRaisesRegex(ValueError, "No CUDA objects"):
            self.scan("")
        (self.objects / "kernel.cu.obj").touch()
        with self.assertRaisesRegex(ValueError, "No functions"):
            self.scan("")
        with self.assertRaisesRegex(ValueError, "No functions"):
            self.scan(".target sm_120\n.section .text.unparsed\n")
        with self.assertRaisesRegex(ValueError, "No PDL kernels"):
            self.scan(".target sm_120\n.section .debug_info\n")
        with self.assertRaisesRegex(ValueError, "No PDL kernels"):
            self.scan(".text.f:\n/*0000*/ EXIT;\n")
        with self.assertRaises(subprocess.CalledProcessError):
            self.scan("", tool_status=3)
        with self.assertRaises(subprocess.CalledProcessError):
            self.scan("", extraction_status=4)

    def test_load_classification_and_paths_on_both_platforms(self):
        kernels = self.objects / "kernels"
        kernels.mkdir()
        src = kernels / "gemm.cu"
        src.write_text("float x = w_qs[i];\n", encoding="utf-8")
        (self.objects / "linux.cu.o").touch()
        (self.objects / "windows.cu.obj").touch()
        source = src.as_posix().replace("/", "\\\\")
        lines = (".text.kernel:\n"
                 "  /*0000*/ LDG.E R1, [R0];\n"
                 "  /*0010*/ ACQBULK;\n"
                 f'  //## File "{source}", line 1\n'
                 "  /*0020*/ LDG.E.CONSTANT R1, [R0];\n"
                 f'  //## File "{source}", line 2\n'
                 "  /*0030*/ LDG.E.CONSTANT R2, [R0];\n")
        # One pre-wait and one unrecognized constant load per object.
        self.assertEqual(self.scan(lines), 4)
        self.assertEqual(self.scan(lines, summary=True), 4)


if __name__ == "__main__":
    unittest.main()
