"""Exercise loopy-cuda/build.rs without a GPU, CUDA toolkit, or system archiver."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
SUFFIX = ".exe" if os.name == "nt" else ""

# Simulate a compiler and an archiver that can fail after writing partial output.
FAKE_TOOLS = """
use std::{env, fs, path::Path};
fn main() {
    let a: Vec<_> = env::args().collect();
    if a[1] == "--version" {
        println!("release 12.8, {}", env::var("TEST_VERSION").unwrap());
    } else if a[1] == "rcs" || a[1] == "/NOLOGO" {
        let combined: String = a[3..].iter().map(|p| fs::read_to_string(p).unwrap()).collect();
        let archive = a[2].strip_prefix("/OUT:").unwrap_or(&a[2]);
        fs::write(archive, combined).unwrap();
        if env::var_os("FAIL_AR").is_some() { std::process::exit(1); }
    } else {
        let dst = &a[a.len()-1];
        let msvc = env::var("CARGO_CFG_TARGET_ENV").unwrap() == "msvc";
        assert_eq!(a.iter().any(|arg| arg == "/MD"), msvc);
        assert_eq!(a.iter().any(|arg| arg == "-fPIC"), !msvc);
        let threads = a.iter().position(|v| v == "--threads").unwrap();
        assert_eq!(a[threads + 1], env::var("TEST_THREADS").unwrap());
        // All fake builds use cargo -j 1. Competing compilers would collide.
        let lock = Path::new(dst).with_file_name("active-compiler");
        fs::File::create_new(&lock).unwrap();
        fs::write(dst, env::var("TEST_OUTPUT").unwrap()).unwrap();
        fs::remove_file(lock).unwrap();
        if env::var_os("FAIL_NVCC").is_some()
            && Path::new(dst).ends_with(if msvc { "attention.cu.tmp.obj" } else { "attention.cu.tmp.o" }) {
            std::process::exit(1);
        }
    }
}
"""


class CudaBuildTest(unittest.TestCase):
    def test_build_cache(self):
        self.check_archive("gnu")

    def test_msvc_build_cache(self):
        self.check_archive("msvc")

    def check_archive(self, target_env):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            # Source timestamps must stay fixed even if the checkout changes
            # during the simulated builds.
            original = ROOT / "crates/loopy-cuda"
            src = work / "source"
            (src / "kernels").mkdir(parents=True)
            shutil.copyfile(original / "build.rs", src / "build.rs")
            for source in (original / "kernels").glob("*.cu"):
                (src / "kernels" / source.name).touch()
            build = work / ("build" + SUFFIX)
            subprocess.run(["rustc", "--edition=2021", src / "build.rs", "-o", build], check=True)
            tools = work / "tools.rs"
            tools.write_text(FAKE_TOOLS, encoding="utf-8")
            ar = work / ("ar" + SUFFIX)
            subprocess.run(["rustc", "--edition=2021", tools, "-o", ar], check=True)
            shutil.copy(ar, work / "lib.exe")
            for name in ("first", "second"):
                bindir = work / name / "bin"
                bindir.mkdir(parents=True)
                shutil.copy(ar, bindir / ("nvcc" + SUFFIX))
            msvc = target_env == "msvc"
            archive = work / ("loopy_cuda_kernels.lib" if msvc else "libloopy_cuda_kernels.a")
            attention = work / ("attention.cu.obj" if msvc else "attention.cu.o")

            def run(tool, version, output, threads="", missing=False, **extra):
                env = dict(os.environ, PATH=str(work) + os.pathsep + os.environ["PATH"],
                           CARGO_CFG_TARGET_ENV=target_env,
                           CUDA_HOME=str(work / tool), CARGO_MANIFEST_DIR=str(src),
                           OUT_DIR=str(work), CARGO_FEATURE_CUDA="1", LOOPY_CUDA_ARCH="89",
                           NUM_JOBS="1", LOOPY_NVCC_THREADS=threads,
                           TEST_THREADS=threads or "1", TEST_VERSION=version, TEST_OUTPUT=output, **extra)
                result = subprocess.run([build], env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, not (extra or missing), result.stderr)
                if missing:
                    self.assertIn("cannot read", result.stderr)
                if not (extra or missing):
                    self.assertEqual("dylib=stdc++" in result.stdout, not msvc)
                return archive.read_text(encoding="utf-8")

            initial = run("first", "A", "1")
            n = len(initial)
            self.assertGreater(n, 1)
            self.assertEqual(initial, "1" * n)
            self.assertEqual(run("first", "A", "2"), initial)  # cache hit
            self.assertEqual(run("second", "A", "3", threads="2"), "3" * n)
            self.assertEqual(run("second", "B", "4"), "4" * n)
            old = time.time() - 100
            os.utime(archive, (old, old))
            attention.write_text("x", encoding="utf-8")
            self.assertIn("x", run("second", "B", "5"))
            stable = archive.read_bytes()
            run("first", "A", "6", FAIL_AR="1")
            self.assertEqual(archive.read_bytes(), stable)
            self.assertEqual(run("first", "A", "7"), "7" * n)
            run("second", "B", "8", FAIL_NVCC="1")
            self.assertEqual(attention.read_bytes(), b"7")
            self.assertEqual(run("first", "A", "9"), "9" * n)
            # Restore timestamps to simulate copying an older source tree.
            source = src / "kernels" / "attention.cu"
            source.write_text("updated", encoding="utf-8")
            os.utime(source, (old, old))
            updated = run("first", "A", "a")
            self.assertEqual(updated.count("a"), 1)
            self.assertEqual(attention.read_bytes(), b"a")
            header = src / "kernels" / "common.cuh"
            header.touch()
            os.utime(header, (old, old))
            self.assertEqual(run("first", "A", "b"), "b" * n)
            header.rename(header.with_suffix(".removed"))
            self.assertEqual(run("first", "A", "c"), "c" * n)
            attention.write_bytes(b"")
            self.assertEqual(run("first", "A", "d").count("d"), 1)
            archive.write_bytes(b"")
            self.assertEqual(run("first", "A", "e").count("d"), 1)
            source.rename(source.with_suffix(".missing"))
            self.assertEqual(run("first", "A", "f", missing=True).count("d"), 1)


if __name__ == "__main__":
    unittest.main()
