"""Tests for bench/bench.py that need no model, no emulator and no phone:
fake binaries print a statistics line in the real format, and a fake `adb`
runs "device" commands on this machine the way an old adb does (stderr
merged into stdout, CR LF line ends, no exit status).

    python3 -m unittest discover -s bench -p 'test_*.py'
"""

import io
import json
import os
import stat
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

# Captured from a binary built by `aot-llm compile` (crates/aot-kernels/src/app.rs).
REAL_LINE = ("[aot-llm] startup 0.229 ms (threads 0.103, tokenize 0.010) | prompt 4 tok / 0.001 s (4346.6 tok/s) | "
             "gen 32 tok / 0.012 s (2499.0 tok/s) | first token 0.9 ms | peak RSS 4 MB | 8 threads | neon+dotprod | ctx 36 | end: max tokens")
CACHED_LINE = ("[aot-llm] startup 0.190 ms (threads 0.111, tokenize 0.076) | prompt 88 tok (66 cached) / 0.090 s (244.4 tok/s) | "
               "gen 16 tok / 0.130 s (115.4 tok/s) | first token 90.1 ms | peak RSS 608 MB | 4 threads | neon | ctx 104 | end: stop token")


def executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def fake_model(path, gen_tps=("2499.0", "3000.0", "2000.0", "2600.0"), gen_tokens=32, rss=("4", "5", "7", "6")):
    """A stand-in for a compiled model: prints text, then one statistics
    line per call, cycling through the given values."""
    counter = path.with_suffix(".count")
    return executable(path, f"""#!{sys.executable}
import sys
from pathlib import Path
c = Path({str(counter)!r})
i = int(c.read_text()) if c.exists() else 0
c.write_text(str(i + 1))
tps, rss = {list(gen_tps)!r}, {list(rss)!r}
if "--fail" in sys.argv:
    print("boom", file=sys.stderr); sys.exit(3)
print("Hà Nội là thủ đô", flush=True)
print("[aot-llm] startup 0.2 ms (threads 0.1, tokenize 0.0) | prompt 4 tok / 0.001 s (4000.0 tok/s) | gen {gen_tokens} tok / 0.01 s (" + tps[i % len(tps)] + " tok/s) | peak RSS " + rss[i % len(rss)] + " MB | 4 threads | neon | ctx 70 | end: max tokens", file=sys.stderr)
""")


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = bench.main(argv)
    return code, out.getvalue(), err.getvalue()


class ParseTest(unittest.TestCase):
    def test_real_line(self):
        s = bench.parse_stats("some text\n" + REAL_LINE + "\n")
        self.assertEqual(s["line"], REAL_LINE)
        self.assertEqual((s["prompt_tokens"], s["gen_tokens"], s["peak_rss_mib"], s["threads"], s["ctx"]), (4, 32, 4, 8, 36))
        self.assertEqual((s["prompt_tok_s"], s["gen_tok_s"], s["gen_s"], s["first_token_ms"]), (4346.6, 2499.0, 0.012, 0.9))
        self.assertEqual((s["kernels"], s["end"]), ("neon+dotprod", "max tokens"))
        self.assertNotIn("prompt_cached", s)

    def test_cached_prompt_and_merged_crlf_output(self):
        # Old adb: generated text and the statistics line in one stream, CR LF.
        s = bench.parse_stats("Xin chào\r\n" + CACHED_LINE + "\r\n" + bench.EXIT_MARK + "0\r\n")
        self.assertEqual((s["prompt_tokens"], s["prompt_cached"], s["prompt_tok_s"]), (88, 66, 244.4))
        self.assertEqual((s["gen_tok_s"], s["peak_rss_mib"], s["kernels"], s["end"]), (115.4, 608, "neon", "stop token"))

    def test_no_line(self):
        self.assertIsNone(bench.parse_stats("error: model not found\n"))


class SummaryTest(unittest.TestCase):
    def test_median_and_peak(self):
        runs = [{"gen_tokens": 64, "gen_tok_s": v, "peak_rss_mib": m, "prompt_tok_s": 10.0} for v, m in [(10.0, 400), (12.0, 420), (11.0, 410)]]
        r, notes = bench.summarize(runs)
        self.assertEqual((r["decode_tok_s"], r["decode_tok_s_min"], r["decode_tok_s_max"], r["peak_rss_mib"], r["decode_runs"]), (11.0, 10.0, 12.0, 420, 3))
        self.assertEqual(notes, [])

    def test_nothing_generated_is_not_a_number(self):
        runs = [{"gen_tokens": 1, "gen_tok_s": 9000.0, "peak_rss_mib": 4, "prompt_tokens": 87, "ctx": 88, "end": "max tokens"}] * 2
        r, notes = bench.summarize(runs)
        self.assertIsNone(r["decode_tok_s"])
        self.assertIn("context (88 tokens", notes[0])

    def test_few_tokens_are_flagged(self):
        r, notes = bench.summarize([{"gen_tokens": 5, "gen_tok_s": 20.0, "peak_rss_mib": 4}])
        self.assertEqual(r["decode_tok_s"], 20.0)
        self.assertIn("noisy", notes[0])


class ElfTest(unittest.TestCase):
    def elf(self, path, machine, interp):
        phnum = 2
        head = bytearray(64)
        head[:5] = b"\x7fELF\x02"
        struct.pack_into("<H", head, 18, machine)
        struct.pack_into("<Q", head, 32, 64)
        struct.pack_into("<HH", head, 54, 56, phnum)
        ph = bytearray(56 * phnum)
        struct.pack_into("<I", ph, 0, 1)
        struct.pack_into("<I", ph, 56, 3 if interp else 1)
        path.write_bytes(bytes(head + ph))

    def test_elf_kinds(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bin"
            self.elf(p, 183, False)
            self.assertEqual(bench.elf_info(p), {"machine": "aarch64", "linking": "static"})
            self.elf(p, 183, True)
            self.assertEqual(bench.elf_info(p), {"machine": "aarch64", "linking": "dynamic"})
            p.write_bytes(b"\xcf\xfa\xed\xfe" + bytes(60))  # Mach-O
            self.assertIsNone(bench.elf_info(p))


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_local_three_numbers_and_json(self):
        model = fake_model(self.dir / "model_bin")
        out = self.dir / "r.json"
        code, stdout, err = run_main(["--binary", str(model), "--runs", "3", "--json", str(out)])
        self.assertEqual(code, 0, err)
        # Warm-up is call 0; the measured runs are calls 1-3: 3000, 2000, 2600 tok/s and 5, 7, 6 MiB.
        self.assertRegex(stdout, r"decode\s+2600\.00 tok/s\s+median of 3 runs \(2000\.0-3000\.0\)")
        self.assertRegex(stdout, r"peak RSS\s+7 MiB")
        self.assertRegex(stdout, r"binary size\s+[\d.]+ MiB\s+[\d,]+ bytes")
        self.assertNotIn("EMULATED", stdout)
        res = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(res["result"]["decode_tok_s"], 2600.0)
        self.assertEqual(res["result"]["binary_bytes"], os.path.getsize(model))
        self.assertEqual([r["gen_tok_s"] for r in res["runs"]], [3000.0, 2000.0, 2600.0])
        self.assertEqual(res["warmup"]["gen_tok_s"], 2499.0)
        self.assertEqual(res["runs"][0]["text"], "Hà Nội là thủ đô")

    def test_emulator_is_labelled(self):
        model = fake_model(self.dir / "model_bin")
        qemu = executable(self.dir / "qemu-aarch64", f"#!{sys.executable}\nimport os, sys\nargs = [a for a in sys.argv[1:] if a not in ('-cpu', 'cortex-a53')]\nos.execv(args[0], args)\n")
        code, stdout, err = run_main(["--binary", str(model), "--runs", "1", "--runner", f"{qemu} -cpu cortex-a53"])
        self.assertEqual(code, 0, err)
        self.assertIn("EMULATED", stdout)
        self.assertIn("qemu-aarch64 -cpu cortex-a53", stdout)

    def test_failing_binary_reports_no_numbers(self):
        model = fake_model(self.dir / "model_bin")
        code, stdout, err = run_main(["--binary", str(model), "--extra=--fail"])
        self.assertEqual(code, 1)
        self.assertIn("exited with 3", err)
        self.assertEqual(stdout, "")

    def test_adb(self):
        model = fake_model(self.dir / "model_bin")
        device = self.dir / "device"
        log = self.dir / "adb.log"
        tools = self.dir / "tools"
        tools.mkdir()
        executable(tools / "adb", f"""#!{sys.executable}
import shutil, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
with open({str(log)!r}, "a") as f:
    f.write(repr(args) + "\\n")
if args[:1] == ["-s"]:
    args = args[2:]
props = {{"ro.product.manufacturer": "Acme", "ro.product.model": "Old Phone", "ro.build.version.release": "6.0.1",
          "ro.build.version.sdk": "23", "ro.product.cpu.abi": "arm64-v8a", "ro.product.cpu.abilist64": "arm64-v8a"}}
if args[0] == "push":
    Path(args[2]).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(args[1], args[2])
elif args[0] == "shell":
    cmd = args[1]
    if cmd.startswith("getprop "):
        print(props.get(cmd.split()[1], ""))
    elif cmd == "uname -m":
        print("aarch64")
    else:
        # Android 6 adb: one stream, CR LF, the shell's status is not returned.
        p = subprocess.run(["sh", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        sys.stdout.buffer.write(p.stdout.replace(b"\\n", b"\\r\\n"))
""")
        old_path = os.environ["PATH"]
        os.environ["PATH"] = f"{tools}{os.pathsep}{old_path}"
        try:
            code, stdout, err = run_main(["--binary", str(model), "--adb", "--adb-serial", "XYZ", "--adb-dir", str(device), "--runs", "2", "--prompt", "Câu hỏi 'có dấu nháy'"])
        finally:
            os.environ["PATH"] = old_path
        self.assertEqual(code, 0, err)
        self.assertIn("Acme Old Phone, Android 6.0.1 (API 23), over adb", stdout)
        self.assertRegex(stdout, r"decode\s+2500\.00 tok/s")  # runs: 3000, 2000
        calls = log.read_text()
        self.assertIn("'-s', 'XYZ'", calls)
        self.assertIn("Câu hỏi", calls)
        # Removed from the device afterwards.
        self.assertFalse((device / "model_bin").exists())

    def test_adb_refuses_a_32_bit_kernel(self):
        model = fake_model(self.dir / "model_bin")
        tools = self.dir / "tools"
        tools.mkdir()
        executable(tools / "adb", f"#!{sys.executable}\nimport sys\nprint('armv7l' if sys.argv[-1] == 'uname -m' else 'armeabi-v7a')\n")
        old_path = os.environ["PATH"]
        os.environ["PATH"] = f"{tools}{os.pathsep}{old_path}"
        try:
            code, stdout, err = run_main(["--binary", str(model), "--adb"])
        finally:
            os.environ["PATH"] = old_path
        self.assertEqual(code, 1)
        self.assertIn("not aarch64", err)


if __name__ == "__main__":
    unittest.main()
