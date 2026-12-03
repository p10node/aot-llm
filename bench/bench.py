#!/usr/bin/env python3
"""Three numbers for one model on one device: decode speed, peak resident
memory, and the size of the file to ship.

    bench/bench.py MODEL.gguf
    bench/bench.py MODEL.gguf --target aarch64-unknown-linux-musl --runner "qemu-aarch64 -cpu cortex-a53"
    bench/bench.py MODEL.gguf --target aarch64-unknown-linux-musl --adb
    bench/bench.py --binary ./model_bin [--adb] [--json result.json]

MODEL is anything `aot-llm compile --model` accepts (a GGUF path, or an
hf://org/repo:QUANT reference, which aot-llm downloads). It is compiled
first, for --target when given. The binary is then run once to warm up and
--runs more times; every number printed comes from the statistics line the
binary writes at the end of each run. Nothing is estimated or filled in: a
value the runs did not produce is reported as n/a.

Where it runs:
  (default)       on this machine;
  --runner CMD    through CMD, e.g. "qemu-aarch64 -cpu cortex-a53". An
                  emulator's numbers describe the emulator, not a phone, and
                  are labelled EMULATED;
  --adb           on an Android device over adb (pushed to /data/local/tmp,
                  removed afterwards unless --adb-keep).

Only the Python standard library is used (Python 3.9+).
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shlex
import statistics
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# Plain text the model continues for a while; the language does not change
# the speed per token, but Vietnamese is what this benchmark is for.
DEFAULT_PROMPT = "Hà Nội là thủ đô của Việt Nam. Thành phố nằm bên bờ sông Hồng và"
DEFAULT_ADB_DIR = "/data/local/tmp/aot-bench"
EXIT_MARK = "__AOT_EXIT="
# Fewer generated tokens than this make a decode speed too noisy to report.
MIN_DECODE_TOKENS = 2
FEW_DECODE_TOKENS = 16

# Fields of the line `[aot-llm] startup ... | prompt ... | gen ... | peak RSS ...`
# (crates/aot-kernels/src/app.rs). Sizes there are MiB, printed as "MB".
STATS = {
    "prompt_tokens": (r"\| prompt (\d+) tok", int),
    "prompt_cached": (r"\| prompt \d+ tok \((\d+) cached\)", int),
    "prompt_tok_s": (r"\| prompt \d+ tok(?: \(\d+ cached\))? / [\d.]+ s \(([\d.]+) tok/s\)", float),
    "gen_tokens": (r"\| gen (\d+) tok", int),
    "gen_s": (r"\| gen \d+ tok / ([\d.]+) s", float),
    "gen_tok_s": (r"\| gen \d+ tok / [\d.]+ s \(([\d.]+) tok/s\)", float),
    "first_token_ms": (r"\| first token ([\d.]+) ms", float),
    "peak_rss_mib": (r"\| peak RSS (\d+) MB", int),
    "threads": (r"\| (\d+) threads \|", int),
    "kernels": (r"\| \d+ threads \| ([^|]+?) \|", str),
    "ctx": (r"\| ctx (\d+)", int),
    "end": (r"\| end: ([^|]*)$", str),
}
STATS_LINE = re.compile(r"\[aot-llm\] startup [^\r\n]*")


class BenchError(Exception):
    pass


def parse_stats(output):
    """The fields of the last statistics line in `output`, or None.

    `output` may be stdout and stderr merged (adb on Android 6 and older)
    and carry CR LF line ends (a pty)."""
    lines = STATS_LINE.findall(output)
    if not lines:
        return None
    line = lines[-1].strip()
    s = {"line": line}
    for key, (rx, ty) in STATS.items():
        m = re.search(rx, line)
        if m:
            s[key] = ty(m.group(1).strip())
    return s


def summarize(runs):
    """Decode speed (median of the runs that generated enough tokens), peak
    RSS (largest), and notes about what could not be measured."""
    notes = []
    decode = [r["gen_tok_s"] for r in runs if r.get("gen_tokens", 0) >= MIN_DECODE_TOKENS and "gen_tok_s" in r]
    gen_tokens = [r.get("gen_tokens", 0) for r in runs]
    if not decode:
        ends = sorted({r.get("end", "?") for r in runs})
        full = [r for r in runs if "ctx" in r and r.get("prompt_tokens", 0) + r.get("gen_tokens", 0) >= r["ctx"]]
        why = (f"the context ({full[0]['ctx']} tokens, capped by the model's training context) was full after the {full[0].get('prompt_tokens')}-token prompt: use a shorter --prompt"
               if full else "use a prompt the model continues for longer (--prompt) or check the model")
        notes.append(f"decode speed not measured: the runs generated {gen_tokens} tokens (end: {', '.join(ends)}); {why}")
    elif min(gen_tokens) < FEW_DECODE_TOKENS:
        notes.append(f"few tokens generated ({gen_tokens}): the decode speed is noisy")
    rss = [r["peak_rss_mib"] for r in runs if "peak_rss_mib" in r]
    if not rss:
        notes.append("peak RSS not reported by the binary on this platform")
    return {
        "decode_tok_s": round(statistics.median(decode), 2) if decode else None,
        "decode_tok_s_min": min(decode) if decode else None,
        "decode_tok_s_max": max(decode) if decode else None,
        "decode_runs": len(decode),
        "peak_rss_mib": max(rss) if rss else None,
        "prompt_tok_s": round(statistics.median([r["prompt_tok_s"] for r in runs if "prompt_tok_s" in r]), 2) if any("prompt_tok_s" in r for r in runs) else None,
    }, notes


def elf_info(path):
    """Machine and linking of an ELF file; None for other formats (Mach-O)."""
    with open(path, "rb") as f:
        head = f.read(64)
        if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2:
            return None
        e_machine = struct.unpack_from("<H", head, 18)[0]
        e_phoff = struct.unpack_from("<Q", head, 32)[0]
        e_phentsize, e_phnum = struct.unpack_from("<HH", head, 54)
        f.seek(e_phoff)
        ph = f.read(e_phentsize * e_phnum)
    interp = any(struct.unpack_from("<I", ph, i * e_phentsize)[0] == 3 for i in range(e_phnum))
    machine = {183: "aarch64", 62: "x86_64", 40: "arm"}.get(e_machine, f"e_machine {e_machine}")
    return {"machine": machine, "linking": "dynamic" if interp else "static"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def host_info():
    info = {"os": f"{platform.system()} {platform.release()}", "machine": platform.machine(), "python": platform.python_version()}
    if sys.platform == "darwin":
        info["cpu"] = sh(["sysctl", "-n", "machdep.cpu.brand_string"])
    elif Path("/proc/cpuinfo").exists():
        m = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(errors="replace"), re.M)
        info["cpu"] = m.group(1).strip() if m else ""
    info["cores"] = os.cpu_count()
    return info


class LocalRunner:
    """Runs the binary on this machine, optionally behind a command prefix."""

    def __init__(self, prefix):
        self.prefix = prefix
        self.emulated = bool(prefix) and Path(prefix[0]).name.startswith("qemu")

    def describe(self):
        if not self.prefix:
            return "this machine"
        return f"{' '.join(self.prefix)} on this machine"

    def info(self):
        return {"kind": "runner" if self.prefix else "host", "runner": " ".join(self.prefix), "emulated": self.emulated, "host": host_info()}

    def prepare(self, binary):
        return str(Path(binary).resolve())

    def run(self, exe, args, timeout):
        p = subprocess.run([*self.prefix, exe, *args], capture_output=True, timeout=timeout)
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")

    def cleanup(self):
        pass


class AdbRunner:
    """Runs the binary on an Android device: push, run from `adb shell`.

    Old devices (adb shell without the v2 protocol, Android 6 and older)
    merge stderr into stdout and do not return the exit status, so the
    command echoes its status and the output is searched as one stream."""

    emulated = False

    def __init__(self, serial, remote_dir, keep):
        self.base = ["adb"] + (["-s", serial] if serial else [])
        self.remote_dir = remote_dir.rstrip("/")
        self.keep = keep
        self.remote = None
        self.device = {}

    def adb(self, args, timeout=600):
        try:
            p = subprocess.run([*self.base, *args], capture_output=True, timeout=timeout)
        except FileNotFoundError:
            raise BenchError("adb not found: install the Android platform tools and enable USB debugging on the device")
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")

    def shell(self, command, timeout=600):
        code, out, err = self.adb(["shell", command], timeout)
        if code != 0 and EXIT_MARK not in out:
            raise BenchError(f"adb shell {command!r} failed ({code}): {(err or out).strip()}")
        return out.replace("\r\n", "\n")

    def describe(self):
        d = self.device
        return f"{d.get('manufacturer', '?')} {d.get('model', '?')}, Android {d.get('android', '?')} (API {d.get('sdk', '?')}), over adb"

    def info(self):
        return {"kind": "adb", "emulated": False, "device": self.device, "host": host_info()}

    def prepare(self, binary):
        props = {"manufacturer": "ro.product.manufacturer", "model": "ro.product.model", "android": "ro.build.version.release", "sdk": "ro.build.version.sdk", "abi": "ro.product.cpu.abi", "abilist64": "ro.product.cpu.abilist64", "soc": "ro.soc.model"}
        for k, prop in props.items():
            self.device[k] = self.shell(f"getprop {prop}").strip()
        self.device["kernel_machine"] = self.shell("uname -m").strip()
        elf = elf_info(binary)
        if self.device["kernel_machine"] != "aarch64":
            raise BenchError(f"the device kernel is {self.device['kernel_machine']!r}, not aarch64: a 64-bit ARM binary cannot run on it "
                             f"(ABI {self.device['abi']!r}; many low-end phones run 32-bit Android)")
        if elf and elf["linking"] == "dynamic" and "arm64" not in self.device["abilist64"]:
            raise BenchError(f"the binary is dynamically linked against Android's 64-bit libc, but the device has no 64-bit userspace "
                             f"(abilist64 {self.device['abilist64']!r}); build --target aarch64-unknown-linux-musl instead")
        self.remote = f"{self.remote_dir}/{Path(binary).name}"
        self.shell(f"mkdir -p {shlex.quote(self.remote_dir)}")
        print(f"pushing {binary} ({os.path.getsize(binary) / 2**20:.1f} MiB) to {self.remote} ...", file=sys.stderr)
        code, out, err = self.adb(["push", str(binary), self.remote], timeout=3600)
        if code != 0:
            raise BenchError(f"adb push failed: {(err or out).strip()}")
        self.shell(f"chmod 755 {shlex.quote(self.remote)}")
        return self.remote

    def run(self, exe, args, timeout):
        cmd = " ".join(shlex.quote(a) for a in [exe, *args])
        out = self.shell(f"{cmd}; echo {EXIT_MARK}$?", timeout)
        m = re.search(re.escape(EXIT_MARK) + r"(\d+)", out)
        code = int(m.group(1)) if m else -1
        out = re.sub(re.escape(EXIT_MARK) + r"\d+\n?", "", out)
        return code, out, ""

    def cleanup(self):
        if self.remote and not self.keep:
            self.shell(f"rm -f {shlex.quote(self.remote)}")


def find_aot_llm(explicit):
    if explicit:
        return explicit
    if os.environ.get("AOT_LLM"):
        return os.environ["AOT_LLM"]
    exe = REPO / "target" / "release" / "aot-llm"
    if not exe.exists():
        print("building the compiler: cargo build --release -p aot-llm", file=sys.stderr)
        subprocess.run(["cargo", "build", "--release", "-p", "aot-llm"], cwd=REPO, check=True)
    return str(exe)


def model_stem(model):
    name = model.rstrip("/").split("/")[-1]
    name = name[:-5] if name.endswith(".gguf") else name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name) or "model"


def compile_model(a):
    aot = find_aot_llm(a.aot_llm)
    out = Path(a.output) if a.output else REPO / "bench" / "out" / (model_stem(a.model) + (f"-{a.target}" if a.target else ""))
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [aot, "compile", "--model", a.model, "--output", str(out), "--quiet"]
    if a.target:
        cmd += ["--target", a.target]
    cmd += shlex.split(a.compile_args)
    print("$ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
    if subprocess.run(cmd).returncode != 0:
        raise BenchError("aot-llm compile failed (see above)")
    return out, cmd


def git_commit():
    return sh(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"]) or None


def run_bench(a):
    compile_cmd = None
    if a.binary:
        binary = Path(a.binary)
    else:
        binary, compile_cmd = compile_model(a)
    if not binary.is_file():
        raise BenchError(f"{binary} not found")
    size = os.path.getsize(binary)
    sidecar = Path(str(binary) + ".weights")
    elf = elf_info(binary)

    runner = AdbRunner(a.adb_serial, a.adb_dir, a.adb_keep) if a.adb else LocalRunner(shlex.split(a.runner))
    exe = runner.prepare(binary)
    try:
        args = ["-p", a.prompt, "-n", str(a.tokens), "--temp", "0"]
        if a.threads:
            args += ["-t", str(a.threads)]
        args += shlex.split(a.extra)

        def one(label, run_args):
            code, out, err = runner.run(exe, run_args, a.timeout)
            stats = parse_stats(err + "\n" + out)
            if code != 0 or stats is None:
                raise BenchError(f"{label}: the binary {'exited with ' + str(code) if code != 0 else 'printed no statistics line'}:\n{(err or out).strip()[-2000:]}")
            stats["text"] = out.split(stats["line"])[0].strip()[:200] if a.adb else out.strip()[:200]
            print(f"{label}: {stats['line']}", file=sys.stderr)
            return stats

        warmup = one("warm-up", ["-p", a.prompt, "-n", "8"] + args[4:])
        runs = [one(f"run {i + 1}/{a.runs}", args) for i in range(a.runs)]
    finally:
        runner.cleanup()

    result, notes = summarize(runs)
    result["binary_size_mib"] = round(size / 2**20, 1)
    result["binary_bytes"] = size
    if sidecar.exists():
        result["sidecar_weights_bytes"] = os.path.getsize(sidecar)
        notes.append(f"weights are in a sidecar file ({os.path.getsize(sidecar) / 2**20:.1f} MiB) that ships with the binary"
                     + ("; --adb pushed only the binary" if a.adb else ""))
    if runner.emulated:
        notes.insert(0, "EMULATED: these numbers describe the emulator on this host, not a phone")
    model_path = Path(a.model) if a.model and "://" not in a.model else None
    return {
        "tool": "aot-llm bench/bench.py",
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "model": {"source": a.model, "sha256": sha256(model_path) if model_path and model_path.is_file() and not a.no_hash else None},
        "binary": {"path": str(binary), "bytes": size, "target": a.target, "elf": elf, "compile_command": compile_cmd},
        "where": runner.info(),
        "where_text": runner.describe(),
        "settings": {"prompt": a.prompt, "tokens": a.tokens, "threads": a.threads, "runs": a.runs, "extra": a.extra},
        "warmup": warmup,
        "runs": runs,
        "result": result,
        "notes": notes,
    }


def fmt(v, unit, nd=1):
    return "n/a" if v is None else f"{v:.{nd}f} {unit}" if isinstance(v, float) else f"{v} {unit}"


def report(res):
    r, s, runs = res["result"], res["settings"], res["runs"]
    b = res["binary"]
    kind = f" ({b['elf']['machine']}, {b['elf']['linking']})" if b.get("elf") else ""
    first = runs[0]
    lines = [
        f"binary:   {b['path']}{kind}",
        f"where:    {res['where_text']}",
        f"runs:     {len(runs)} x {s['tokens']} tokens after 1 warm-up, prompt {first.get('prompt_tokens', '?')} tokens, "
        f"{first.get('threads', '?')} threads, kernels {first.get('kernels', '?')}",
    ]
    lines += [f"note:     {n}" for n in res["notes"]]
    lines.append("")
    rng = f" ({r['decode_tok_s_min']:.1f}-{r['decode_tok_s_max']:.1f})" if r["decode_tok_s"] is not None else ""
    lines.append(f"decode       {fmt(r['decode_tok_s'], 'tok/s', 2):>16}   median of {r['decode_runs']} runs{rng}")
    lines.append(f"peak RSS     {fmt(r['peak_rss_mib'], 'MiB'):>16}   largest of {len(runs)} runs, as reported by the binary (getrusage)")
    lines.append(f"binary size  {fmt(r['binary_size_mib'], 'MiB'):>16}   {r['binary_bytes']:,} bytes")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="GGUF path or hf://org/repo:QUANT to compile and measure")
    ap.add_argument("--binary", help="measure this already compiled binary instead of compiling MODEL")
    ap.add_argument("--target", help="Rust target triple to compile for, e.g. aarch64-unknown-linux-musl")
    ap.add_argument("--output", help="where to put the compiled binary [default: bench/out/<model>[-<target>]]")
    ap.add_argument("--compile-args", default="", help="extra `aot-llm compile` flags; use the = form: --compile-args=--sidecar")
    ap.add_argument("--aot-llm", help="compiler binary [default: $AOT_LLM, else target/release/aot-llm, built if missing]")
    ap.add_argument("--runner", default="", help="command prefix for the runs, e.g. \"qemu-aarch64 -cpu cortex-a53\"")
    ap.add_argument("--adb", action="store_true", help="run on an Android device over adb")
    ap.add_argument("--adb-serial", help="device serial (adb -s) when several are connected")
    ap.add_argument("--adb-dir", default=DEFAULT_ADB_DIR, help=f"directory on the device [default: {DEFAULT_ADB_DIR}]")
    ap.add_argument("--adb-keep", action="store_true", help="leave the binary on the device afterwards")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="raw prompt the model continues")
    ap.add_argument("--tokens", type=int, default=64, help="tokens to generate per run [default: 64]")
    ap.add_argument("--runs", type=int, default=3, help="measured runs after the warm-up [default: 3]")
    ap.add_argument("--threads", type=int, help="worker threads [default: the binary's, min(cores, 8)]")
    ap.add_argument("--extra", default="", help="extra flags for every run of the binary; use the = form: --extra='--kernels neon'")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per run [default: 3600]")
    ap.add_argument("--json", help="also write every run and the environment to this file")
    ap.add_argument("--no-hash", action="store_true", help="do not hash the GGUF for the JSON record")
    a = ap.parse_args(argv)
    if bool(a.model) == bool(a.binary):
        ap.error("give either MODEL (to compile) or --binary")
    if a.adb and a.runner:
        ap.error("--adb and --runner are exclusive")
    if a.runs < 1 or a.tokens < 2:
        ap.error("need --runs >= 1 and --tokens >= 2")
    try:
        res = run_bench(a)
    except BenchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(report(res))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nwrote {a.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
