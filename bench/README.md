# bench: three numbers for one model on one device

`bench.py` compiles a GGUF with `aot-llm`, runs the binary where you want it measured, and prints:

```text
decode       <x> tok/s   median of N runs (min-max)
peak RSS     <y> MiB     largest of N runs, as reported by the binary (getrusage)
binary size  <z> MiB     <bytes> bytes
```

| number      | what it is                                                                                                                                                                                                                       |
|-------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| decode      | tokens per second while generating, as the binary prints it (`gen ... tok/s`): generated tokens minus one (the first comes from the prompt pass) over the time of the generation loop, sampling and detokenizing included. Prompt evaluation is not part of it (the JSON has it as `prompt_tok_s`). |
| peak RSS    | the process's peak resident set (`getrusage` `ru_maxrss`), weights, KV cache and buffers included, as the binary prints it (`peak RSS ... MB`, where MB means MiB).                                                            |
| binary size | the size of the executable file, which contains the weights. A `--sidecar` build's weights file is reported separately in the JSON.                                                                                             |

Every number comes from a run: the binary prints a statistics line at the end of each run and the script only parses and aggregates those lines (median for speed, maximum for memory). When the runs cannot produce a number, for example because the model stopped after one token or the context filled up, the script prints `n/a` and says why. It never estimates.

## Usage

Python 3.9+ and the standard library; Rust for the compile step.

```bash
# This machine
python3 bench/bench.py model.gguf

# A phone over adb (the binary is pushed to /data/local/tmp/aot-bench and removed afterwards)
python3 bench/bench.py model.gguf --target aarch64-unknown-linux-musl --adb --json bench/results/<device>-<model>.json

# Under an emulator: checks that the ARM binary runs; the numbers are the emulator's, labelled EMULATED
python3 bench/bench.py model.gguf --target aarch64-unknown-linux-musl --runner "qemu-aarch64 -cpu cortex-a53"

# An existing binary, with 4 threads and the plain NEON kernels
python3 bench/bench.py --binary ./model_arm64 --adb --threads 4 --extra='--kernels neon'
```

`model.gguf` can be any GGUF `aot-llm compile` accepts, or an `hf://org/repo:QUANT` reference (which downloads the file). The binary goes to `bench/out/` (ignored by git) unless `--output` says otherwise. Each measurement is one warm-up run (not counted; it pages the weights in) and `--runs` runs (default 3) of `--tokens` tokens (default 64) from `--prompt` (default: a Vietnamese sentence the model continues), greedy. `--compile-args=--sidecar` passes flags to the compiler; `python3 bench/bench.py --help` lists the rest.

On a phone, check `adb shell uname -m` first: the script refuses a device whose kernel is not `aarch64` (32-bit Android). adb on Android 6 and older returns stdout and stderr as one stream and no exit status; the script handles both.

## Recording a result

Pass `--json`: the file holds every run's raw statistics line, the generated text, the device (manufacturer, model, Android version and API level, ABI, kernel), the host, the compile command, the git commit and the GGUF's SHA-256. A number belongs in documentation only together with such a file, under `bench/results/`, named after the device and the model. Emulator numbers do not belong there.

There are no recorded results yet.

## Caveats

* **Warm, not cold.** The measured runs find the weights in the page cache, as repeated use of a phone does. The first run after a push or a reboot is slower; it is the warm-up here and is kept in the JSON (`warmup`).
* **Threads.** By default the binary uses `min(cores, 8)` threads, which on phones mixes fast and slow cores. Measure `--threads 4` (or the number of fast cores) as well.
* **Thermals.** Phones slow down when hot. Run with the screen on, not charging, after the phone has cooled, and compare runs in the JSON for a downward trend.
* **Emulation** (`--runner qemu-...`) reports the speed of the translated code on the host and the memory of the emulator process. Its purpose is the CI check that the three numbers are produced.

## Tests

```bash
python3 -m unittest discover -s bench -p 'test_*.py'
```

They use fake binaries that print a statistics line in the real format and a fake `adb`, so they need no model, emulator or phone.
