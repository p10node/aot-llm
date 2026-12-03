# 64-bit ARM: Linux boards and Android phones

aot-llm builds a model binary for 64-bit ARM in two ways:

| `--target`                   | output                                                                             | needs on the build machine                                                                               | runs on                                                                                                                                                                                     |
|------------------------------|------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `aarch64-unknown-linux-musl` | one static executable, no libc or loader needed                                     | `rustup target add aarch64-unknown-linux-musl` (links with the `rust-lld` that comes with Rust)          | any Linux with a 64-bit ARM kernel: boards and servers, and Android phones from `adb shell`, whatever their Android version                                                                   |
| `aarch64-linux-android`      | an executable, or a `--lib` library, linked against Android's libc (bionic)        | `rustup target add aarch64-linux-android` and the [Android NDK](https://developer.android.com/ndk/downloads) | Android 5.0 (API 21) and later with a 64-bit userspace (`--android-api` raises the level); the `--lib shared` library is what an app loads                                                     |

For running a model from a shell on a phone, the static musl executable is the simpler choice: it does not depend on the Android release or its libc. The NDK target is for code that has to live inside an Android app.

## Build

```bash
cargo build --release                                  # the compiler, for the host
rustup target add aarch64-unknown-linux-musl
./target/release/aot-llm compile --model model.gguf --output ./model_arm64 --target aarch64-unknown-linux-musl
file ./model_arm64   # ELF 64-bit LSB executable, ARM aarch64, version 1 (SYSV), statically linked, stripped
```

No cross C toolchain is involved: the generated project's `.cargo/config.toml` links with `rust-lld` and the musl C runtime bundled with the Rust target. This works the same from macOS (Apple Silicon or Intel) and from x86-64 Linux.

With the Android NDK:

```bash
rustup target add aarch64-linux-android
export ANDROID_NDK_HOME=$HOME/Library/Android/sdk/ndk/<version>   # optional, see below
./target/release/aot-llm compile --model model.gguf --output ./model_android --target aarch64-linux-android
./target/release/aot-llm compile --model model.gguf --output ./libmodel --target aarch64-linux-android --lib shared   # libmodel.so + aot_llm.h
```

The compiler looks for the NDK in `ANDROID_NDK_HOME`, `ANDROID_NDK_ROOT`, `ANDROID_NDK_LATEST_HOME` and `ANDROID_NDK`, then for the newest `ndk/<version>` of the Android SDK (`ANDROID_HOME`, `ANDROID_SDK_ROOT`, or Android Studio's default location), and links with that NDK's `aarch64-linux-android<API>-clang`. `--android-api N` picks the API level (default 21, Android 5.0, the first release with 64-bit ARM; the binary also runs on every later release). `--linker PATH` overrides the linker for any `--target`, for example a GNU cross compiler for `aarch64-unknown-linux-gnu`. With `--lib static` the compiler prints the line that links a C program against the library with the NDK's clang.

`--system` / `--prefix` (a KV cache baked at build time) need to run the binary during the build, so they are not available with `--target`.

## Run on a phone

```bash
adb shell uname -m                  # must print aarch64
adb push model_arm64 /data/local/tmp/
adb shell chmod 755 /data/local/tmp/model_arm64
adb shell "/data/local/tmp/model_arm64 --info"
adb shell "/data/local/tmp/model_arm64 --chat --prompt 'Thủ đô của Việt Nam là gì?' -n 64"
```

* **32-bit Android does not work.** Many low-cost phones run a 32-bit Android (`armeabi-v7a`) even on a 64-bit CPU; `uname -m` then prints `armv7l` or `armv8l` and no aarch64 binary can run. aot-llm has no 32-bit ARM support.
* **Kernels are picked at startup.** The NEON kernels come in two sets: `neon+dotprod` for cores with the ARMv8.2 dot-product extension (Cortex-A55, A75 and later), and plain `neon` for the ARMv8.0 cores of older phones (Cortex-A53, A57, A72, A73). `--info` prints the set detected; `--kernels neon` forces the plain one.
* **Threads.** Phones mix fast and slow cores, and every parallel region of a decoding step waits for its slowest worker. The default is `min(cores, 8)`; compare it with `-t 4` (or the number of fast cores) using the benchmark below before choosing.
* **Memory.** The weights are mapped from the binary itself, so they are read from flash on first use (the first run after a push is slower) and count as resident memory once touched. They are clean file pages, which the kernel can drop under memory pressure and read again later (slowly) rather than swap.
* **Page size.** The executable's segments are aligned to 64 KiB, so one binary runs on kernels with 4 KiB pages (older phones) and with 16 KiB pages (supported since Android 15).

## Test without a phone

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml), job `aarch64-linux`) cross-compiles the unit and kernel tests and the end-to-end models for `aarch64-unknown-linux-musl` on x86-64 and runs them under `qemu-aarch64` twice: with `-cpu cortex-a53` (no dot product, so the plain NEON kernels) and `-cpu max` (the `neon+dotprod` kernels). The end-to-end tests compare the logits of every architecture against an f32 reference, as on the other platforms. Job `android` builds and links an executable, a static library (with `examples/c/main.c`) and a shared library with the runner's NDK; it does not run them, which needs a device.

The same on a Linux machine (qemu's user mode does not exist for macOS; use a Linux VM or container there):

```bash
sudo apt-get install qemu-user
rustup target add aarch64-unknown-linux-musl
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="qemu-aarch64 -cpu cortex-a53"
cargo test --workspace --release --exclude aot-llm --target aarch64-unknown-linux-musl
AOT_E2E_TARGET=aarch64-unknown-linux-musl AOT_E2E_RUNNER="qemu-aarch64 -cpu cortex-a53" cargo test -p aot-llm --release
```

Emulation checks that the ARM code paths compute the right thing. It says nothing about the speed or memory of a phone: qemu translates every instruction, and the resident memory it reports is the emulator's.

## Measure

[`bench/`](../bench/README.md) compiles any GGUF, runs it on this machine, under an emulator or on a phone over adb, and prints decode speed, peak resident memory and binary size:

```bash
python3 bench/bench.py model.gguf --target aarch64-unknown-linux-musl --adb --json bench/results/<device>-<model>.json
```

No phone measurements are recorded in this repository yet; [`bench/README.md`](../bench/README.md) describes how to add one.

## Limits

* 32-bit ARM (`armeabi-v7a`, `armv7-*` targets) is not supported.
* On aarch64 the weights sit in `.rodata`, which code addresses within ±4 GB, so a model whose weights approach 4 GB may fail to link (x86-64 puts them in a large-data section; nothing equivalent is done for ARM). This has not been tried; phone-sized models are far below it.
* No GPU path on Android: inference runs on the CPU (the GPU backend is Metal, Apple only).
