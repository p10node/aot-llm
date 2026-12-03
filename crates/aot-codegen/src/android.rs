//! Locating the Android NDK's clang, the linker of `*-linux-android*`
//! targets.
//!
//! Rust's Android targets link against bionic through the NDK: the driver
//! `<triple><api>-clang` in `<ndk>/toolchains/llvm/prebuilt/<host>/bin/`
//! knows the sysroot, the CRT objects and the API level, so the generated
//! project only needs its path as `linker` (see `emit::cargo_config`).
//!
//! A static `aarch64-unknown-linux-musl` executable needs none of this and
//! also runs on Android (from `adb shell`); the NDK target is for binaries
//! and libraries that must use bionic, such as a `--lib shared` model
//! library loaded by an app.

use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

/// Default API level: Android 5.0, the first release with 64-bit ARM and
/// the lowest level current NDKs build for. A binary linked for it also
/// runs on every later release.
pub const DEFAULT_API: u32 = 21;

/// Environment variables that may name the NDK, in order of preference
/// (`ANDROID_NDK_LATEST_HOME` is set on GitHub's hosted runners).
pub const NDK_ENV: &[&str] = &["ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "ANDROID_NDK_LATEST_HOME", "ANDROID_NDK"];

/// Whether `target` is an Android triple.
pub fn is_android(target: &str) -> bool {
    target.contains("-android")
}

/// Name of the NDK's clang driver for `target` at API level `api`, e.g.
/// `aarch64-linux-android21-clang`.
pub fn clang_name(target: &str, api: u32) -> Result<String> {
    let prefix = match target.split('-').next().unwrap_or("") {
        "aarch64" => "aarch64-linux-android",
        "armv7" | "thumbv7neon" => "armv7a-linux-androideabi",
        "x86_64" => "x86_64-linux-android",
        "i686" => "i686-linux-android",
        _ => bail!("unknown Android target {target:?}"),
    };
    Ok(format!("{prefix}{api}-clang{}", if cfg!(windows) { ".cmd" } else { "" }))
}

/// `toolchains/llvm/prebuilt/<host>` of the NDK. The macOS NDK keeps the
/// `darwin-x86_64` name for its universal binaries, Apple Silicon included.
fn host_tag() -> &'static str {
    if cfg!(target_os = "macos") {
        "darwin-x86_64"
    } else if cfg!(windows) {
        "windows-x86_64"
    } else {
        "linux-x86_64"
    }
}

/// The clang driver of the NDK at `ndk` for `target` at `api`.
pub fn clang_in(ndk: &Path, target: &str, api: u32) -> Result<PathBuf> {
    let p = ndk.join("toolchains").join("llvm").join("prebuilt").join(host_tag()).join("bin").join(clang_name(target, api)?);
    if !p.exists() {
        bail!("{} not found: is {} an Android NDK, and does it support API level {api}?", p.display(), ndk.display());
    }
    Ok(p)
}

/// Find the NDK: the first of [`NDK_ENV`] that is set, else the newest
/// `ndk/<version>` (or `ndk-bundle`) of the Android SDK named by
/// `ANDROID_HOME` / `ANDROID_SDK_ROOT` or installed by Android Studio in
/// its default location.
pub fn find_ndk() -> Result<PathBuf> {
    for v in NDK_ENV {
        if let Some(p) = std::env::var_os(v).filter(|p| !p.is_empty()) {
            return Ok(PathBuf::from(p));
        }
    }
    let mut sdks: Vec<PathBuf> = ["ANDROID_HOME", "ANDROID_SDK_ROOT"].iter().filter_map(std::env::var_os).filter(|p| !p.is_empty()).map(PathBuf::from).collect();
    if let Some(home) = std::env::var_os("HOME") {
        sdks.push(PathBuf::from(home).join(if cfg!(target_os = "macos") { "Library/Android/sdk" } else { "Android/Sdk" }));
    }
    for sdk in &sdks {
        if let Some(ndk) = newest_version_dir(&sdk.join("ndk")) {
            return Ok(ndk);
        }
        let bundle = sdk.join("ndk-bundle");
        if bundle.is_dir() {
            return Ok(bundle);
        }
    }
    bail!(
        "Android NDK not found: set ANDROID_NDK_HOME to an NDK directory (https://developer.android.com/ndk/downloads) or pass --linker <path to the NDK's {}>. \
         A static aarch64-unknown-linux-musl executable needs no NDK and also runs on Android from `adb shell`.",
        clang_name("aarch64-linux-android", DEFAULT_API).unwrap_or_default()
    )
}

/// The subdirectory of `dir` whose name is the highest dotted version
/// (`27.2.12479018` over `26.1.10909125`); other names are ignored.
fn newest_version_dir(dir: &Path) -> Option<PathBuf> {
    let mut best: Option<(Vec<u64>, PathBuf)> = None;
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let path = e.path();
        if !path.is_dir() {
            continue;
        }
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(v) = name.split('.').map(|p| p.parse::<u64>().ok()).collect::<Option<Vec<u64>>>() else {
            continue;
        };
        if best.as_ref().is_none_or(|(b, _)| v > *b) {
            best = Some((v, path));
        }
    }
    best.map(|(_, p)| p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("aot-android-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn clang_names() {
        let exe = if cfg!(windows) { ".cmd" } else { "" };
        assert_eq!(clang_name("aarch64-linux-android", 21).unwrap(), format!("aarch64-linux-android21-clang{exe}"));
        assert_eq!(clang_name("armv7-linux-androideabi", 23).unwrap(), format!("armv7a-linux-androideabi23-clang{exe}"));
        assert_eq!(clang_name("x86_64-linux-android", 30).unwrap(), format!("x86_64-linux-android30-clang{exe}"));
        assert!(clang_name("riscv64-linux-android", 35).is_err());
        assert!(is_android("aarch64-linux-android") && !is_android("aarch64-unknown-linux-musl"));
    }

    #[test]
    fn clang_inside_an_ndk() {
        let ndk = scratch("ndk");
        let bin = ndk.join("toolchains/llvm/prebuilt").join(host_tag()).join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let clang = bin.join(clang_name("aarch64-linux-android", 24).unwrap());
        std::fs::write(&clang, "").unwrap();
        assert_eq!(clang_in(&ndk, "aarch64-linux-android", 24).unwrap(), clang);
        // An API level the NDK does not have is an error that names the path.
        let e = clang_in(&ndk, "aarch64-linux-android", 21).unwrap_err().to_string();
        assert!(e.contains("aarch64-linux-android21-clang"), "{e}");
        let _ = std::fs::remove_dir_all(&ndk);
    }

    #[test]
    fn newest_ndk_version_wins() {
        let sdk = scratch("sdk");
        for v in ["25.2.9519653", "27.2.12479018", "26.1.10909125", "not-a-version"] {
            std::fs::create_dir_all(sdk.join(v)).unwrap();
        }
        std::fs::write(sdk.join("28.0.0"), "a file, not an NDK").unwrap();
        assert_eq!(newest_version_dir(&sdk).unwrap(), sdk.join("27.2.12479018"));
        assert!(newest_version_dir(&sdk.join("missing")).is_none());
        let _ = std::fs::remove_dir_all(&sdk);
    }
}
