//! Workarounds for upstream llama-cpp-sys-2 (0.1.161) windows-gnu issues.
//!
//! 1. Missing ggml archives: the vendored ggml CMakeLists removes the
//!    static-library `lib` prefix on Win32/MinGW ("remove the lib prefix on
//!    win32 mingw"), producing `ggml.a` / `ggml-base.a` / `ggml-cpu.a`. The
//!    sys crate's build script however only globs `lib*.a` for the
//!    windows-gnu target, so the ggml archives are never linked and the
//!    final link fails with undefined `ggml_*` / `ggml_backend_*` symbols.
//!    This script copies them to `lib`-prefixed names in the sys install
//!    lib dir and links them (plus `cpp-httplib`, which llama-common needs
//!    and which the sys crate does not install into that dir).
//!
//!    Location: primarily via `DEP_LLAMA_GGML_CMAKE_DIR` (sys declares
//!    `links = "llama"` and emits `ggml_cmake_dir=<sys-out>/lib/cmake`;
//!    rpchat-core depends on the sys crate directly to receive it, which
//!    also orders this build script after the sys one). A filesystem scan
//!    of cargo's build directory is kept as fallback. As a belt-and-braces
//!    measure for clean builds, poll for ggml.a for up to 5 minutes in
//!    case this script somehow starts before the sys cmake install.
//!
//! 2. C++ runtime: LLVM-MinGW here ships libc++ (no libstdc++) and the
//!    gcc-mode linker driver does not add a C++ runtime for Rust links, so
//!    link libc++/libc++abi statically (locating the lib dir through the
//!    C++ compiler, the same trick the sys crate uses for libstdc++), and
//!    advapi32 for ggml-cpu's registry probes (the sys crate only emits
//!    advapi32 for MSVC targets).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn main() {
    // `vulkan` feature (E1): the sys cmake install also produces
    // ggml-vulkan.a (no `lib` prefix on MinGW, same as the others), which
    // needs the same lib-prefixed copy + explicit static link or the
    // final link fails with undefined ggml_vulkan_* symbols. Cargo sets
    // CARGO_FEATURE_VULKAN for this crate's build script when enabled.
    let vulkan = std::env::var_os("CARGO_FEATURE_VULKAN").is_some();
    // Everything below is a windows-gnu (MinGW) workaround: MSVC builds get
    // their link directives from llama-cpp-sys-2 itself and the archives are
    // .lib files the sys crate links by name, so skip the whole dance (the
    // bounded wait would otherwise stall every MSVC CI build for 5 minutes
    // per lib dir waiting for a ggml.a that never appears).
    let target = std::env::var("TARGET").unwrap_or_default();
    let mingw = target.contains("windows-gnu");
    if mingw {
        let mut archives: Vec<&str> = vec!["ggml.a", "ggml-base.a", "ggml-cpu.a"];
        if vulkan {
            archives.push("ggml-vulkan.a");
        }
        let lib_dirs = candidate_lib_dirs();
        for lib_dir in &lib_dirs {
            wait_for_archives(lib_dir, vulkan);
        }
        let mut found_ggml = false;
        let mut found_vulkan = false;
        let mut found_httplib = false;
        for lib_dir in &lib_dirs {
            if !lib_dir.join("ggml.a").is_file() {
                continue;
            }
            for archive in &archives {
                copy_lib_prefixed(lib_dir, archive);
            }
            found_ggml = true;
            if vulkan {
                found_vulkan = lib_dir.join("libggml-vulkan.a").is_file();
            }
            if copy_httplib(lib_dir) {
                found_httplib = true;
            }
        }

        if !found_ggml {
            println!("cargo:warning=rpchat-core build.rs: ggml.a not found in {lib_dirs:?}; \
                      final link will likely fail with undefined ggml symbols");
        }
        if vulkan && !found_vulkan {
            println!("cargo:warning=rpchat-core build.rs: vulkan feature on but \
                      libggml-vulkan.a not found in {lib_dirs:?}; final link will \
                      likely fail with undefined ggml_vulkan symbols (check \
                      VULKAN_SDK / portable SDK extract via scripts/env.ps1)");
        }
        if found_ggml {
            // Dependents before dependencies for traditional static linking.
            let libs: &[&str] = if found_vulkan {
                &["ggml-vulkan", "ggml", "ggml-cpu", "ggml-base"]
            } else {
                &["ggml", "ggml-cpu", "ggml-base"]
            };
            for lib in libs {
                println!("cargo:rustc-link-lib=static={lib}");
            }
        }
        if found_httplib {
            println!("cargo:rustc-link-lib=static=cpp-httplib");
        }
    }

    if mingw {
        if let Some(dir) = compiler_lib_dir_for("libc++.a") {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
        println!("cargo:rustc-link-lib=static=c++");
        println!("cargo:rustc-link-lib=static=c++abi");
        println!("cargo:rustc-link-lib=advapi32");
    }
}

/// Lib dirs from DEP_LLAMA_GGML_CMAKE_DIR, else from a cargo build-dir scan.
fn candidate_lib_dirs() -> Vec<PathBuf> {
    if let Ok(cmake_dir) = std::env::var("DEP_LLAMA_GGML_CMAKE_DIR") {
        // The sys crate emits ggml_cmake_dir=<sys-out>/lib/cmake (the cmake
        // package dir, verified to contain a ggml subdir), so the install
        // lib dir is its parent: <sys-out>/lib.
        if let Some(lib_dir) = Path::new(&cmake_dir).parent().map(Path::to_path_buf) {
            return vec![lib_dir];
        }
    }

    let Some(out_dir) = std::env::var_os("OUT_DIR").map(PathBuf::from) else {
        return Vec::new();
    };
    let mut pkg_dirs: Vec<PathBuf> = Vec::new();
    for ancestor in out_dir.ancestors() {
        let modern = ancestor.join("llama-cpp-sys-2");
        if modern.is_dir() {
            pkg_dirs.push(modern);
        }
        if let Ok(entries) = std::fs::read_dir(ancestor) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                if name.starts_with("llama-cpp-sys-2-") && entry.path().is_dir() {
                    pkg_dirs.push(entry.path());
                }
            }
        }
        if !pkg_dirs.is_empty() {
            break;
        }
    }

    let mut lib_dirs = Vec::new();
    for pkg_dir in &pkg_dirs {
        if pkg_dir.join("out").join("lib").is_dir() {
            lib_dirs.push(pkg_dir.join("out").join("lib"));
        }
        if let Ok(entries) = std::fs::read_dir(pkg_dir) {
            for entry in entries.flatten() {
                let lib = entry.path().join("out").join("lib");
                if lib.is_dir() {
                    lib_dirs.push(lib);
                }
            }
        }
    }
    lib_dirs
}

/// On a clean build the sys cmake install may still be running when this
/// script starts; wait (bounded) for ggml.a (and ggml-vulkan.a when the
/// vulkan feature is on) to appear.
fn wait_for_archives(lib_dir: &Path, vulkan: bool) {
    let deadline = Instant::now() + Duration::from_secs(300);
    let ready = |lib_dir: &Path| {
        lib_dir.join("ggml.a").is_file()
            && (!vulkan || lib_dir.join("ggml-vulkan.a").is_file())
    };
    while !ready(lib_dir) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(250));
    }
}

fn copy_httplib(lib_dir: &Path) -> bool {
    // <sys-out>/lib -> <sys-out>/build/vendor/cpp-httplib/libcpp-httplib.a
    let Some(sys_out) = lib_dir.parent() else {
        return false;
    };
    let src = sys_out
        .join("build")
        .join("vendor")
        .join("cpp-httplib")
        .join("libcpp-httplib.a");
    if !src.is_file() {
        return false;
    }
    let dst = lib_dir.join("libcpp-httplib.a");
    if !dst.is_file() && std::fs::copy(&src, &dst).is_err() {
        println!("cargo:warning=could not copy libcpp-httplib.a into {lib_dir:?}");
        return false;
    }
    true
}

fn compiler_lib_dir_for(archive: &str) -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("MINGW_LIB_DIR") {
        let dir = PathBuf::from(dir);
        if dir.join(archive).is_file() {
            return Some(dir);
        }
    }
    let compiler = std::env::var("CXX")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "clang++".to_string());
    let output = std::process::Command::new(&compiler)
        .arg(format!("--print-file-name={archive}"))
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let path = Path::new(&path);
    if path.is_file() {
        path.parent().map(Path::to_path_buf)
    } else {
        None
    }
}

fn copy_lib_prefixed(lib_dir: &Path, archive: &str) {
    let src = lib_dir.join(archive);
    if !src.is_file() {
        return;
    }
    let dst = lib_dir.join(format!("lib{archive}"));
    if !dst.is_file() {
        if let Err(e) = std::fs::copy(&src, &dst) {
            println!("cargo:warning=could not copy {archive} to {dst:?}: {e}");
        }
    }
}
