use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn locate_profile_dir() -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    for ancestor in exe.ancestors() {
        if ancestor.join("libbedrock.a").exists() {
            return ancestor.to_path_buf();
        }
        if let Some(name) = ancestor.file_name().and_then(|s| s.to_str()) {
            if name == "debug" || name == "release" {
                return ancestor.to_path_buf();
            }
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .unwrap_or(manifest_dir);
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root.join("target"));
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    target_dir.join(profile)
}

fn locate_staticlib() -> PathBuf {
    let profile_dir = locate_profile_dir();
    let lib_path = profile_dir.join("libbedrock.a");
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let is_release = profile_dir
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s == "release")
        .unwrap_or(false);

    // Always invoke Cargo so `libbedrock.a` stays in sync with current sources
    // even when a stale archive exists in a cached `target/` directory.
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args(["build", "-p", "bedrock-capi", "--lib"]);
    if is_release {
        cmd.arg("--release");
    }
    let status = cmd
        .current_dir(manifest_dir)
        .status()
        .expect("failed to invoke cargo to build libbedrock.a");
    assert!(status.success(), "cargo build -p bedrock-capi failed");
    assert!(
        lib_path.exists(),
        "expected static library at {}",
        lib_path.display()
    );
    lib_path
}

#[test]
fn c99_host_program_links_libbedrock_a_and_compiles_native_binary() {
    let lib_path = locate_staticlib();
    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("include");

    let out_dir = std::env::temp_dir().join(format!("bedrock-capi-clink-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).unwrap();

    let host_c = out_dir.join("host_compiler.c");
    let host_bin = out_dir.join("host_compiler");
    let produced_bin = out_dir.join("compiled_app");

    let c_source = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bedrock.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: host_compiler <output_binary>\n");
        return 2;
    }

    const char *ver = bedrock_version();
    if (!ver || strlen(ver) == 0) {
        fprintf(stderr, "empty version\n");
        return 3;
    }

    const char *spec = bedrock_spec();
    if (!spec || strstr(spec, "Bedrock IR") == NULL) {
        fprintf(stderr, "unexpected spec\n");
        return 4;
    }

    const char *helper_src =
        "export fn @compute(%x: i32) -> i32 {\n"
        "  entry:\n"
        "    %two = iconst i32 2\n"
        "    %r = mul %x, %two\n"
        "    ret %r\n"
        "}\n";

    const char *main_src =
        "data @msg = \"compiled via libbedrock.a!\\0\"\n"
        "extern fn @puts(ptr) -> i32\n"
        "extern fn @compute(i32) -> i32\n"
        "fn @main() -> i32 {\n"
        "  entry:\n"
        "    %p = data_addr @msg\n"
        "    _ = call @puts(%p)\n"
        "    %in = iconst i32 21\n"
        "    %res = call @compute(%in)\n"
        "    ret %res\n"
        "}\n";

    BedrockModuleInput modules[2];
    modules[0].name = "helper.brir";
    modules[0].source = helper_src;
    modules[0].source_len = 0;
    modules[1].name = "main.brir";
    modules[1].source = main_src;
    modules[1].source_len = strlen(main_src);

    char *diag = NULL;
    BedrockStatus st = bedrock_check(modules, 2, &diag);
    if (st != BEDROCK_OK) {
        fprintf(stderr, "check failed (%d): %s\n", (int)st, diag ? diag : "(null)");
        bedrock_string_free(diag);
        return 5;
    }
    bedrock_string_free(diag);

    /* Confirm bad IR returns structured JSON diagnostics (verify + parse) */
    BedrockModuleInput bad_verify = { "bad.brir", "fn @oops() -> i32 { entry: ret }", 0 };
    st = bedrock_check(&bad_verify, 1, &diag);
    if (st != BEDROCK_ERR_VERIFY || !diag || strstr(diag, "\"E_VERIFY_TYPE\"") == NULL) {
        fprintf(stderr, "expected verify error JSON, got st=%d diag=%s\n", (int)st, diag ? diag : "(null)");
        bedrock_string_free(diag);
        return 6;
    }
    bedrock_string_free(diag);

    BedrockModuleInput bad_parse = { "syntax.brir", "fn @broken( { }", 0 };
    st = bedrock_check(&bad_parse, 1, &diag);
    if (st != BEDROCK_ERR_PARSE || !diag || strstr(diag, "\"E_PARSE\"") == NULL) {
        fprintf(stderr, "expected parse error JSON, got st=%d diag=%s\n", (int)st, diag ? diag : "(null)");
        bedrock_string_free(diag);
        return 6;
    }
    bedrock_string_free(diag);

    /* Emit LLVM IR via C API */
    BedrockBuildOptions opts = bedrock_build_options_default();
    if (opts.struct_size != sizeof(BedrockBuildOptions)) {
        fprintf(stderr, "struct_size mismatch: %u vs %zu\n", opts.struct_size, sizeof(BedrockBuildOptions));
        return 7;
    }
    char *llvm_ir = NULL;
    st = bedrock_emit_llvm(&modules[0], &opts, &llvm_ir, &diag);
    if (st != BEDROCK_OK || !llvm_ir || strstr(llvm_ir, "define dso_local i32 @compute(") == NULL) {
        fprintf(stderr, "emit_llvm failed (%d): %s\n", (int)st, diag ? diag : "(null)");
        bedrock_string_free(llvm_ir);
        bedrock_string_free(diag);
        return 8;
    }
    bedrock_string_free(llvm_ir);
    bedrock_string_free(diag);

    /* Build standalone native executable */
    BedrockBuildStats stats = {0, 0};
    st = bedrock_build(modules, 2, argv[1], &opts, &stats, &diag);
    if (st != BEDROCK_OK) {
        fprintf(stderr, "build failed (%d): %s\n", (int)st, diag ? diag : "(null)");
        bedrock_string_free(diag);
        return 9;
    }
    if (stats.compiled != 2 || stats.cached != 0) {
        fprintf(stderr, "unexpected stats: compiled=%zu cached=%zu\n", stats.compiled, stats.cached);
        return 10;
    }
    bedrock_string_free(diag);
    return 0;
}
"#;
    fs::write(&host_c, c_source).unwrap();

    let clang_bin = std::env::var("BEDROCK_CLANG").unwrap_or_else(|_| "clang".to_string());
    let use_sanitizers = std::env::var("BEDROCK_CAPI_SANITIZERS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let mut clang = Command::new(&clang_bin);
    clang.args([
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        include_dir.to_str().unwrap(),
        host_c.to_str().unwrap(),
        lib_path.to_str().unwrap(),
        "-o",
        host_bin.to_str().unwrap(),
    ]);
    if use_sanitizers {
        clang.args([
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-g",
        ]);
    }

    #[cfg(target_os = "linux")]
    clang.args(["-lpthread", "-ldl", "-lm"]);

    #[cfg(target_os = "macos")]
    clang.args(["-lpthread", "-lm"]);

    let compile_out = clang.output().expect("clang must be installed");
    assert!(
        compile_out.status.success(),
        "failed to compile/link C host against {}:\nstdout:\n{}\nstderr:\n{}",
        lib_path.display(),
        String::from_utf8_lossy(&compile_out.stdout),
        String::from_utf8_lossy(&compile_out.stderr)
    );

    let mut host_cmd = Command::new(&host_bin);
    host_cmd.arg(&produced_bin);
    if use_sanitizers {
        // Avoid false positives from Rust std/test globals while still catching real leaks/UB/OOB.
        host_cmd.env("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1");
        #[cfg(target_os = "linux")]
        host_cmd.env("ASAN_OPTIONS", "detect_leaks=1:halt_on_error=1");
    }
    let host_run = host_cmd
        .output()
        .expect("failed to execute C host compiler");
    assert!(
        host_run.status.success(),
        "C host compiler failed (exit {:?}):\nstderr:\n{}",
        host_run.status.code(),
        String::from_utf8_lossy(&host_run.stderr)
    );

    let app_run = Command::new(&produced_bin)
        .output()
        .expect("failed to execute Bedrock-compiled binary");
    assert_eq!(app_run.status.code(), Some(42));
    assert_eq!(
        String::from_utf8_lossy(&app_run.stdout).trim(),
        "compiled via libbedrock.a!"
    );

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn header_is_clean_c99_and_cpp17() {
    let header = Path::new(env!("CARGO_MANIFEST_DIR")).join("include/bedrock.h");
    let clang_bin = std::env::var("BEDROCK_CLANG").unwrap_or_else(|_| "clang".to_string());
    for (lang, std_flag) in [("c-header", "-std=c99"), ("c++-header", "-std=c++17")] {
        let out = Command::new(&clang_bin)
            .args([
                "-x",
                lang,
                std_flag,
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Werror",
                header.to_str().unwrap(),
            ])
            .output()
            .expect("clang must be installed");
        assert!(
            out.status.success(),
            "header failed syntax check for {lang} {std_flag}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
