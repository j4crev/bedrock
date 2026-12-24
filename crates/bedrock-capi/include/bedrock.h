/*
 * bedrock.h — C API for the Bedrock compiler toolkit (libbedrock).
 *
 * Embeds Bedrock's .brir verifier, optimizer, LLVM backend, and linker driver
 * directly into non-Rust host compilers (C, C++, Go, Zig, Python, Swift, etc.).
 *
 * All heap strings returned via `out_*` parameters are NUL-terminated UTF-8 and
 * must be released with `bedrock_string_free()`. Passing NULL to `bedrock_string_free()`
 * is a safe no-op.
 *
 * Platform support: Linux and macOS (x86_64 and aarch64). Requires `clang` on PATH
 * when compiling to native objects, libraries, or executables.
 */

#ifndef BEDROCK_H
#define BEDROCK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Result status codes returned by Bedrock C API functions. */
typedef enum BedrockStatus {
    BEDROCK_OK              = 0,
    BEDROCK_ERR_INVALID_ARG = 1,
    BEDROCK_ERR_PARSE       = 2,
    BEDROCK_ERR_VERIFY      = 3,
    BEDROCK_ERR_BACKEND     = 4,
    BEDROCK_ERR_IO          = 5,
    BEDROCK_ERR_INTERNAL    = 6
} BedrockStatus;

/** Native artifact kind produced by `bedrock_build()`. */
typedef enum BedrockOutputKind {
    BEDROCK_OUTPUT_EXECUTABLE = 0,
    BEDROCK_OUTPUT_OBJECT     = 1,
    BEDROCK_OUTPUT_STATIC_LIB = 2,
    BEDROCK_OUTPUT_SHARED_LIB = 3
} BedrockOutputKind;

/** Link-Time Optimization mode for native builds. */
typedef enum BedrockLtoMode {
    BEDROCK_LTO_NONE = 0,
    BEDROCK_LTO_THIN = 1,
    BEDROCK_LTO_FULL = 2
} BedrockLtoMode;

/** Profile-Guided Optimization (PGO) mode for native builds. */
typedef enum BedrockPgoMode {
    BEDROCK_PGO_NONE     = 0,
    BEDROCK_PGO_GENERATE = 1,
    BEDROCK_PGO_USE      = 2
} BedrockPgoMode;

/** Optimization level override for `BedrockBuildOptions.opt_level`. */
typedef enum BedrockOptLevel {
    /** Follow `BedrockBuildOptions.optimize` (`true` -> `-O3`, `false` -> `-O0`). */
    BEDROCK_OPT_DEFAULT = 0,
    /** `-O0`: no optimization (fastest compile). */
    BEDROCK_OPT_NONE    = 1,
    /** `-O1`: basic optimizations. */
    BEDROCK_OPT_O1      = 2,
    /** `-O2`: balanced production optimizations. */
    BEDROCK_OPT_O2      = 3,
    /** `-O3`: aggressive speed optimizations. */
    BEDROCK_OPT_SPEED   = 4,
    /** `-Os`: optimize for binary size. */
    BEDROCK_OPT_SIZE     = 5,
    /** `-Oz`: aggressively minimize binary size. */
    BEDROCK_OPT_SIZE_MIN = 6
} BedrockOptLevel;

/** Target C ABI selector for layout calculation and C FFI wrapper generation. */
typedef enum BedrockCAbi {
    /** Current host C ABI (SysV AMD64 on x86_64, AAPCS64 on Linux aarch64, Darwin AAPCS64 on macOS aarch64). */
    BEDROCK_CABI_HOST           = 0,
    /** System V AMD64 ABI (Linux/macOS x86_64). */
    BEDROCK_CABI_SYSV64         = 1,
    /** ARM64 Procedure Call Standard (Linux/ELF aarch64). */
    BEDROCK_CABI_AAPCS64        = 2,
    /** Apple Darwin ARM64 Procedure Call Standard (macOS aarch64). */
    BEDROCK_CABI_AAPCS64_DARWIN = 3
} BedrockCAbi;

/**
 * In-memory Bedrock IR (`.brir`) module descriptor.
 *
 * - `name`: optional display/module name (e.g. "main.brir"); NULL defaults to "module_<index>.brir".
 * - `source`: UTF-8 `.brir` text buffer (required, must be non-NULL).
 * - `source_len`: byte length of `source`, or 0 to treat `source` as a NUL-terminated C string.
 */
typedef struct BedrockModuleInput {
    const char *name;
    const char *source;
    size_t      source_len;
} BedrockModuleInput;

/**
 * Configuration for `bedrock_build()` and `bedrock_emit_llvm()`.
 *
 * Always initialize with `bedrock_build_options_default()` before customizing fields.
 */
typedef struct BedrockBuildOptions {
    /** Must be `sizeof(BedrockBuildOptions)` (or 0). */
    uint32_t           struct_size;
    /** Run `bedrock-opt` + LLVM speed optimizations (default: true). */
    bool               optimize;
    /** Emit DWARF debug information (default: false). */
    bool               debug_info;
    /** Artifact type (`BedrockOutputKind`, default: `BEDROCK_OUTPUT_EXECUTABLE`). */
    uint32_t           output_kind;
    /** LTO mode (`BedrockLtoMode`, default: `BEDROCK_LTO_NONE`). */
    uint32_t           lto;
    /** Optional LLVM target triple (e.g. "aarch64-unknown-linux-gnu"); NULL = host. */
    const char        *target_triple;
    /** Optional CPU target (e.g. "native", "x86-64-v3"); NULL = portable host baseline. */
    const char        *cpu;
    /** Optional array of target feature strings (e.g. "avx2", "-sse4.2"). */
    const char *const *features;
    /** Number of entries in `features`. */
    size_t             features_count;
    /** Optional system linker name ("lld", "mold", etc.); NULL = system default. */
    const char        *linker;
    /** Optional directory path for content-hashed incremental `.o` caching. */
    const char        *cache_dir;
    /**
     * Optional array of trusted clang-driver / linker arguments (e.g. "-lm", "helper.o").
     * SECURITY: Forwarded directly to `clang` during linking; never populate from untrusted input.
     */
    const char *const *extra_link_args;
    /** Number of entries in `extra_link_args`. */
    size_t             extra_link_args_count;
    /** Optional optimization level (`BedrockOptLevel`, default: `BEDROCK_OPT_DEFAULT`). */
    uint32_t           opt_level;
    /** Profile-Guided Optimization mode (`BedrockPgoMode`, default: `BEDROCK_PGO_NONE`). */
    uint32_t           pgo_mode;
    /** Optional PGO path (output dir for `BEDROCK_PGO_GENERATE`, or `.profdata` file for `BEDROCK_PGO_USE`). */
    const char        *pgo_path;
    /** Strip symbol tables from linked executables/shared libraries (`-Wl,-s`/`-Wl,-S`; ignored with `debug_info`). */
    bool               strip;
} BedrockBuildOptions;

/** Incremental compilation statistics returned by `bedrock_build()`. */
typedef struct BedrockBuildStats {
    size_t compiled;
    size_t cached;
} BedrockBuildStats;

/**
 * Returns the static NUL-terminated Bedrock version string (e.g. "0.1.0").
 * The returned pointer is statically allocated and must NOT be freed.
 */
const char *bedrock_version(void);

/**
 * Returns the static NUL-terminated canonical Bedrock IR (`.brir`) specification.
 * The returned pointer is statically allocated and must NOT be freed.
 */
const char *bedrock_spec(void);

/** Returns a `BedrockBuildOptions` struct populated with recommended defaults. */
BedrockBuildOptions bedrock_build_options_default(void);

/**
 * Frees a NUL-terminated string allocated by Bedrock (such as `out_ir`, `out_llvm`,
 * or `out_diagnostics_json`). Passing NULL is a safe no-op.
 */
void bedrock_string_free(char *str);

/**
 * Parses and verifies one or more in-memory `.brir` modules, including cross-module
 * symbol and ABI linkage checks when `module_count > 1`.
 *
 * If `out_diagnostics_json` is non-NULL, it is always initialized to NULL on entry and
 * populated with a JSON diagnostics payload (`{"ok":false,"diagnostics":[...]}`) on error.
 */
BedrockStatus bedrock_check(
    const BedrockModuleInput *modules,
    size_t                    module_count,
    char                    **out_diagnostics_json
);

/**
 * Parses, verifies, optionally optimizes, and formats a single `.brir` module into
 * canonical `.brir` text stored in `*out_ir`.
 *
 * Both `out_ir` and `out_diagnostics_json` (if non-NULL) are initialized to NULL on entry
 * and must be freed with `bedrock_string_free()` when non-NULL on return.
 */
BedrockStatus bedrock_emit_ir(
    const BedrockModuleInput *module,
    bool                      optimize,
    char                    **out_ir,
    char                    **out_diagnostics_json
);

/**
 * Parses, verifies, lowers High IR, and emits LLVM `.ll` text for a single `.brir` module.
 *
 * Passing `options == NULL` uses `bedrock_build_options_default()`.
 */
BedrockStatus bedrock_emit_llvm(
    const BedrockModuleInput  *module,
    const BedrockBuildOptions *options,
    char                     **out_llvm,
    char                     **out_diagnostics_json
);

/**
 * Parses, verifies, optimizes, compiles, and links one or more in-memory `.brir` modules
 * into a native executable, `.o` object file, `.a` static library, or `.so`/`.dylib`
 * shared library at `output_path`.
 *
 * - `options`: optional build configuration; NULL uses `bedrock_build_options_default()`.
 * - `out_stats`: optional pointer receiving compiled vs cached module counts.
 * - `out_diagnostics_json`: optional pointer receiving structured JSON diagnostics on error.
 */
BedrockStatus bedrock_build(
    const BedrockModuleInput  *modules,
    size_t                     module_count,
    const char                *output_path,
    const BedrockBuildOptions *options,
    BedrockBuildStats         *out_stats,
    char                     **out_diagnostics_json
);

/**
 * Computes exact target-ABI memory layout (size, alignment, field offsets, array stride,
 * or tagged enum tag/payload offsets) for a type specification string and returns JSON
 * in `*out_json`.
 *
 * Type syntax:
 *   - Scalars: `bool`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `i128`, `u128`, `f32`, `f64`, `ptr`
 *   - Structs: `struct { i32, f32, f64 }`, `packed struct { u8, u64 }`
 *   - Unions:  `union { i64, f64 }`
 *   - Arrays:  `[f32; 4]`
 *   - Align:   `align(16) struct { i32 }`
 *   - Enums:   `enum { (), (i64, i32) }` or `enum(u16) { (), (u8) }`
 */
BedrockStatus bedrock_c_layout(
    uint32_t     abi,
    const char  *type_spec,
    char       **out_json,
    char       **out_diagnostics_json
);

/**
 * Lowers a C function signature (`params_spec` -> `ret_spec`) under `abi` (SysV64 / AAPCS64)
 * and returns a structured JSON description of the flattened `.brir` parameter types,
 * `byval`/`sret` attributes, return types, and per-parameter pass modes in `*out_json`.
 *
 * - `params_spec`: comma-separated C types (or NULL/"" for zero fixed params).
 * - `ret_spec`: C return type (or NULL/""/"void" for void return).
 */
BedrockStatus bedrock_c_lower_sig(
    uint32_t     abi,
    const char  *params_spec,
    const char  *ret_spec,
    bool         variadic,
    char       **out_json,
    char       **out_diagnostics_json
);

/**
 * Emits a verified `.brir` module defining an exported, ABI-agnostic wrapper function
 * `@wrapper_name` that calls an external C function `c_symbol` using full SysV64/AAPCS64
 * ABI lowering (structs/unions by value, `byval`, `sret`, and variadic default promotions).
 *
 * Calling convention of the generated `@wrapper_name`:
 *   - Scalar params (fixed and variadic) are passed directly as their Bedrock scalar types.
 *   - Aggregate params (`struct`, `packed struct`, `union`, `[T; N]`) are passed as `ptr`.
 *   - Scalar returns are returned directly; `void` returns `void`.
 *   - Aggregate returns take a trailing `ptr` out-pointer parameter and return `void`.
 *
 * - `variadic_arg_specs`: NULL for non-variadic C functions; non-NULL (including "") declares
 *   `c_symbol` as variadic (`...`) and promotes/passes the listed variadic argument types.
 */
BedrockStatus bedrock_c_emit_extern_wrapper(
    uint32_t     abi,
    const char  *wrapper_name,
    const char  *c_symbol,
    const char  *params_spec,
    const char  *ret_spec,
    const char  *variadic_arg_specs,
    char       **out_brir,
    char       **out_diagnostics_json
);

/**
 * Emits a verified `.brir` module defining a C-ABI-exported function `@export_c_symbol`
 * (accepting/returning structs and unions by value under `abi`) that unpacks its C parameters
 * and forwards to a uniform Bedrock function `@internal_fn_name` (scalars + aggregate `ptr`s +
 * optional trailing aggregate out-`ptr`).
 */
BedrockStatus bedrock_c_emit_export_wrapper(
    uint32_t     abi,
    const char  *export_c_symbol,
    const char  *internal_fn_name,
    const char  *params_spec,
    const char  *ret_spec,
    char       **out_brir,
    char       **out_diagnostics_json
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BEDROCK_H */
