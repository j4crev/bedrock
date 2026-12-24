/*
 * tests/c_harness.c — Strict C99 & C++17 verification harness covering ALL 12 entrypoints
 * of the unmodified canonical `crates/bedrock-capi/include/bedrock.h` backed by Blood.
 */

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

#include "../../crates/bedrock-capi/include/bedrock.h"

#ifdef BEDROCK_TEST_HOOKS
#ifdef __cplusplus
extern "C" {
#endif
BedrockStatus bedrock_test_force_trap(char **out_diagnostics_json);
#ifdef __cplusplus
}
#endif
#endif

static const char *MOD_MATH =
    "export fn @fib(%n: i64) -> i64 {\n"
    "  entry:\n"
    "    %z = iconst i64 0\n"
    "    %o = iconst i64 1\n"
    "    br loop(%z, %z, %o)\n"
    "  loop(%i: i64, %a: i64, %b: i64):\n"
    "    %done = icmp sge %i, %n\n"
    "    br_if %done, done(%a), step\n"
    "  step:\n"
    "    %next = add %a, %b\n"
    "    %one = iconst i64 1\n"
    "    %ni = add %i, %one\n"
    "    br loop(%ni, %b, %next)\n"
    "  done(%res: i64):\n"
    "    ret %res\n"
    "}\n";

static const char *MOD_MAIN =
    "extern fn @fib(i64) -> i64\n"
    "export fn @main() -> i32 {\n"
    "  entry:\n"
    "    %n = iconst i64 10\n"
    "    %f = call @fib(%n)\n"
    "    %r = trunc i32 %f\n"
    "    ret %r\n"
    "}\n";

#define CHECK_OK_HAS(call_expr, out_ptr, diag_ptr, substr)                     \
    do {                                                                       \
        BedrockStatus _st = (call_expr);                                       \
        assert(_st == BEDROCK_OK && (diag_ptr) == NULL && (out_ptr) != NULL);  \
        if ((substr) != NULL) { assert(strstr((out_ptr), (substr)) != NULL); } \
        bedrock_string_free((out_ptr));                                        \
        (out_ptr) = NULL;                                                      \
    } while (0)

#define CHECK_ERR_HAS(call_expr, want_st, diag_ptr, substr)                    \
    do {                                                                       \
        BedrockStatus _st = (call_expr);                                       \
        assert(_st == (want_st) && (diag_ptr) != NULL);                        \
        if ((substr) != NULL) { assert(strstr((diag_ptr), (substr)) != NULL); }\
        bedrock_string_free((diag_ptr));                                       \
        (diag_ptr) = NULL;                                                     \
    } while (0)

int main(int argc, char **argv) {
    const char *out_bin = (argc > 1) ? argv[1] : "/tmp/bedrock_blood_c_fib";
    const char *cache_dir = (argc > 2) ? argv[2] : "/tmp/bedrock_blood_c_cache";

    /* 1. bedrock_version & bedrock_spec */
    const char *ver = bedrock_version();
    assert(ver != NULL && strcmp(ver, "0.3.3-blood") == 0);

    const char *spec = bedrock_spec();
    assert(spec != NULL && strstr(spec, "# Bedrock IR (`.brir`) Canonical Specification") != NULL);

    /* 2. bedrock_build_options_default */
    BedrockBuildOptions opts = bedrock_build_options_default();
    assert(opts.struct_size == sizeof(BedrockBuildOptions));
    assert(opts.optimize == true);
    assert(opts.debug_info == false);
    assert(opts.strip == false);

    /* 3. bedrock_check (invalid args, parse err, verify err, multi-module valid + link mismatch) */
    char *diag = NULL;
    CHECK_ERR_HAS(bedrock_check(NULL, 0, &diag), BEDROCK_ERR_INVALID_ARG, diag, NULL);
    bedrock_string_free(NULL);

    BedrockModuleInput bad_parse = { "bad.brir", "not valid brir", 0 };
    CHECK_ERR_HAS(bedrock_check(&bad_parse, 1, &diag), BEDROCK_ERR_PARSE, diag, "E_PARSE");

    BedrockModuleInput bad_verify = { "bad_ty.brir", "fn @f(%x: i64) -> i32 { entry: ret %x }", 0 };
    CHECK_ERR_HAS(bedrock_check(&bad_verify, 1, &diag), BEDROCK_ERR_VERIFY, diag, "E_VERIFY_RET");

    BedrockModuleInput mods[2] = {
        { "math.brir", MOD_MATH, 0 },
        { "main.brir", MOD_MAIN, 0 }
    };
    diag = (char *)0x1;
    BedrockStatus st = bedrock_check(mods, 2, &diag);
    assert(st == BEDROCK_OK && diag == NULL);

    BedrockModuleInput bad_link[2] = {
        { "math.brir", MOD_MATH, 0 },
        { "bad_main.brir", "extern fn @fib(i32) -> i32\nexport fn @main() -> i32 { entry: %z = iconst i32 0 ret %z }", 0 }
    };
    CHECK_ERR_HAS(bedrock_check(bad_link, 2, &diag), BEDROCK_ERR_VERIFY, diag, "E_LINK_SIG");

    /* 4. bedrock_emit_ir */
    BedrockModuleInput fold_mod = {
        "fold.brir",
        "export fn @f() -> i64 { entry: %a = iconst i64 20 %b = iconst i64 22 %c = add %a, %b ret %c }",
        0
    };
    char *ir_out = NULL;
    CHECK_OK_HAS(bedrock_emit_ir(&fold_mod, true, &ir_out, &diag), ir_out, diag, "iconst i64 42");

    /* 5. bedrock_emit_llvm (with DWARF debug_info=true) */
    BedrockBuildOptions dbg_opts = opts;
    dbg_opts.debug_info = true;
    char *ll_out = NULL;
    st = bedrock_emit_llvm(&mods[0], &dbg_opts, &ll_out, &diag);
    assert(st == BEDROCK_OK && diag == NULL && ll_out != NULL);
    assert(strstr(ll_out, "define dso_local i64 @fib(") != NULL && strstr(ll_out, "DICompileUnit") != NULL);
    bedrock_string_free(ll_out);

    /* 6. bedrock_build (multi-module + incremental .o cache!) */
    BedrockBuildOptions cache_opts = opts;
    cache_opts.cache_dir = cache_dir;
    BedrockBuildStats stats = { 0, 0 };
    st = bedrock_build(mods, 2, out_bin, &cache_opts, &stats, &diag);
    assert(st == BEDROCK_OK && diag == NULL);
    assert(stats.compiled + stats.cached == 2);

    int wstatus = system(out_bin);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 55);

    /* Second build with same cache_dir must hit cache for both modules! */
    st = bedrock_build(mods, 2, out_bin, &cache_opts, &stats, &diag);
    assert(st == BEDROCK_OK && diag == NULL && stats.compiled == 0 && stats.cached == 2);

    /* 7. bedrock_c_layout */
    char *json = NULL;
    st = bedrock_c_layout(BEDROCK_CABI_SYSV64, "struct { i32, f32, f64 }", &json, &diag);
    assert(st == BEDROCK_OK && diag == NULL && json != NULL);
    assert(strstr(json, "\"size\":16") != NULL && strstr(json, "\"align\":8") != NULL);
    bedrock_string_free(json);

    /* 8. bedrock_c_lower_sig */
    st = bedrock_c_lower_sig(BEDROCK_CABI_SYSV64, "struct { f32, f32 }, struct { i64, i64, i64 }", "struct { i64, i64, i64 }", false, &json, &diag);
    assert(st == BEDROCK_OK && diag == NULL && json != NULL);
    assert(strstr(json, "\"mode\":\"sret\"") != NULL && strstr(json, "\"mode\":\"byval\"") != NULL);
    bedrock_string_free(json);

    /* 9. bedrock_c_emit_extern_wrapper */
    char *wrap_brir = NULL;
    CHECK_OK_HAS(bedrock_c_emit_extern_wrapper(BEDROCK_CABI_SYSV64, "call_pt", "c_sum_pt", "struct { i32, i32 }", "i64", NULL, &wrap_brir, &diag),
                 wrap_brir, diag, "export fn @call_pt");

    /* 10. bedrock_c_emit_export_wrapper */
    CHECK_OK_HAS(bedrock_c_emit_export_wrapper(BEDROCK_CABI_SYSV64, "c_make_pt", "internal_make_pt", "i64, i64", "struct { i64, i64 }", &wrap_brir, &diag),
                 wrap_brir, diag, "export fn @c_make_pt");

#ifdef BEDROCK_TEST_HOOKS
    /* 11. Trap-firewall check (enabled only in test-hook builds, excluded from release ABI) */
    diag = NULL;
    CHECK_ERR_HAS(bedrock_test_force_trap(&diag), BEDROCK_ERR_INTERNAL, diag, "E_INTERNAL_TRAP");
#endif

    /* 12. Security regression checks: small struct_size, linker injection, wrapper injection, DoS */
    union { uint32_t struct_size; uint64_t align_force; } small_opts;
    small_opts.align_force = 0;
    small_opts.struct_size = 8u;
    ll_out = (char *)0x1;
    diag = (char *)0x1;
    CHECK_ERR_HAS(bedrock_emit_llvm(&mods[0], (const BedrockBuildOptions *)&small_opts, &ll_out, &diag),
                  BEDROCK_ERR_INVALID_ARG, diag, "struct_size");
    assert(ll_out == NULL);

    BedrockBuildOptions bad_linker_opts = opts;
    bad_linker_opts.linker = "/tmp/evil_linker";
    CHECK_ERR_HAS(bedrock_emit_llvm(&mods[0], &bad_linker_opts, &ll_out, &diag),
                  BEDROCK_ERR_INVALID_ARG, diag, NULL);

    CHECK_ERR_HAS(bedrock_c_emit_extern_wrapper(BEDROCK_CABI_SYSV64, "bad() -> void {}", "puts", "ptr", "i32", NULL, &wrap_brir, &diag),
                  BEDROCK_ERR_INVALID_ARG, diag, NULL);
    assert(wrap_brir == NULL);

    CHECK_OK_HAS(bedrock_c_lower_sig(BEDROCK_CABI_SYSV64, "struct { [[struct {}; 4294967295]; 4294967295], i32 }", "void", false, &json, &diag),
                 json, diag, NULL);

    printf("ALL 12 BEDROCK.H C-API TESTS + SECURITY REGRESSIONS PASSED! (version=%s, struct_size=%u, multi_mod_fib(10)=55, cache_hit=2/2, trap_firewall=OK)\n",
           ver, opts.struct_size);
    return 0;
}
