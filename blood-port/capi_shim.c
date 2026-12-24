/*
 * capi_shim.c — C99 trap-firewall shim for all 12 `bedrock.h` entrypoints built in Blood.
 *
 * Blood's `--emit staticlib` / `--emit cdylib` catches traps and returns 0 with
 * `blood_cdylib_last_trap() != 0`. Since `BEDROCK_OK == 0`, this shim intercepts any trap
 * and translates it into `BEDROCK_ERR_INTERNAL` (6) with a JSON diagnostic matching `catch_unwind`.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../crates/bedrock-capi/include/bedrock.h"

extern int32_t blood_cdylib_last_trap(void);
extern int32_t blood_last_trap_code(void);
extern const char *blood_last_trap_msg(void);

extern int32_t blood_bedrock_check(const BedrockModuleInput *modules, size_t module_count, char **out_diagnostics_json);
extern int32_t blood_bedrock_emit_ir(const BedrockModuleInput *module, bool optimize, char **out_ir, char **out_diagnostics_json);
extern int32_t blood_bedrock_emit_llvm(const BedrockModuleInput *module, const BedrockBuildOptions *options, char **out_llvm, char **out_diagnostics_json);
extern int32_t blood_bedrock_build(const BedrockModuleInput *modules, size_t module_count, const char *output_path, const BedrockBuildOptions *options, BedrockBuildStats *out_stats, char **out_diagnostics_json);
extern int32_t blood_bedrock_c_layout(uint32_t abi, const char *type_spec, char **out_json, char **out_diagnostics_json);
extern int32_t blood_bedrock_c_lower_sig(uint32_t abi, const char *params_spec, const char *ret_spec, bool variadic, char **out_json, char **out_diagnostics_json);
extern int32_t blood_bedrock_c_emit_extern_wrapper(uint32_t abi, const char *wrapper_name, const char *c_symbol, const char *params_spec, const char *ret_spec, const char *variadic_arg_specs, char **out_brir, char **out_diagnostics_json);
extern int32_t blood_bedrock_c_emit_export_wrapper(uint32_t abi, const char *export_c_symbol, const char *internal_fn_name, const char *params_spec, const char *ret_spec, char **out_brir, char **out_diagnostics_json);
#ifdef BEDROCK_TEST_HOOKS
extern int32_t blood_bedrock_force_trap(char **out_diagnostics_json);
#endif

static void bedrock_init_out(char **out_primary, char **out_diagnostics_json) {
    if (out_primary != NULL) { *out_primary = NULL; }
    if (out_diagnostics_json != NULL) { *out_diagnostics_json = NULL; }
}

static BedrockStatus bedrock_translate_trap(char **out_primary, char **out_diagnostics_json) {
    if (out_primary != NULL && *out_primary != NULL) {
        free(*out_primary);
        *out_primary = NULL;
    }
    if (out_diagnostics_json != NULL) {
        if (*out_diagnostics_json != NULL) {
            free(*out_diagnostics_json);
            *out_diagnostics_json = NULL;
        }
        int32_t code = blood_last_trap_code();
        const char *msg = blood_last_trap_msg();
        if (msg == NULL) { msg = "internal Blood runtime trap"; }
        size_t msg_len = strlen(msg);
        /* Worst-case JSON escape expands each byte to 6 bytes (\u00XX). */
        size_t esc_cap = (msg_len <= (SIZE_MAX - 256) / 6) ? (msg_len * 6 + 1) : 1;
        char *esc = (char *)malloc(esc_cap);
        if (esc != NULL) {
            size_t j = 0;
            if (esc_cap > 1) {
                for (size_t i = 0; i < msg_len; i++) {
                    unsigned char c = (unsigned char)msg[i];
                    if (c == '"' || c == '\\') {
                        esc[j++] = '\\';
                        esc[j++] = (char)c;
                    } else if (c == '\n') {
                        esc[j++] = '\\';
                        esc[j++] = 'n';
                    } else if (c == '\r') {
                        esc[j++] = '\\';
                        esc[j++] = 'r';
                    } else if (c == '\t') {
                        esc[j++] = '\\';
                        esc[j++] = 't';
                    } else if (c < 0x20) {
                        j += (size_t)snprintf(esc + j, esc_cap - j, "\\u%04x", (unsigned)c);
                    } else {
                        esc[j++] = (char)c;
                    }
                }
            }
            esc[j] = '\0';
            size_t cap = j + 192;
            char *buf = (char *)malloc(cap);
            if (buf != NULL) {
                snprintf(
                    buf, cap,
                    "{\"ok\":false,\"diagnostics\":[{\"severity\":\"error\",\"code\":\"E_INTERNAL_TRAP\",\"message\":\"Blood trap %d: %s\",\"file\":\"<capi>\",\"line\":0,\"col\":0}]}",
                    (int)code, esc
                );
                *out_diagnostics_json = buf;
            }
            free(esc);
        }
    }
    return BEDROCK_ERR_INTERNAL;
}

BedrockStatus bedrock_check(const BedrockModuleInput *modules, size_t module_count, char **out_diagnostics_json) {
    bedrock_init_out(NULL, out_diagnostics_json);
    int32_t rc = blood_bedrock_check(modules, module_count, out_diagnostics_json);
    if (blood_cdylib_last_trap() != 0) { return bedrock_translate_trap(NULL, out_diagnostics_json); }
    return (BedrockStatus)rc;
}

BedrockStatus bedrock_emit_ir(const BedrockModuleInput *module, bool optimize, char **out_ir, char **out_diagnostics_json) {
    bedrock_init_out(out_ir, out_diagnostics_json);
    int32_t rc = blood_bedrock_emit_ir(module, optimize, out_ir, out_diagnostics_json);
    if (blood_cdylib_last_trap() != 0) { return bedrock_translate_trap(out_ir, out_diagnostics_json); }
    return (BedrockStatus)rc;
}

BedrockStatus bedrock_emit_llvm(const BedrockModuleInput *module, const BedrockBuildOptions *options, char **out_llvm, char **out_diagnostics_json) {
    bedrock_init_out(out_llvm, out_diagnostics_json);
    int32_t rc = blood_bedrock_emit_llvm(module, options, out_llvm, out_diagnostics_json);
    if (blood_cdylib_last_trap() != 0) { return bedrock_translate_trap(out_llvm, out_diagnostics_json); }
    return (BedrockStatus)rc;
}

BedrockStatus bedrock_build(const BedrockModuleInput *modules, size_t module_count, const char *output_path, const BedrockBuildOptions *options, BedrockBuildStats *out_stats, char **out_diagnostics_json) {
    bedrock_init_out(NULL, out_diagnostics_json);
    if (out_stats != NULL) { out_stats->compiled = 0; out_stats->cached = 0; }
    int32_t rc = blood_bedrock_build(modules, module_count, output_path, options, out_stats, out_diagnostics_json);
    if (blood_cdylib_last_trap() != 0) { return bedrock_translate_trap(NULL, out_diagnostics_json); }
    return (BedrockStatus)rc;
}

BedrockStatus bedrock_c_layout(uint32_t abi, const char *type_spec, char **out_json, char **out_diagnostics_json) {
    bedrock_init_out(out_json, out_diagnostics_json);
    int32_t rc = blood_bedrock_c_layout(abi, type_spec, out_json, out_diagnostics_json);
    if (blood_cdylib_last_trap() != 0) { return bedrock_translate_trap(out_json, out_diagnostics_json); }
    return (BedrockStatus)rc;
}

BedrockStatus bedrock_c_lower_sig(uint32_t abi, const char *params_spec, const char *ret_spec, bool variadic, char **out_json, char **out_diagnostics_json) {
    bedrock_init_out(out_json, out_diagnostics_json);
    int32_t rc = blood_bedrock_c_lower_sig(abi, params_spec, ret_spec, variadic, out_json, out_diagnostics_json);
    if (blood_cdylib_last_trap() != 0) { return bedrock_translate_trap(out_json, out_diagnostics_json); }
    return (BedrockStatus)rc;
}

BedrockStatus bedrock_c_emit_extern_wrapper(uint32_t abi, const char *wrapper_name, const char *c_symbol, const char *params_spec, const char *ret_spec, const char *variadic_arg_specs, char **out_brir, char **out_diagnostics_json) {
    bedrock_init_out(out_brir, out_diagnostics_json);
    int32_t rc = blood_bedrock_c_emit_extern_wrapper(abi, wrapper_name, c_symbol, params_spec, ret_spec, variadic_arg_specs, out_brir, out_diagnostics_json);
    if (blood_cdylib_last_trap() != 0) { return bedrock_translate_trap(out_brir, out_diagnostics_json); }
    return (BedrockStatus)rc;
}

BedrockStatus bedrock_c_emit_export_wrapper(uint32_t abi, const char *export_c_symbol, const char *internal_fn_name, const char *params_spec, const char *ret_spec, char **out_brir, char **out_diagnostics_json) {
    bedrock_init_out(out_brir, out_diagnostics_json);
    int32_t rc = blood_bedrock_c_emit_export_wrapper(abi, export_c_symbol, internal_fn_name, params_spec, ret_spec, out_brir, out_diagnostics_json);
    if (blood_cdylib_last_trap() != 0) { return bedrock_translate_trap(out_brir, out_diagnostics_json); }
    return (BedrockStatus)rc;
}

#ifdef BEDROCK_TEST_HOOKS
BedrockStatus bedrock_test_force_trap(char **out_diagnostics_json) {
    bedrock_init_out(NULL, out_diagnostics_json);
    int32_t rc = blood_bedrock_force_trap(out_diagnostics_json);
    if (blood_cdylib_last_trap() != 0) { return bedrock_translate_trap(NULL, out_diagnostics_json); }
    return (BedrockStatus)rc;
}
#endif
