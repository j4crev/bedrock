# `bedrock` Blood Port

Full-stack port of the Bedrock compiler toolkit from Rust to **Blood `0.0.30`** on branch `blood-port` (keeping the existing Rust workspace completely untouched).

## Ported Architecture

| Blood Module | Rust Counterpart | Coverage |
| --- | --- | --- |
| `i128.blood` | Rust `i128` / `u128` | Two's-complement `Int128` (decimal/hex/binary parse & format, wrapping `+`/`-`/`*`, bitwise/shifts, signed & unsigned cmp, width truncation) |
| `ir.blood` | `bedrock-ir/src/ir.rs` | Full IR type system (scalars, `i128`/`u128`, fixed SIMD `v16u8..v4f64`, scalable SIMD `nxv16u8..nxv2f64`, High-IR `soa<@S>`, `stream<T>`, `region`), all decls (`data`, `soa`, `tbaa`, `dbg_type`, `extern fn`, `trap_handler`, `fn`/`tail fn`), all instructions & terminators |
| `builder.blood`, `ssa.blood` | `bedrock-ir/src/{builder,ssa}.rs` | Programmatic `ModuleBuilder` + `FnCursor` and Braun et al. (2013) `SsaBuilder` |
| `lexer.blood`, `parser_types.blood`, `parser.blood` | `bedrock-ir/src/parser/` | Complete `.brir` lexer & recursive-descent parser matching `docs/brir-spec.md` |
| `printer.blood` | `bedrock-ir/src/printer.rs` | Canonical round-trip `.brir` printer |
| `verify.blood` | `bedrock-ir/src/verify/` | Single-module verifier (dominators, SSA def-before-use, types, atomics, ABI firewalls, scoped region escape/use-after-exit) + cross-module `verify_modules_link` |
| `opt_soa.blood`, `opt_region.blood`, `opt_inline.blood`, `opt_bounds.blood`, `opt.blood` | `bedrock-opt` | SoA 64B-aligned columnar lowering, `stream_*` loop fusion, scoped bump-pointer region lowering (1KB stack fast-path + overflow chunks), function inlining, redundant `trap_if` elimination, constant/branch folding, iterative DCE |
| `llvm_helpers.blood`, `llvm.blood` | `bedrock-backend/src/llvm/` | Full LLVM 17+ opaque-pointer `.ll` emitter (fixed & scalable SIMD, atomics, `cmpxchg`, multi-value returns, `tailcc`/`musttail`, TBAA, `!alias.scope`/`!noalias`, `!invariant.load`, `!nonnull`, `!range`, `!llvm.loop`, `switch`, `asm`, DWARF `-g`) |
| `layout.blood`, `c_abi.blood` | `bedrock-sdk/src/{layout,c_abi}.rs` | `LayoutEngine` (`struct`/`packed struct`/`union`/`array`/`align`/`enum`), SysV64 & AAPCS64/Darwin C ABI lowering, variadic default promotions, `emit_c_extern_wrapper_brir` & `emit_c_export_wrapper_brir` |
| `diagnostics.blood`, `driver.blood` | `bedrock-sdk/src/{diagnostics,driver}.rs` | `@derive(std.Json)` diagnostics, parallel multi-module compilation (`std.sys.run_batch`), content-hashed incremental `.o` cache, LTO, PGO (`merge_pgo_profiles`), target triple/CPU/features, linker selection |
| `spec.blood`, `cli.blood` | `bedrock-cli/src/main.rs` | Embedded `docs/brir-spec.md` + full CLI (`spec`, `doctor`, `check`, `emit-ir`, `emit-llvm`, `build`, `pgo-merge`) |
| `capi.blood`, `capi_shim.c` | `bedrock-capi/src/lib.rs` | **All 12 `crates/bedrock-capi/include/bedrock.h` entrypoints** with C99 trap-firewall shim translating Blood traps (`0` + `blood_cdylib_last_trap() != 0`) into `BEDROCK_ERR_INTERNAL` (`6`) |
| `bedrock_tests.blood`, `full_suite_tests.blood`, `tests/c_harness.c` | Workspace test suites | 25 Blood tests (unit, `std.Tape` property tests, `MemFs`, live `clang` e2e) + strict C99 & C++17 harness covering all 12 `bedrock.h` APIs |

## Running

```sh
export PATH="$HOME/.blood/bin:$PATH"
cd blood-port

blood check && blood lint --offline && blood test

# Build native CLI binary
blood build bedrock.main -o build/bedrock-blood
./build/bedrock-blood doctor
./build/bedrock-blood spec | head -n 5

# Build hardened, single-file C ABI static & shared libraries (exporting ONLY the 12 bedrock.h symbols)
./build_capi.sh

# Run strict C99 & C++17 tests covering all 12 bedrock.h entrypoints against release libbedrock.{a,so}
clang -std=c99 -Wall -Wextra -Werror tests/c_harness.c build/libbedrock.a -lpthread -ldl -lm -o build/c_static && ./build/c_static build/fib_c_static build/cache_c_static
clang++ -std=c++17 -Wall -Wextra -Werror -x c++ tests/c_harness.c -x none build/libbedrock.a -lpthread -ldl -lm -o build/cpp_static && ./build/cpp_static build/fib_cpp_static build/cache_cpp_static
clang -std=c99 -Wall -Wextra -Werror tests/c_harness.c -Lbuild -lbedrock -Wl,-rpath,'$ORIGIN' -o build/c_shared && ./build/c_shared build/fib_c_shared build/cache_c_shared

# Optional: verify trap-firewall translation (`BEDROCK_TEST_HOOKS` test-only build)
blood build bedrock --emit cdylib -o build/libbedrock_blood.so
clang -std=c99 -Wall -Wextra -Werror -DBEDROCK_TEST_HOOKS -fPIC -shared capi_shim.c -Lbuild -lbedrock_blood -Wl,-rpath,'$ORIGIN' -o build/libbedrock_capi_test.so
clang -std=c99 -Wall -Wextra -Werror -DBEDROCK_TEST_HOOKS tests/c_harness.c -Lbuild -lbedrock_capi_test -lbedrock_blood -Wl,-rpath,'$ORIGIN' -o build/c_trap_test && ./build/c_trap_test build/fib_c_trap build/cache_c_trap
```
