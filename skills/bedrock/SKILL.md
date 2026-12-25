---
name: bedrock
description: Build a compiled native programming language frontend using the Bedrock compiler toolkit (Rust `bedrock-sdk`, `bedrock` CLI, or C/Zig/Go/Python `libbedrock`). Use when designing, implementing, lowering, debugging, or optimizing a language compiler targeting Bedrock IR (`.brir`).
---

# Building a Language Frontend with Bedrock

Use this skill when building or maintaining a compiler frontend targeting **Bedrock** (`bedrock-sdk`, `bedrock` CLI, or `libbedrock`).

## 1. Verify the Toolchain & Load Authoritative References

Run these first before emitting any IR:

```sh
bedrock doctor --diagnostics=json   # verify clang 17+, linker, archiver, and llvm-profdata
bedrock spec                        # full canonical .brir IR specification
bedrock guide                       # concrete lowering recipes (alias: bedrock spec --lowering)
```

If Bedrock is not installed yet:
- **CLI + `libbedrock`** (Linux/macOS `x86_64`/`aarch64`, installs into `~/.local`):
  ```sh
  curl -fsSL https://raw.githubusercontent.com/j4crev/bedrock/main/install.sh | sh
  ```
- **Rust frontends:** `cargo add bedrock-sdk` (re-exports all of `bedrock-ir` as `bedrock_sdk::ir`).

Repository references when cloned or fetched:
- IR reference: `docs/brir-spec.md` (same text as `bedrock spec`)
- Lowering recipes: `docs/lowering-guide.md` (same text as `bedrock guide`)
- High-level optimization passes: `docs/optimizations.md`
- C API header: `crates/bedrock-capi/include/bedrock.h`
- Reference compilers:
  - Rust: `examples/minilang/` and `crates/bedrock-sdk/tests/reflang.rs`
  - Non-Rust (Zig): `examples/zig-frontend/`

## 2. Choose the Integration Path

| Frontend Language | Recommended Integration | How to Compile |
| :--- | :--- | :--- |
| **Rust** | `bedrock-sdk` crate | Build IR in-process with `ModuleBuilder` + `IrBuilder`, verify with `module.verify()`, compile with `compile_and_link` / `compile_and_run_captured`. |
| **Non-Rust (fastest start)** | Emit `.brir` text + `bedrock` CLI | Pipe or write `.brir` files, validate with `bedrock check - --diagnostics=json`, build/run with `bedrock build` / `bedrock run`. |
| **Non-Rust (single-binary compiler)** | Emit `.brir` text + embed `libbedrock` | Include `bedrock.h`, call `bedrock_check` / `bedrock_build`, link `libbedrock.a` (or `-L"$HOME/.local/lib" -Wl,-rpath,"$HOME/.local/lib" -lbedrock`). |

## 3. Recommended Incremental Build Loop

Build the frontend in small, verified vertical slices instead of writing all lowering up front:

1. **Bootstrap `main`:** Emit a minimal program returning an exit code and calling `puts`, verify it (`bedrock check - --diagnostics=json` or `module.verify()`), and execute it (`bedrock run` or `compile_and_run_captured`).
2. **Expressions, locals & control flow:**
   - **Rust:** Use `IrBuilder`'s integrated SSA (`declare_named_var` / `def_var` / `use_var` / `seal_block` / `b.finish()?`) — do not use legacy `FnBuilder` or hand-build block parameters.
   - **Non-Rust:** Either emit block parameters directly or allocate mutable locals with `stack_alloc <size>, align <N>` + `load`/`store` (LLVM `mem2reg` promotes them to registers at `-O3`).
3. **Aggregates & enums:**
   - **Rust:** Use `LayoutEngine` (`struct_layout`, `array_layout`, `enum_layout` and their `*_ir` / `*_struct_field_ir` methods).
   - **Non-Rust:** Query exact target layouts with `bedrock_c_layout` (or mirror C ABI alignment/padding rules) and dispatch enum tags with `switch`.
4. **C FFI (structs, unions, variadics):**
   - **Rust:** Use `bedrock_sdk::c_abi` (`CExternFn`, `define_c_fn`, `unpack_c_params`, `emit_c_ret`).
   - **Non-Rust:** Use `bedrock_c_lower_sig`, `bedrock_c_emit_extern_wrapper`, and `bedrock_c_emit_export_wrapper` in `libbedrock` instead of hand-coding SysV64/AAPCS64 struct classification or variadic promotions.
5. **Source locations & DWARF debugging:** Attach `@loc("file.src":line:col)` (`b.set_loc(...)`) and `dbg_var` / `dbg_type` so traps and `-g` debuggers map back to source lines.
6. **Inspect & verify on every error:** Use `bedrock check file.brir --diagnostics=json` for single-pass recovery with spans and `fix_hint`s, `bedrock opt file.brir --dump-passes` to inspect High-IR lowering, and `bedrock emit-llvm file.brir` to inspect generated LLVM IR.

## 4. Common Pitfalls (Especially from LLVM Muscle Memory)

Avoid these frequent first-try mistakes when generating `.brir` or calling `bedrock-sdk`/`libbedrock`:

- **No `phi` instructions:** Bedrock uses block parameters (`br loop(%init)` → `loop(%i: u64):`). Never emit LLVM `phi`.
- **Entry block cannot have parameters:** Function arguments belong in `fn @name(%a: i64)` — block 0 (`entry:`) cannot take block parameters. If a loop branches back to the start of a function, insert a thin `entry:` block that branches to `loop(%a):`.
- **Unannotated `load`/`store` default to `align 1`:** Always attach `[align=N]` (or `load_aligned` / `MemAttrs::new().with_natural_align(ty)`) when natural alignment is guaranteed, otherwise LLVM emits unaligned loads/stores and inhibits vectorization.
- **No implicit signed/unsigned coercion:** `i64` and `u64` are distinct types. Use `bitcast u64 %x` (zero-cost) for same-width reinterpretation, and `zext`/`sext`/`trunc` for width changes.
- **Discard unused non-void call results with `_`:** Writing `call @puts(%p)` alone is a syntax/verify error when `@puts` returns `i32`. Write `_ = call @puts(%p)` (and `%sum, _ = uadd_overflow %a, %b`).
- **Guard `sdiv`/`srem`/`udiv`/`urem` and shifts:** Division by zero, signed `INT_MIN / -1`, and shifts `>= bit_width` are immediate UB in LLVM. Emit explicit `trap_if` / branches or masks matching your language's semantics.
- **`stack_alloc` locals vs. `region` / `stream<T>`:** `stack_alloc` is hoisted to function entry and outlives `region_enter`..`region_exit`. Never store a `region` handle, `stream<T>`, or `region_alloc` pointer in a `stack_alloc` slot (`E_VERIFY_REGION`); keep them in SSA values or inside the same region.
- **Attach `[loop(...)]` to the back-edge:** Place `[loop(...)]` (or `b.set_loop_hint(...)`) on the latch branch jumping *back* to the loop header, not on the header's exit `br_if`.
- **`fn` vs. `tail fn` ABI firewall:** Never pass a `tail fn` to `func_addr`, `call_indirect`, or `func @f`; use `tail_func_addr`, `tail_call_indirect`, and `tail_func @f`.
- **C strings must be NUL-terminated:** Emit `data unnamed_addr @msg = "Hello\0"` (or `mb.intern_cstr(...)`) when passing to C functions like `puts`/`printf`.
- **Variadic C calls in raw `.brir`:** Promote `f32` → `f64` (`fpext`) and sub-`i32` ints/`bool` → `i32` (`sext`/`zext`) manually, or use `c_abi::emit_c_call_variadic` / `bedrock_c_emit_extern_wrapper`.
- **Linking `libbedrock`:** When linking dynamically, pass `-Wl,-rpath,"$HOME/.local/lib"` alongside `-L"$HOME/.local/lib" -lbedrock` so Linux (`libbedrock.so`) and macOS (`@rpath/libbedrock.dylib`) locate the library at runtime. When linking `libbedrock.a` statically with non-`clang` linkers (such as Zig's linker on Linux), also link `gcc_s` (`-lgcc_s`) for Rust unwind symbols alongside `pthread`, `dl`, and `m`.

## 5. High-Value Optimization Facts to Emit

Feed LLVM facts your frontend knows statically (see `bedrock guide` §6):
- **Memory & aliasing:** `[align=N]`, `tbaa @Type`, `nonnull` / `range=LO..HI` on loads, `noalias` / `nocapture` / `writeonly` / `noundef` on params, `data unnamed_addr` for deduplicated constants.
- **Functions & control flow:** `[pure, readonly, argmem_read, argmem_readwrite, willreturn, speculatable, noundef, noinline, alwaysinline, cold]`, `assume %cond`, `br_if ... [likely]`/`[unlikely]`, `trap_handler @fn`, `region_enter(%alloc, %free)`.
- **Math, SIMD & loops:** Granular fast-math flags (`reassoc`, `contract`, `nnan`, ...), back-edge `[loop(...)]`, `bf16_dot`, `memcmp`/`memeq`, `stream_find_any`, `nxv*` scalable SIMD, and `asm`.
- **Release builds:** `--lto=full` (`LtoMode::Full` / `BEDROCK_LTO_FULL`), PGO (`--pgo-generate` / `--pgo-use`), and `-Oz` / `--strip` for small binaries.
