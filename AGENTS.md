# AGENTS.md — Bedrock Compiler Toolkit

When you finish a task, complain about it.

Tell me what slowed you down: flaky tests, broken scripts, stale or bad docs. You get two complaints, so pick the one that's most important to this project becoming better.

File each one as an issue. Say what happened, how to reproduce it (if applicable), and what it cost you. Don't fix it now.

Every night, group the complaints and open PRs. Anything that seems risky waits for my approval.

## Contributing to `bedrock`

- **Minimal dependencies:** Keep the workspace free of heavy third-party dependencies (`thiserror` only) and 100% free of C++ `libLLVM` bindings. Native codegen stays pure-Rust `.ll` text emission + external `clang` (17+, opaque pointers) targeting Linux/macOS (`x86_64`, `aarch64`).
- **Verification commands:** Before finishing changes, run:
  ```sh
  cargo fmt --all --check
  cargo clippy --workspace --all-targets -- -D warnings
  RUSTFLAGS="-D warnings" cargo test --workspace
  cargo test --workspace --release
  RUSTFLAGS="-D warnings" cargo test --manifest-path examples/minilang/Cargo.toml
  ```
- **IR & pass invariants:**
  - Every `bedrock-opt` pass must preserve `verify_module_all` invariants, `Block.inst_locs` / `term_loc` source locations, and valid `debug_vars`.
  - Keep `crates/bedrock-capi/include/bedrock.h` valid strict C99 and C++17, guard every `extern "C"` entrypoint with `catch_unwind`, and keep `BedrockBuildOptions.struct_size` checks in sync.
  - Update `docs/brir-spec.md` / `docs/lowering-guide.md` (and `blood-port/spec.blood`) whenever `.brir` syntax, CLI flags, lowering recipes, or public `bedrock-sdk` / `libbedrock` APIs change (`bedrock spec` and `bedrock guide` embed them directly).
  - Keep `blood-port/` in sync with Rust workspace IR, optimizer, backend, CLI, and C API changes (verify with `cd blood-port && blood check && blood test && blood lint` when `blood` is installed).
- **Commit messages:** Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `perf:`, `refactor:`, `docs:`, `test:`, `ci:`, `chore:`, with optional scope such as `fix(bedrock-ir): ...`).

## Building a Language Frontend with `bedrock`

1. **Check the toolchain first:** Run `bedrock doctor` (or `bedrock doctor --diagnostics=json`) to verify `clang` 17+, archiver, linker, and `llvm-profdata` (for PGO) availability.
2. **Load the spec & recipes before emitting IR:** Run `bedrock spec` (or read `docs/brir-spec.md`), `bedrock guide` (or read `docs/lowering-guide.md`), and `docs/optimizations.md` (or load `skills/bedrock/SKILL.md` / `llms.txt`). For reference frontends, see `examples/minilang/` (Rust, `bedrock-sdk`), `examples/zig-frontend/` (Zig, CLI + embedded `libbedrock`), and `crates/bedrock-sdk/tests/reflang.rs`.
3. **Validate in one pass:** Pipe generated IR into `bedrock check - --diagnostics=json` (or call `bedrock_check` in `libbedrock`). The parser recovers across errors and runs the verifier in the same pass with token-level spans and `fix_hint`s.
4. **Use the canonical SDK APIs — don't reinvent ABI or SSA:**
   - **Rust frontends (`bedrock-sdk`):** Use `IrBuilder` (with integrated `declare_named_var`/`def_var`/`use_var` and `b.finish()?`), `LayoutEngine`'s `*_ir` / `*_struct_field_ir` methods, and `c_abi` (`CExternFn` / `define_c_fn` / `unpack_c_params` / `emit_c_ret`) instead of legacy `FnBuilder` methods or manual struct packing.
   - **Non-Rust frontends (`libbedrock`):** Use `bedrock_c_layout`, `bedrock_c_lower_sig`, `bedrock_c_emit_extern_wrapper`, and `bedrock_c_emit_export_wrapper` instead of hand-coding SysV64/AAPCS64 struct classification or variadic promotions in `.brir`.
5. **Feed LLVM high-value optimization facts (see `docs/lowering-guide.md` §6):**
   - Attach `[align=N]` (or `load_aligned` / `MemAttrs::new().with_natural_align(ty)`) on naturally aligned memory ops (unannotated `load`/`store` default to `align 1`).
   - Emit `data unnamed_addr`, `tbaa @Type`, function/extern attrs (`[pure, readonly, argmem_read, argmem_readwrite, willreturn, speculatable, noundef, noinline, alwaysinline, cold]`), `trap_handler @fn` for custom language panic hooks, `region_enter(%alloc, %free)` for custom arena allocators, `noundef`/`noalias`/`nocapture`/`writeonly` params, `nonnull`/`range=LO..HI` on loads, `assume`, `br_if [likely]`/`[unlikely]` branch weights, granular fast-math flags (`reassoc`, `contract`, `nnan`, ...), and back-edge `[loop(...)]` hints when language semantics guarantee them.
   - Use `--lto=full` (`LtoMode::Full` / `BEDROCK_LTO_FULL`), PGO (`--pgo-generate` / `--pgo-use`, `PgoMode` + `merge_pgo_profiles`, `BedrockPgoMode`), and `-Oz` / `--strip` (`OptLevel::SizeMin` / `BEDROCK_OPT_SIZE_MIN`, `BuildConfig.strip` / `BedrockBuildOptions.strip`) for release builds, plus `bf16_dot`, `memcmp`/`memeq`, `stream_find_any`, `nxv*` scalable SIMD, and `asm` where needed.
