# Bedrock IR (`.brir`) Canonical Specification

This document is the concise, authoritative reference for emitting valid Bedrock IR (`.brir`) text or constructing modules via `bedrock_sdk::ir` (which re-exports `bedrock_ir`: `ModuleBuilder`, `IrBuilder`, `FnBuilder`, and `SsaBuilder`). You can print this spec anytime with `bedrock spec`.

---

## 1. Lexical Conventions

- **Comments:** `; ...` or `// ...` until end of line.
- **Global symbols:** `@name` matching `@[A-Za-z_][A-Za-z0-9_.]*`.
  - Default C linker symbol replaces `.` with `_` (unless explicitly overridden via `= "c_sym"` on `extern fn` or `extern data`).
- **Local SSA values:** `%name` matching `%[A-Za-z0-9_]+` (conventionally starting with a letter or `_`).
  - Every SSA value in a function must have a unique definition that dominates all uses.
  - Discard binding `_` may appear in an instruction's LHS to discard unused return value(s) (e.g. `_ = call @puts(%s)` or `_, %ok = uadd_overflow %a, %b`).
- **Basic block labels:** `ident` matching `[A-Za-z_][A-Za-z0-9_]*`.
- **String / byte literals:** `"..."` supporting `\n`, `\r`, `\t`, `\\`, `\"`, `\0`, and `\xHH`.
- **Numbers:**
  - Integers: decimal (`-42`, `1_000_000`), hex (`0xff`, `-0x10`, `0xDEAD_BEEF`), binary (`0b1010_0101`).
  - Floats: decimal/scientific (`3.5`, `1e-6`), infinities (`inf`, `-inf`), and NaNs (`nan`, `-nan`, `NaN`, `-NaN`).
  - Keyword constants in `iconst`: `iconst bool true`, `iconst bool false`, `iconst ptr null`.

---

## 2. Type System

| Category | Types |
| :--- | :--- |
| Void (returns only) | `void` |
| Boolean | `bool` |
| Signed integers | `i8`, `i16`, `i32`, `i64`, `i128` |
| Unsigned integers | `u8`, `u16`, `u32`, `u64`, `u128` |
| Floating-point | `f32`, `f64` |
| Opaque pointer | `ptr` |
| Integer SIMD vectors | `v16u8`, `v32u8`, `v64u8`, `v8i16`, `v8u16`, `v4i32`, `v8i32`, `v16i32`, `v2i64`, `v4i64` |
| Float SIMD vectors | `v4f32`, `v8f32`, `v16f32`, `v2f64`, `v4f64` |
| Scalable SIMD vectors | `nxv16u8`, `nxv8i16`, `nxv8u16`, `nxv4i32`, `nxv2i64`, `nxv4f32`, `nxv2f64` (ARM SVE / RISC-V RVV `<vscale x N x T>`) |
| High-IR SoA table | `soa<@Schema>` |
| High-IR lazy stream | `stream<T>` (`T` is any scalar or `ptr`) |
| High-IR scoped region | `region` (lexical arena handle; non-parameter, non-returnable, non-storable) |

---

## 3. Top-Level Declarations

### Static & Thread-Local Data
```brir
data @hello = "hello\0"
data unnamed_addr @shared_msg = "merged across modules\0"
data mut @counter align 8 = zero 8
data @coeffs align 8 = [ f32 1.5, f64 -2.25, u32 0x10 ]
export data @vtable align 8 = [ func @add, tail_func @step, data @hello + 2, extern @puts, zero 8, i64 42 ]
linkonce data @generic_vtable align 8 = [ i64 42 ]
extern data mut @errno_like = "c_global_sym"

data tls mut @thread_acc align 8 = zero 8
export data tls mut @pub_tls align 8 = [ u64 7 ]
extern data tls mut @ext_tls = "c_tls_sym"
```
- `align N`: must be a non-zero power of two (defaults to `1`).
- `unnamed_addr`: marks defined read-only non-TLS data as address-insignificant so LLVM and the linker can merge identical string literals / constant tables across modules (`ModuleBuilder::intern_bytes`/`intern_cstr` set this automatically).
- `linkonce`: emits `linkonce_odr` linkage so identical definitions (e.g., monomorphized generics or vtables) deduplicate cleanly across separately compiled modules.
- Inline scalar items inside `[ ... ]`: `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `i128`, `u128`, `f32`, `f64` (little-endian).
- Relocation items: `data @sym [+/- N]`, `func @fn [+/- N]`, `tail_func @tfn [+/- N]`, `extern @ext [+/- N]`.
  - **ABI firewall:** `func` must target a regular `fn`; `tail_func` must target a `tail fn`.
  - **TLS rule:** static data relocations cannot reference `data tls` symbols (use `data_addr @sym` at runtime).

### Struct-of-Arrays Schemas
```brir
soa @Particles { x: f32, y: f32, mass: f32, active: u8 }
```
- At least one unique field; field types cannot be `void`, `soa<...>`, `stream<...>`, or `region`.
- `soa` schemas must be declared before functions/externs referencing `soa<@Schema>`.

### External C Functions
```brir
extern fn @puts(ptr) -> i32
extern fn @c.printf = "printf"(ptr, ...) -> i32
extern fn @c_make_big(ptr sret(24, 8), i64, i64) -> void
extern fn @c_sum_big(ptr byval(24, 8), i64) -> i64
extern fn @sin(f64 noundef) -> f64 [pure, willreturn, speculatable, noundef]
```
- `...` marks a variadic C function (valid only at the end of `extern fn` parameters; cannot be targeted by `tail_call`).
- Parameter attributes: `byval(size, align)`, `sret(size, align)`, `noalias[(readonly, writeonly, nocapture, nonnull, deref=N)]`, `nocapture[(readonly, writeonly, nonnull, deref=N)]` on `ptr` parameters (`readonly` and `writeonly` are mutually exclusive), or `noundef` on any parameter type (`size > 0`, power-of-two `align`).
  - `sret` is valid **only** on parameter `#0` of a `-> void` function.
  - `byval`/`sret` are disallowed on `tail fn`.
- Optional trailing function/extern optimization attributes `[...]`: `pure` (`memory(none)`), `readonly` (`memory(read)`), `argmem_read` (`memory(argmem: read)`), `argmem_readwrite` (`memory(argmem: readwrite)`), `willreturn`, `speculatable`, `noundef` (non-void return only), `noinline`, `alwaysinline` (defined `fn` only; mutually exclusive with `noinline`), and `cold`.

### Custom Trap / Panic Handler
```brir
trap_handler @my_panic
```
- Optional module-level hook (at most one per module) routing `trap` and `trap_if` to a module-defined `fn` or `extern fn` instead of the default POSIX `write(2)` + `_exit(101)` handler.
- Target must use the standard C ABI (not `tail fn`, not variadic, no `byval`/`sret`) with exact signature `(ptr /*msg*/, u64 /*msg_len*/, ptr /*file*/, u64 /*file_len*/, u32 /*line*/, u32 /*col*/) -> void`.
- Both `msg` and `file` point to NUL-terminated UTF-8 byte buffers in `.rodata` (with `*_len` excluding the trailing NUL; when no `@loc` is present, `file_len`, `line`, and `col` are `0`). If the handler returns, Bedrock executes `@llvm.trap()` to preserve `noreturn` soundness.

### TBAA (Type-Based Alias Analysis) Declarations
```brir
tbaa @char
tbaa @int : @char
tbaa @float : @char
```
- Declares a module-level TBAA type hierarchy (nodes without `: @Parent` attach to the module TBAA root).
- Referenced on `load`/`store` via `[tbaa=@int]` to emit LLVM `!tbaa` metadata.

### Composite DWARF Debug Types
```brir
dbg_type @Point = struct size 16 align 8 { x: i64 offset 0, y: f64 offset 8 }
dbg_type @PointPtr = ptr @Point
dbg_type @Coords = array i64[4] size 32 align 8
dbg_type @ValUnion = union size 8 align 8 { as_i: i64 offset 0, as_f: f64 offset 0 }
```
- Optional module-level DWARF type descriptors attached to `dbg_var` bindings via `: @DbgType` (e.g. `dbg_var "pt" = %slot : @Point`).
- When a `dbg_var` refers to a `stack_alloc` slot, Bedrock emits `#dbg_declare` so debuggers (`gdb`/`lldb`) inspect composite struct/union/array fields directly.

### Functions, Debug Variable Bindings & Basic Blocks
```brir
[export | linkonce] [tail] fn @name(%p0: T0 [attr], %p1: T1) -> RetTy [fn_attrs...] [@loc("file.src":line:col)] {
  dbg_var "x" = %p0 arg 1 @loc("file.src":1:10)
  dbg_var "pt" = %slot : @Point @loc("file.src":3:5)

  entry:
    ...
    br loop(%v0, %v1) @loc("file.src":4:3)

  loop(%i: u64, %acc: u64):
    ...
    ret %acc @loc("file.src":8:3)
}
```
- **Multi-value returns:** `-> (T0, T1, ...)` or `-> void` or `-> T`.
- **Entry block:** the first block in a function **must not** declare block parameters.
- **`@main`:** always exported with the standard C ABI; cannot be `tail fn` or `linkonce`.
- **`linkonce fn`:** emits LLVM `linkonce_odr` linkage; multiple modules may define the same `linkonce` function with matching signatures without duplicate-symbol errors (ideal for monomorphized generics).
- **No phi nodes:** SSA merges use block parameters (`label(%a: T0, %b: T1):`) populated by branch arguments (`br label(%x, %y)`).
- **`dbg_var`:** optional DWARF local/parameter variable bindings (`dbg_var "name" = %val [: @DbgType] [arg N] [@loc("f":l:c)]`) placed before the first block; round-tripped verbatim through `.brir` and emitted as LLVM `#dbg_value` / `#dbg_declare` under `-g`.

---

## 4. Instructions

### Constants & Arithmetic
| Form | Semantics |
| :--- | :--- |
| `%d = iconst <int\|bool\|ptr> <lit>` | Integer (`42`, `0xff`, `0b101`), boolean (`true`/`false`/`0`/`1`), or pointer (`null`/`0`) |
| `%d = fconst <f32\|f64> <lit>` | Float constant (`1.5`, `inf`, `-inf`, `nan`, `NaN`) |
| `%d = <add\|sub\|mul\|sdiv\|udiv\|srem\|urem\|and\|or\|xor\|shl\|ushr\|sshr\|rotl\|rotr> %a, %b` | Matching int (or int SIMD for `add/sub/mul/and/or/xor`; `bool` for `and/or/xor`) |
| `%r, %ovf = <sadd\|uadd\|ssub\|usub\|smul\|umul>_overflow %a, %b` | Checked int arithmetic returning `(T, bool)` |
| `%d = <fneg\|fabs\|fsqrt> [fmf...] %x` | Unary float / float-SIMD op (`fmf`: `fast`, or granular `nnan`, `ninf`, `nsz`, `arcp`, `contract`, `afn`, `reassoc`) |
| `%d = <fadd\|fsub\|fmul\|fdiv\|fmin\|fmax> [fmf...] %a, %b` | Binary float / float-SIMD op |
| `%d = fma [fmf...] %a, %b, %c` | Fused multiply-add (`a * b + c`) |
| `%d = bf16_dot %acc, %a, %b` | Pairwise `bfloat16` dot-product (`dst[i] = acc[i] + a[2i]*b[2i] + a[2i+1]*b[2i+1]`) for `(v16f32, v64u8, v64u8)`, `(v8f32, v32u8, v32u8)`, or `(v4f32, v16u8, v16u8)`; lowers to `vdpbf16ps` (x86 AVX-512 BF16) / `bfdot` (ARMv8.6-BF16) when target-enabled, or portable `bfloat` `fpext` + `fma` fallback otherwise |
| `%d = vreduce_add [fmf...] %v` | Horizontal sum of fixed or scalable SIMD vector (`v*f32`/`nxv*f32` → `f32`, `v*f64`/`nxv*f64` → `f64`, int SIMD → element scalar; fast-math flags valid on float SIMD only) |
| `%d = <f16_to_f32\|f32_to_f16\|bf16_to_f32\|f32_to_bf16> %x` | Half/bf16 conversions (`u16`↔`f32`; `bf16_to_f32` also supports `v16u8`/`v8u16`→`v8f32`, `v32u8`→`v16f32`; `f32_to_bf16` also supports `v8f32`→`v8u16`, `v16f32`→`v32u8`) |

### Comparisons, Selection & Casts
| Form | Semantics |
| :--- | :--- |
| `%d = icmp <eq\|ne\|slt\|sle\|sgt\|sge\|ult\|ule\|ugt\|uge> %a, %b` | Scalar → `bool`; int SIMD → same-type all-1s/0s mask |
| `%d = fcmp [fmf...] <eq\|ne\|lt\|le\|gt\|ge> %a, %b` | Scalar float → `bool`; float SIMD (fixed or scalable) → matching-width int mask vector (`v*i32`/`v*i64`/`nxv*i32`/`nxv*i64`) |
| `%d = select %cond, %t, %f` | Conditional select (`%cond: bool`, matching `%t`/`%f`) |
| `%d = <zext\|sext\|trunc> <int_ty> %x` | Explicit integer width conversion (`zext`/`sext` accept `bool`; `trunc` accepts `bool`) |
| `%d = <sitofp\|uitofp> <f32\|f64> %x` | Integer → float |
| `%d = <fptosi\|fptoui> <int_ty> %x` | Float → integer |
| `%d = fpext <f64\|v4f64> %x` | Widening float conversion (`f32` → `f64` or `v4f32` → `v4f64`) |
| `%d = fptrunc <f32\|v4f32> %x` | Narrowing float conversion (`f64` → `f32` or `v4f64` → `v4f32`) |
| `%d = bitcast <ty> %x` | Same-bit-width bitwise reinterpret between numeric scalars or equal-width SIMD vectors (forbids `bool`, `ptr`, `soa`, `stream`, `region`) |
| `%d = ptr_to_int <u64\|i64> %p` | Pointer → 64-bit integer |
| `%d = int_to_ptr %v` | 64-bit integer (`u64`/`i64`) → `ptr` |

### Bit & SIMD Operations
| Form | Semantics |
| :--- | :--- |
| `%d = bswap %x` | Byte swap (`i16`/`u16`/`i32`/`u32`/`i64`/`u64`/`i128`/`u128`) |
| `%d = <popcnt\|ctz\|clz> %x` | Bit count / trailing / leading zeros (any scalar integer `i8`..`u128`; `ctz`/`clz` of `0` returns the bit width) |
| `%d = vsplat <vec_ty> %scalar` | Broadcast scalar to all lanes (fixed or scalable SIMD) |
| `%d = vscale <i32\|u32\|i64\|u64>` | Runtime scalable-vector multiplier (`@llvm.vscale`) |
| `%d = vbitmask %vec` | Extract lane MSBs (`v64u8` → `u64`; other fixed int vectors → `i32`) |
| `%d = vextract %vec, <lane>` | Extract scalar element at constant `lane < min_lanes(vec)` |
| `%d = vinsert %vec, %val, <lane>` | Replace constant `lane < min_lanes(vec)` with `%val` |
| `%d = vshuffle %a, %b, [i0, ...]` | Permute lanes across two matching fixed-width vectors (`i_k < 2 * lanes`) |
| `%d = vselect %mask, %t, %f` | Per-lane select via matching-lane int-vector MSB mask (fixed or scalable) |

### Memory, Addresses & Bulk Operations
| Form | Semantics |
| :--- | :--- |
| `%p = stack_alloc <size>[, align <align>]` | Stack slot (`size > 0`, power-of-two `align` defaulting to `8`; hoisted to entry) |
| `%p = data_addr @sym` | Address of static or TLS `data` symbol (`ptr`) |
| `%p = func_addr @callee` | Address of regular C-ABI `fn` **or** `extern fn` (`ptr`) |
| `%p = tail_func_addr @tfn` | Address of `tail fn` (`ptr`) |
| `%p = ptr_add %base, %byte_off` | Byte pointer arithmetic (`%byte_off: u64\|i64`) |
| `%v = load <ty> %addr [region=N, readonly, volatile, align=A, nonnull, range=LO..HI, tbaa=@T]` | Typed load (`align=A` power-of-two, defaults to `1`; `nonnull` valid on `ptr`; `range=LO..HI` valid on scalar ints; `readonly` asserts `!invariant.load` and cannot combine with `volatile`) |
| `store <ty> %addr, %val [region=N, volatile, align=A, tbaa=@T]` | Typed store (attributes optional; `align=A` defaults to `1`) |
| `memcpy %dst, %src, %len` | Non-overlapping byte copy (`%len: u64`) |
| `memmove %dst, %src, %len` | Overlap-safe byte copy (`%len: u64`) |
| `memset %dst, %byte, %len` | Byte fill (`%byte: u8`, `%len: u64`) |
| `%c = memcmp %a, %b, %len` | Lexicographical byte comparison (`(ptr, ptr, u64) -> i32`) |
| `%eq = memeq %a, %b, %len` | Byte-slice equality (`(ptr, ptr, u64) -> bool`; LLVM inlines small constant lengths) |

### Atomics & Synchronization
Orderings: `relaxed`, `acquire`, `release`, `acq_rel`, `seq_cst`. Atomics operate on 8..=64-bit scalar integers (and `ptr` where noted); 128-bit atomics are disallowed so baseline targets never require `-latomic`.
| Form | Legal Orderings & Types |
| :--- | :--- |
| `%v = atomic_load <int\|ptr> %addr, <order>` | `relaxed`, `acquire`, `seq_cst` |
| `atomic_store <int\|ptr> %addr, %val, <order>` | `relaxed`, `release`, `seq_cst` |
| `%old = atomic_rmw <xchg\|add\|sub\|and\|or\|xor\|smin\|smax\|umin\|umax> %addr, %val, <order>` | Any ordering; 8..=64-bit scalar ints (`xchg` also allows `ptr`) |
| `%old, %ok = atomic_cmpxchg %addr, %exp, %des, <succ>, <fail>` | Returns `(T, bool)`; `fail` ∈ `{relaxed, acquire, seq_cst}` and `fail <= succ` |
| `fence <order>` | `acquire`, `release`, `acq_rel`, `seq_cst` |

### Calls & Traps
| Form | Semantics |
| :--- | :--- |
| `[%r0, ... = ] call @callee(%a0, ..., %v byval(N, A))` | Direct call to `fn` or `extern fn` (including variadic externs with optional call-site `byval(size, align)` on variadic `ptr` args); `_` discards unused result(s) |
| `[%r0, ... = ] call_indirect %fp(%a0, ...) : (T0 [attr], ...) -> RetTy` | Indirect C-ABI call (cannot target `tail fn`) |
| `trap_if %cond, "msg" [@loc("f":l:c)]` | Invokes `trap_handler` if configured, or aborts with stderr diagnostic and exit code 101 if `%cond` is true |
| `assume %cond` | Optimizer assumption (`@llvm.assume`; `%cond` must be `bool`, false is UB) |
| `[%r0, ... = ] asm [sideeffect] [alignstack] [inteldialect] "tpl", "cons" (%a0, ...) [-> RetTy]` | Inline LLVM assembly (`tpl` and `cons` follow LLVM inline asm syntax) |

### High-IR Opt-In Data-Oriented Ops (Lowered by `bedrock-opt`)
| Form | Semantics |
| :--- | :--- |
| `%t = soa_alloc @Schema, %count[, %alloc_fn]` | Allocate 64B-aligned columnar SoA table (optional `(u64, u64) -> ptr` allocator fn ptr; libc `aligned_alloc` fallback if omitted/null) |
| `soa_free %t[, %free_fn]` | Free SoA table (optional `(ptr) -> void` deallocator fn ptr; libc `free` fallback if omitted/null) |
| `%v = soa_load @Schema.field %t, %idx` | Load column element |
| `soa_store @Schema.field %t, %idx, %val` | Store column element |
| `%s = stream_slice <T> %base, %len [region=N, align=A]` | Lazy stream over contiguous slice (optional `[region=N, align=A]` alias scope / base alignment) |
| `%s = stream_soa @Schema.field %t, %len` | Lazy stream over SoA column |
| `%s = stream_range %start, %end` | Lazy `u64` range stream `[start, end)` |
| `%s2 = stream_map %s, @fn[(%env...)]` | Fused map stage calling `@fn(%elem, %env...) -> Out` |
| `%s2 = stream_filter %s, @pred[(%env...)]` | Fused filter stage calling `@pred(%elem, %env...) -> bool` |
| `%r = stream_reduce %s, %init, @step[(%env...)]` | Fused fold sink calling `@step(%acc, %elem, %env...) -> Acc` |
| `%n = stream_count_eq %s, %needle` | Count matching elements (auto-SIMD for raw `u8` slices) |
| `%i = stream_find_eq %s, %needle` | First matching index or length (auto-SIMD + `ctz` for raw scalar/pointer slices) |
| `%i = stream_find_any %s, %n0, %n1 [, %n2 [, %n3]]` | First index matching any of 2–4 needles, or length (256B/64B/16B auto-SIMD OR-skip + `ctz`) |
| `%r = region_enter[(%alloc_fn, %free_fn)]` | Open a lexical escape-verified arena scope (`region`; optional `(u64 /*align*/, u64 /*size*/) -> ptr` overflow allocator and `(ptr) -> void` deallocator fn ptrs, libc `malloc`/`free` fallback if omitted/null) |
| `%p = region_alloc %r, %size, align <N>` | O(1) bump-pointer allocation in `%r` (`%size: u64`, power-of-two `N`) |
| `region_exit %r` | Destroy `%r` and bulk-free all overflow chunks (escape/use-after-exit verified) |

### Arithmetic, Cast, & Undefined Behavior Semantics

Bedrock lowers directly to LLVM IR; frontends are responsible for inserting language-level runtime guards (`trap_if` / branches) wherever source-language semantics forbid UB:

| Operation | Exact Semantics & Frontend Responsibility |
| :--- | :--- |
| `add`, `sub`, `mul` | **Well-defined two's-complement wrapping** modulo $2^N$ by default. If explicit `nsw`/`nuw` flags are attached, signed/unsigned overflow produces LLVM poison. Use `<sadd\|uadd\|ssub\|usub\|smul\|umul>_overflow` for checked/trapping arithmetic. |
| `udiv`, `urem` | **Division by zero is immediate UB.** Frontends must guard `%b == 0` before executing. |
| `sdiv`, `srem` | **Both `%b == 0` AND signed overflow (`INT_MIN / -1`, e.g. `-9223372036854775808 / -1` for `i64`) are immediate UB** (and trap with `SIGFPE` on x86-64). Frontends must guard both conditions. |
| `shl`, `ushr`, `sshr` | **Shift amount $\ge$ bit width produces poison/UB.** Frontends requiring wrapping shifts must mask the shift count (`and %amt, (bits - 1)`); frontends requiring checked shifts must range-check with `icmp uge`. |
| `rotl`, `rotr` | **Well-defined for all shift counts** (lowers to `llvm.fshl`/`llvm.fshr`, reducing count modulo bit width). |
| `clz`, `ctz` | **Well-defined for `0`** (lowers with `is_zero_poison = false`, returning the type's bit width). |
| `fptosi`, `fptoui` | **Out-of-range, `±inf`, or `NaN` inputs produce poison/UB.** Frontends requiring saturating or checked casts must clamp/check via `fcmp` before converting. |
| `load`/`store` (`region=N`, `readonly`, `align=A`, `nonnull`, `range=LO..HI`, `tbaa=@T`) | Disjoint `region=N` tags assert non-aliasing (`!alias.scope`/`!noalias`); `readonly` asserts lifetime immutability (`!invariant.load`); `align=A` asserts pointer alignment; `nonnull` asserts loaded pointer is non-null; `range=LO..HI` asserts integer value lies in `[LO, HI)` (mod $2^N$); `tbaa=@T` asserts type-based non-aliasing with unrelated TBAA branches. Violating any assertion is UB. |
| `assume %cond` | Asserts `%cond == true` at runtime (`@llvm.assume`). Passing `false` is immediate UB. |
| `fn` / `extern fn` attrs (`pure`, `readonly`, `argmem_*`, `willreturn`, `speculatable`, `noundef`, `noinline`, `alwaysinline`, `cold`) | Assert LLVM memory/termination/speculation/definedness contracts (`memory(...)`, `willreturn`, `speculatable`, `noundef`) and guide inlining/code-layout (`noinline`, `alwaysinline`, `cold`). Violating a semantic contract (e.g., mutating memory in a `pure` function, diverging in a `willreturn` function, or passing/returning `undef`/`poison` under `noundef`) is UB. |
| `fadd`/`fmul`/etc. fast-math flags (`fast`, `nnan`, `ninf`, ...) | `nnan`/`ninf` produce poison if operands or result are NaN/`±inf`; `reassoc`/`contract`/`arcp`/`afn`/`nsz` permit IEEE-754 algebraic rewrites. |
| `[loop(parallel)]` | Asserts loop iterations have no loop-carried memory dependencies (`!llvm.loop.parallel_accesses`). Violating independence across iterations is UB. |
| `unreachable` | Reaching `unreachable` at runtime is immediate UB. |

---

## 5. Terminators

Every basic block must end with exactly one terminator (any terminator may carry a trailing `@loc("file":line:col)`):

- `br target(%a0, ...) [loop(...)]` — unconditional branch (optional LLVM `!llvm.loop` hints: `vectorize[=true|false]`, `vectorize_width=N`, `interleave=N`, `unroll=disable|full|N`, `parallel`).
- `br_if %cond, then_bb(%a...), else_bb(%b...) [likely|unlikely] [loop(...)]` — conditional branch (`%cond: bool`; optional `[likely]`/`[unlikely]` branch weights and `[loop(...)]` hints).
- `switch %val, default def_bb(%d...), [0 => b0(%x...), -1 => b1(%y...)]` — multi-way integer jump table (cases must be unique modulo the scrutinee bit width).
- `ret [%v0, %v1, ...]` — return zero, one, or multiple values matching the function signature.
- `tail_call @callee(%a0, ...)` — guaranteed `musttail` when caller and callee are both `tail fn` (cannot target variadic externs).
- `tail_call_indirect %fp(%a0, ...) : (T0, ...) -> RetTy` — guaranteed indirect `musttail` (caller must be `tail fn`; `%fp` from `tail_func_addr`).
- `trap "msg" [@loc("f":l:c)]` — unconditional abort with diagnostic.
- `unreachable` — marks a statically unreachable control-flow point (lowers to LLVM `unreachable` for dead-branch optimization).

---

## 6. CLI & Frontend SDK Quick Reference

```bash
bedrock doctor [--diagnostics=json]                               # Check host target & clang/linker/ar toolchain
bedrock spec [--lowering]                                         # Print this specification (or `--lowering` for lowering guide)
bedrock guide                                                     # Print the frontend lowering guide (`docs/lowering-guide.md`)
bedrock --version                                                 # Print bedrock version (`-V`)
bedrock check a.brir b.brir --diagnostics=json                    # Multi-module + cross-module ABI verification (single-pass recovery)
bedrock check - < prog.brir                                       # Verify from stdin
bedrock opt prog.brir --dump-passes                               # Inspect IR after each bedrock-opt pass
bedrock emit-llvm prog.brir [-O0|-O1|-O2|-O3|-Os|-Oz] [--target=<triple>] [--lto=<none|thin|full>] [-g]  # Print lowered opaque-pointer LLVM IR
bedrock build a.brir b.brir helper.o -L ./lib -lfoo -Wl,-rpath,. -o app [-O0|-O1|-O2|-O3|-Os|-Oz] [--cpu=native] [-g] [--strip] [--lto=<none|thin|full>] [--pgo-generate[=<dir>] | --pgo-use=<file.profdata>] [--linker=lld] [--cache-dir=.cache]
bedrock build -c mod.brir --target=aarch64-unknown-linux-gnu -o mod.o   # Cross-compile relocatable object
bedrock build --static-lib a.brir b.brir -o libfoo.a              # Emit static archive library
bedrock build --shared a.brir b.brir -o libfoo.so                 # Emit shared library
bedrock run a.brir b.brir helper.o [-O0|-O1|-O2|-O3|-Os|-Oz|--no-opt] [-g] [--lto=<none|thin|full>] [--pgo-generate[=<dir>] | --pgo-use=<file.profdata>] [--cache-dir=.cache] [-- args...]
```

Any instruction or terminator in `.brir` may carry an optional trailing `@loc("file.src":line:col)` annotation stored in lockstep on each `Block` (`Block.inst_locs` / `Block.term_loc`), preserved through `bedrock-opt` passes, and lowered to DWARF `!DILocation` metadata when compiled with `-g` / `debug_info: true`.

In Rust frontends depending on `bedrock-sdk` (which re-exports `bedrock_ir` as `bedrock_sdk::ir`):
- **Core handle types:** `ValueId`, `BlockId`, `FuncId`, `ExternId`, `DataId`, `VarId`, `Callee` (`FuncId` and `ExternId` both convert via `.into()`), `BranchTarget` (implements `From<BlockId>`), `FnLinkage`, and `SourceLoc`.
- **Building modules & functions:** Use `mb.begin_ir_builder(name, ret)` (or `begin_ir_builder_multi(name, rets)`) for single-pass functions, or two-pass `mb.declare_func(name, ret)` / `mb.declare_func_multi(name, rets)` followed by `mb.ir_builder(fid)` for forward calls and mutual recursion. Call `b.set_exported()` (or `b.set_linkage(FnLinkage::Export)`) to export a function, `b.set_fn_attrs(FnAttrs::new().with_...)` / `mb.set_extern_attrs(ext, attrs)` for purity, `willreturn`/`noundef`, and `noinline`/`alwaysinline`/`cold`, `mb.set_trap_handler(callee)` for custom panic hooks, `mb.declare_tbaa_type(name, parent)` for TBAA hierarchies, `b.intern_cstr` / `b.intern_bytes` / `b.mb_mut()` to add static data while building, `module.verify()` to verify IR, and `module.to_string()` (or `format_module(&module)`) to render `.brir` text.
- **Building instructions (`IrBuilder`):** Combines block selection, ambient `set_loc(SourceLoc { file, line, col })`, `add_debug_var(name, val, arg_index)`, integrated `SsaBuilder` (`declare_var` / `declare_named_var` / `def_var` / `use_var` / `seal_block` / `seal_all_blocks` / `finish()`), 1:1 arithmetic & cast shorthands (`add`/`sub`/`mul`/`sdiv`/`udiv`/`srem`/`urem`/`and`/`or`/`xor`/`shl`/`ushr`/`sshr`/`rotl`/`rotr`, `fadd`/`fsub`/`fmul`/`fdiv`/`fmin`/`fmax`/`fneg`/`fabs`/`fsqrt`, `icmp`/`fcmp`, `zext`/`sext`/`trunc`/`sitofp`/`uitofp`/`fptosi`/`fptoui`/`fpext`/`fptrunc`/`bitcast`), granular fast-math variants (`float_unary_fmf`, `float_bin_fmf`, `fma_fmf`, `vreduce_add_fmf`, `fcmp_fmf`), aligned/attributed memory ops (`load_aligned`, `store_aligned`, `load_with_attrs`, `store_with_attrs`, `MemAttrs::new().with_natural_align(ty).with_tbaa(id).with_range(lo, hi).with_nonnull()`), scoped regions (`region_enter` / `region_enter_with_allocator` / `region_alloc` / `region_exit`), optimizer/target intrinsics (`assume`, `vscale`, `inline_asm`, `set_loop_hint`), `call(callee, args) -> Option<ValueId>`, `is_terminated() -> bool`, and terminators (`br`, `br_if`, `switch(val, default, cases)` accepting `BlockId` or `BranchTarget`, `ret`, `ret_void`, `unreachable`).
- **Build driver (`bedrock_sdk`):** Configure `BuildConfig` with `opt_level`, `lto` (`LtoMode::{None, Thin, Full}`), `pgo` (`PgoMode::{None, Generate(Option<PathBuf>), Use(PathBuf)}`), `target` (`TargetSpec`), `debug_info`, and `cache_dir`; merge raw `.profraw` profiles via `merge_pgo_profiles(&profraws, &profdata)`.
- **Aggregates (`bedrock_sdk::LayoutEngine`):** Use `struct_layout` (`alloc_struct_ir`, `struct_field_ptr_ir`, `load_struct_field_ir`, `store_struct_field_ir`, `copy_struct_ir`), `array_layout` (`alloc_array_ir`, `elem_ptr_ir`, `load_elem_ir`, `store_elem_ir`, `copy_array_ir`), and `enum_layout` (`alloc_enum_ir`, `store_enum_tag_ir`, `store_enum_field_ir`, `load_enum_tag_ir -> ValueId`, `load_enum_field_ir -> Result<ValueId, _>`, `copy_enum_ir`) for C-ABI-compatible structs, arrays, and tagged unions.
- **C FFI (`bedrock_sdk::c_abi`):** Use `CAbi::host()` (`SysV64`, `Aapcs64` on Linux ARM64, `Aapcs64Darwin` on macOS ARM64), `CType`, `CArgValue::Scalar(val)`/`AggregatePtr(ptr)`, `CExternFn::{declare, declare_variadic, emit_call, emit_call_variadic}` for reusable C extern handles (tracking remaining GP/FP registers across fixed and variadic aggregates automatically), and low-level helpers (`declare_c_extern`, `declare_c_variadic_extern`, `define_c_fn`, `unpack_c_params`, `emit_c_ret`, `lower_c_signature`, `pack_c_arg`, `unpack_c_ret`, `emit_c_call`, `emit_c_call_variadic`, `emit_c_call_indirect`).
- **Composite DWARF debugging:** Declare module debug types via `mb.declare_debug_struct` / `mb.declare_debug_union` / `mb.declare_debug_array` / `mb.declare_debug_pointer` (or `LayoutEngine::declare_struct_debug_type`), and attach them with `b.add_debug_var_typed(name, val, arg_index, dbg_type_id)`.

In non-Rust frontends (C, C++, Go, Zig, Python, Swift):
- Embed `libbedrock` (`libbedrock.a` / `libbedrock.so` / `libbedrock.dylib`) via `crates/bedrock-capi/include/bedrock.h` (`bedrock_check`, `bedrock_emit_ir`, `bedrock_emit_llvm`, `bedrock_build` with `BedrockBuildOptions.{lto, pgo_mode, pgo_path}`) to compile `.brir` strings in-process without shipping the `bedrock` CLI binary, and use `bedrock_c_layout`, `bedrock_c_lower_sig`, `bedrock_c_emit_extern_wrapper`, and `bedrock_c_emit_export_wrapper` for zero-shim C struct/union/variadic interop.

See [`docs/lowering-guide.md`](lowering-guide.md) for concrete lowering recipes (loops, structs, tagged enums, closures/vtables, slices, and multi-module builds).

---

## 7. Lowering Patterns & Gotchas

1. **Signed vs. unsigned types are distinct:** Bedrock does not implicitly coerce `i64` ↔ `u64` or `i32` ↔ `u32`. Use `bitcast u64 %signed_val` (zero-cost in LLVM) to reinterpret same-width signed/unsigned integers, and `zext`/`sext`/`trunc` for width changes.
2. **Branch target parentheses `(...)`:** Empty argument lists may be written either with `()` (`br done()`) or omitted (`br done`); canonical printed `.brir` always includes `()`.
3. **Variadic C calls in raw `.brir`:** When calling variadic C functions (`printf`/`snprintf`) directly in `.brir`, apply C default argument promotions manually (`fpext f64` for `f32`, `sext`/`zext i32` for `i8`/`u8`/`i16`/`u16`/`bool`), or use `c_abi::emit_c_call_variadic` in `bedrock-sdk` which promotes automatically.
4. **Discarding unused call / overflow results:** Calls returning non-void values MUST bind their result(s), or explicitly discard them with `_`:
   ```brir
   _ = call @puts(%msg)
   %sum, _ = uadd_overflow %a, %b
   ```
5. **No explicit `phi` instructions — use block parameters:** Pass loop-carried or branch-merged values as arguments on every incoming edge (`br loop(%init)` / `br loop(%next)`), or use `IrBuilder` / `SsaBuilder` in Rust to construct minimal block parameters automatically.
6. **Entry block has no block parameters:** Block 0 cannot have `entry(%x: i64):` — function arguments live in the `fn @name(%x: i64)` header. If a loop jumps back to the start of the function, insert a tiny `entry:` block that branches to `loop(%x):`.
7. **Regular `fn` vs. `tail fn` ABI firewall:** `tail fn` uses `tailcc` for guaranteed `musttail` recursion/dispatch. Never pass a `tail fn` to `func_addr`, `call_indirect`, or static `func @f`; use `tail_func_addr`, `tail_call_indirect`, and static `tail_func @f` instead.
8. **Null pointers and booleans:** Use `iconst ptr null` (or `iconst ptr 0`) and `iconst bool true` / `iconst bool false`. `zext u64 %b` converts `bool` to `0`/`1`; `trunc bool %x` extracts the LSB.
9. **Float conversions:** Use `fpext f64 %f32` and `fptrunc f32 %f64` for float width changes, `sitofp`/`uitofp` and `fptosi`/`fptoui` for int↔float, and `bitcast` for raw IEEE-754 bit reinterpretation (`f32`↔`u32`, `f64`↔`u64`).
10. **Struct & aggregate lowering:** Bedrock IR operates on SSA scalars + `ptr`. Allocate aggregates with `stack_alloc <size>, align <align>` (automatically hoisted to entry, safe inside loops) and index fields via `ptr_add` + `load`/`store` (or use `LayoutEngine` + `c_abi::emit_c_call` from `bedrock-sdk`).
11. **Verify early, fix all errors in one pass:** Run `bedrock check a.brir b.brir --diagnostics=json` — it reports all parser/verifier/cross-module link errors at once with exact line/column spans, user `%name`s, and `fix_hint`s.
12. **`stack_alloc` locals vs. `region_alloc` pointers (non-Rust emitters):** `stack_alloc` slots are hoisted to function entry and outlive lexical `region_enter`..`region_exit` scopes, so storing a `region_alloc` pointer into a `stack_alloc` local triggers `E_VERIFY_REGION`. Keep `region_alloc` pointers (as well as `region` and `stream<T>` handles) in SSA values, or allocate mutable pointer slots inside the same region.
13. **Default `load`/`store` alignment is `align 1`:** Unannotated `load`/`store` instructions safely emit LLVM `align 1`. Whenever your language guarantees natural alignment (e.g. struct fields, slices, typed heap objects), attach `[align=N]` (or use `b.load_aligned` / `MemAttrs::new().with_natural_align(ty)`) so LLVM can generate aligned vector loads/stores without unaligned split penalties.
14. **Attach `[loop(...)]` to the loop back-edge:** Place `[loop(...)]` on the branch that jumps *back* to the loop header (`br hdr(...) [loop(...)]`), not on the header's exit `br_if`. LLVM attaches `!llvm.loop` to the latch branch, and `parallel` computes the natural loop body from that back-edge to emit `!llvm.access.group` on inner loads and stores.
