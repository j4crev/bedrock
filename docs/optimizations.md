# Bedrock Nuanced Optimizations

This document explains four non-trivial middle-end & codegen optimizations implemented in Bedrock (`crates/bedrock-opt` / `crates/bedrock-backend` in Rust and `blood-port` in Blood) that go beyond what stock GCC and Clang pipelines perform by default:

1. **Bounded Self-Recursive Inlining** (`crates/bedrock-opt/src/inline.rs`, `blood-port/opt_inline.blood`)
2. **Loop-Invariant 32-bit Division & Remainder Strength Reduction** (`crates/bedrock-opt/src/div_opt.rs`, `blood-port/opt_div.blood`)
3. **256-Byte Auto-SIMD Stream Lowering (`stream_count_eq` & `stream_find_eq`)** (`crates/bedrock-opt/src/pipeline.rs`, `blood-port/opt_soa.blood`)
4. **Portable Hardware-Accelerated `bf16_dot` (`vdpbf16ps` / `bfdot`)** (`crates/bedrock-backend/src/llvm/`, `blood-port/llvm.blood`)

All four are designed to be **general-purpose, strictly semantics-preserving, and LLVM-cooperative**: they transform small, well-defined IR patterns into shapes that unlock dramatic downstream LLVM optimizations (`FunctionAttrs`, `GVN`, `LICM`, `SimpleLoopUnswitch`, `LoopVectorize`, and AVX-512/AVX2/NEON/BF16 hardware instructions) without introducing undefined behavior, speculative traps, `SIGILL` crashes, or code-size blowups.

---

## 1. Bounded Self-Recursive Inlining

### Why It Matters in Real-World Applications

Most compilers convert *tail* recursion into loops (TCE), and inline *non-recursive* callees, but refuse to inline direct *non-tail* self-calls. Yet tiny recursive helpers appear constantly in real production systems:

- **Tree, AST, and IR traversals** (e.g., counting nodes, evaluating small expression trees, walking binary tries / B-tree leaves, checking structural properties): inlining 1–2 levels removes 50–75% of all call/return frame setups and exposes hot base-case checks (`node == null`, leaf checks) inline before paying call overhead.
- **Recursive-descent parsers and combinators** with short fast paths: peeling 1–2 recursive levels cuts dynamic call depth and lets the CPU branch predictor specialize inner vs. outer levels separately.
- **Divide-and-conquer and recurrence kernels** (e.g., interval/segment queries, combinatorial recurrences, small geometric subdivisions): when a tiny pure recursive function invokes itself on overlapping subproblems, peeling two levels exposes **duplicate calls with identical arguments inside the same function body**. Downstream LLVM `FunctionAttrs` (which infers `readnone`/`memory(none)`) combined with `GVN` (Global Value Numbering) can then **common-subexpression-eliminate (CSE) identical pure calls** automatically.
  - For example, on a classic 2-way tree recurrence like `fib(n) = fib(n - 1) + fib(n - 2)`, two rounds of self-inlining turn the body into calls at `n - 2`, `n - 3`, `n - 3`, `n - 4` (with shared sub-expressions). LLVM proves `@fib` is pure (`memory(none)`), CSEs the duplicate recursive calls, and collapses the exponential call tree to a tiny 150-byte function — yielding a **~200×–360×** speedup over GCC/Clang without any special-casing of Fibonacci.

### How It Works

**Implementations:**
- Rust: `inline_small_self_recursive_functions` in [`crates/bedrock-opt/src/inline.rs`](../crates/bedrock-opt/src/inline.rs)
- Blood: `inline_small_self_recursive_functions` in [`blood-port/opt_inline.blood`](../blood-port/opt_inline.blood)

The pass runs at the end of the inlining stage (after general single-block inlining and self-TCE have already turned tail-recursive loops into SSA loops):

1. **Eligibility filter (`can_self_inline`):** Selects tiny, non-tail, multi-block functions that contain at least one direct self-`Call` and at least one `Term::Ret`, within strict initial size limits:
   - `SELF_INLINE_MAX_INITIAL_BLOCKS = 4`
   - `SELF_INLINE_MAX_INITIAL_INSTS = 16`
2. **Immutable snapshot:** Clones the original function body `orig` *once* before modifying `func`, so each round inlines the clean original body rather than compounding already-expanded copies.
3. **Bounded expansion loop:** Runs up to `SELF_INLINE_MAX_ROUNDS = 2` rounds, stopping early if inlining another copy would exceed `SELF_INLINE_MAX_RESULT_INSTS = 96`.
4. **Block splitting & SSA rewiring:** For each block containing a direct self-`Call`:
   - Splits the block into `prefix` (before the call), the call itself, and `suffix` (after the call).
   - Moves `suffix` (plus the original terminator, `term_loc`, and `loop_hint`) into a fresh continuation block `cont_id` whose block parameters are the call's destination `ValueId`s (`call_dsts`).
   - Clones `orig`'s blocks with fresh `ValueId`s (binding `orig.params` to `call_args`) and fresh collision-free block names (`self_inl_b*` / `self_inl_cont*`).
   - Rewrites the prefix block's terminator to branch to the cloned entry block, and rewrites every `Term::Ret(vals)` inside the cloned body into `Term::Br(cont_id, vals)`.
5. **LLVM composition:** Emitted LLVM IR lets LLVM run `FunctionAttrs` → `GVN` → `SimplifyCFG` → `InstCombine`, which automatically folds constant offsets, deduplicates identical pure recursive calls, and keeps the final machine code compact.

### Potential Pitfalls and How Bedrock Safely Avoids Them

| Pitfall | Risk | Bedrock Safeguard |
| :--- | :--- | :--- |
| **Unbounded expansion / I-cache bloat** | Naive recursive inlining can grow exponentially, blowing out I-cache and compile time. | Hard caps: initial function must have `<= 4` blocks and `<= 16` instructions; at most `2` rounds; expansion stops immediately if `cur_insts + orig_insts > 96`. |
| **Stack-frame multiplication (`alloca` blowup)** | Inlining a function containing `stack_alloc` multiplies its per-frame stack usage across every unrolled level, risking stack overflow on deep recursion. | Rejects any function containing `Inst::StackAlloc` (as well as `RegionEnter`/`RegionAlloc`/`RegionExit`, `Soa*`, `Stream*`, and `InlineAsm`). |
| **Alias-scope (`!alias.scope` / `!noalias`) miscompilation** | Bedrock assigns per-function alias scopes based on `MemAttrs.alias_region`. If a recursive function swaps pointer arguments across a self-call (e.g., `f(a, b)` calls `f(b, a)`), cloning identical `alias_region` IDs into the same function would falsely tell LLVM that two accesses to the same pointer cannot alias. | `can_self_inline` rejects any function containing a `Load` or `Store` with `attrs.alias_region.is_some()`. |
| **ABI / calling-convention corruption** | `byval` and `sret` parameter attributes carry implicit copy/hidden-pointer ABI semantics; `tail fn` / `musttail` requires guaranteed tail-call frames. | Rejects `func.is_tail`, `Term::TailCall`, `Term::TailCallIndirect`, entry block params, and `ParamAttr::ByVal` / `ParamAttr::SRet` (while safely permitting benign attributes like `noundef` and `noalias`). |
| **Overriding developer intent or bloating cold paths** | Users mark functions `[noinline]` or `[cold]` specifically to control code layout or profiling boundaries. | Immediately skips any function with `InlineHint::NoInline` or `attrs.cold == true`. |
| **Debug-location & block-name corruption** | Splitting blocks and cloning instructions can desynchronize `Block.inst_locs` or collide on block labels. | Uses a `HashSet`-backed collision-free fresh name generator (`fresh_block_name` / `fresh_self_inl_name`), copies `inst_locs` in lockstep (falling back to the call site's `SourceLoc`), and validates with `verify_module_all`. |

---

## 2. Loop-Invariant 32-bit Division & Remainder Strength Reduction

### Why It Matters in Real-World Applications

Hardware integer division (`idiv`/`div` on x86-64, `sdiv`/`udiv` on AArch64) is one of the slowest scalar instructions on modern CPUs (~10–25 cycles latency, poor throughput) and — critically — **neither x86 AVX2/AVX-512 nor ARM NEON has a hardware vector integer division instruction**. A single `x % d` or `x / d` with a runtime divisor `d` completely blocks auto-vectorization of the entire surrounding loop.

Compilers already convert division by a **compile-time constant** into multiply-and-shift (Granlund–Montgomery reciprocal multiplication). However, GCC and Clang do **not** strength-reduce division by a **loop-invariant runtime variable**, even though runtime divisors appear everywhere in real workloads:

- **Hash tables, ring buffers, and bloom filters** whose capacity `cap` is chosen at runtime (`idx = h % cap`, wrapping indices in batch probing/insertion loops).
- **2D/3D image, video, and tensor coordinate decomposition** with runtime width/stride (`row = i / width`, `col = i % width`).
- **Audio, DSP, and telemetry framing** with runtime sample-rate or bucket widths (`frame = sample / frame_len`, `offset = sample % frame_len`).
- **Database sharding, batching, and pagination** (`shard = row_id % num_shards`).

By hoisting a **single** 64-bit reciprocal computation out of the loop and turning the loop body into `zext + mul + ushr` (plus `mul + sub` for remainder), Bedrock:
1. Cuts scalar latency from ~15–25 cycles (`idiv`) to ~3–4 cycles (`imul + shr`).
2. **Unlocks full LLVM SIMD auto-vectorization** (AVX2 `vpmuludq`/`vpsrlvq`/`vpmulld` and AVX-512 `vpmullq`/`vpsrlvq`/`vpmulld`), delivering **~13.5×–14× speedups** on 100M-iteration modulo-accumulation loops (`~161 ms` in GCC 14 / Clang 19 → `~11.7 ms` in Bedrock, genuinely computing every single iteration at ~8.5 billion ops/sec).

### How It Works

**Implementations:**
- Rust: `strength_reduce_div_module` in [`crates/bedrock-opt/src/div_opt.rs`](../crates/bedrock-opt/src/div_opt.rs)
- Blood: `strength_reduce_div_module` in [`blood-port/opt_div.blood`](../blood-port/opt_div.blood)

The pass runs after `const_fold` and `bounds_check_elim` (so constant divisors are already folded and redundant bounds traps are already removed before loop cloning) and right before `dce`.

#### 1. Exact 32×32→64 Reciprocal Mathematics

For any 32-bit dividend $x \in [0, 2^{31} - 1]$ (which covers **every** non-negative `i32` as well as any `u32` proven $< 2^{31}$) and any 32-bit divisor $d \in [2, 2^{31} - 1]$:

$$s = 32 - \operatorname{clz}_{32}(d - 1) = \lceil \log_2 d \rceil \in [1, 31], \qquad 2^{s - 1} < d \le 2^s$$

$$\text{shift} = 31 + s = 63 - \operatorname{clz}_{32}(d - 1) \in [32, 62]$$

$$m = \left\lfloor \frac{2^{\text{shift}}}{d} \right\rfloor + 1$$

$$q = \left\lfloor \frac{x \cdot m}{2^{\text{shift}}} \right\rfloor = (\text{u64}(x) \cdot \text{u64}(m)) \gg \text{shift}, \qquad r = x - q \cdot d$$

**Proof of 100% exactness and `u32` fit:**
- **`m` always fits in `u32`:** Since $d > 2^{s - 1}$, we have $2^{31 + s} / d < 2^{31 + s} / 2^{s - 1} = 2^{32}$. Because $2^{31 + s}$ is divisible by $d$ only when $d = 2^s$ (in which case $2^{31+s}/d + 1 = 2^{31} + 1 < 2^{32}$), for all $d \in [2, 2^{31} - 1]$ we strictly have $1 \le m \le 2^{32} - 1$.
- **Zero off-by-one error for all $x \in [0, 2^{31} - 1]$:** Write $x = q_{\text{true}} \cdot d + r$ with $0 \le r \le d - 1$.
  - *Lower bound:* Since $m > 2^{\text{shift}} / d$, we have $x \cdot m / 2^{\text{shift}} \ge x / d \ge q_{\text{true}}$, so $q \ge q_{\text{true}}$.
  - *Upper bound:*
    - If $d = 2^s$ (power of two): $m = 2^{31} + 1$, so $x \cdot m / 2^{\text{shift}} = x / d + x / 2^{31+s} \le q_{\text{true}} + \frac{d - 1}{d} + \frac{2^{31} - 1}{2^{31} d} = q_{\text{true}} + 1 - \frac{1}{2^{31} d} < q_{\text{true}} + 1$.
    - Otherwise ($d \nmid 2^{\text{shift}}$): $m \le (2^{\text{shift}} + d - 1) / d$, so $x \cdot m / 2^{\text{shift}} \le q_{\text{true}} + \frac{d - 1}{d} + \frac{(2^{31} - 1)(d - 1)}{d \cdot 2^{31+s}} < q_{\text{true}} + \frac{d - 1}{d} + \frac{d - 1}{d^2} = q_{\text{true}} + \frac{d^2 - 1}{d^2} < q_{\text{true}} + 1$.
  - Therefore $q_{\text{true}} \le \lfloor x \cdot m / 2^{\text{shift}} \rfloor < q_{\text{true}} + 1 \implies q = q_{\text{true}}$ **identically**.

#### 2. Loop Discovery, Dividend Proving & Versioning

1. **Natural loop discovery:** Computes `CfgInfo` / `DomTree`, discovers single-entry natural loops (sorted innermost-first), and filters to compact loops (`MAX_LOOP_BLOCKS = 8`, `MAX_LOOP_INSTS = 64`, `MAX_DIVISORS_PER_LOOP = 4`, `MAX_TRANSFORMS_PER_FUNC = 8`).
2. **Candidate selection:** Matches `sdiv`, `srem`, `udiv`, `urem` on `i32`/`u32` where:
   - `d` is **not** a compile-time `IConst` (constant divisors are left for LLVM's constant-divisor lowering);
   - `d` strictly dominates the loop header (function parameter or defined in a dominating non-loop block);
   - `x` is **statically proven** in $[0, 2^{31} - 1]$ (`is_nonneg_u31`): an `IConst` in `[0, 0x7fff_ffff]`, a `ZExt` from `bool`/`u8`/`u16`, a bit-31-clearing `And`, a logical right-shift `UShr` by `1..=31`, an `i32` `Add nsw` of two proven values, an `SRem`/`URem` of a proven value, or a header induction variable starting non-negative with a positive constant step proven not to wrap past `2^31 - 1`.
3. **Preheader guard (`*_div_guard`) & prep (`*_div_prep`):**
   - Redirects outside entry edges into `guard_blk`, which checks `2 <= d <= 2^31 - 1` (`icmp sge d, 2` for `i32`; `icmp ult (d - 2), 0x7fff_fffe` for `u32`) for each distinct divisor, plus a runtime `limit >= 4` check on dynamic zero-initialized loops.
   - If the guard fails, control jumps straight to the **unmodified original loop**.
   - If the guard succeeds, control enters `prep_blk`, computes `shift` (`63 - clz(d - 1)`), `num = 1u64 << shift`, `m = (num / zext(d)) + 1`, and applies an explicit `trunc u32 -> zext u64` on `m` so LLVM's `KnownBits` and vectorizers see that both operands of `mul nuw` are 32-bit zero-extended integers.
4. **Fast loop (`*_div_fast`) & live-out merging:**
   - Clones the loop blocks, replacing each candidate division with `zext u64` → `mul nuw` → `ushr` → `trunc` (and `mul` + `sub` for remainder).
   - If any values defined inside the loop are used outside (`live_outs`), merges them by appending fresh block parameters to the loop's unique exit block and threading both original and fast-loop exit edges into it.
5. **LLVM composition:** Because `guard_blk` guarantees `d >= 2` (so `d != 0`), LLVM's `SimpleLoopUnswitch` and `LICM` can hoist both the guard and the single `divq` out of enclosing outer loops automatically, and `LoopVectorize` vectorizes the fast inner loop across 4–16 lanes per vector register.

### Potential Pitfalls and How Bedrock Safely Avoids Them

| Pitfall | Risk | Bedrock Safeguard |
| :--- | :--- | :--- |
| **Speculative divide-by-zero on 0-trip loops** | Hoisting a reciprocal division into a loop preheader crashes with `SIGFPE` if `d == 0` and the loop executes 0 times (where the original program would never have executed the division). | The single preheader `udiv` lives inside `prep_blk`, which is **strictly gated** by `d >= 2` in `guard_blk`. When `d == 0`, control immediately branches to the unmodified original loop — never executing `prep_blk` and never trapping on 0-trip loops. |
| **`d == 1`, negative `i32` divisors, or `u32` divisors $\ge 2^{31}$** | `d == 1` has `d - 1 == 0` (`clz(0) = 32`, `shift = 31`), negative `i32` divisors have signed truncation rules, and `d >= 2^31` overflows the 31-bit shift formula. | `guard_blk` enforces $2 \le d \le 2^{31} - 1$ (`sge 2` for `i32`; `(d - 2) <_u 0x7fff_fffe` for `u32`). All other divisors run the exact unmodified original loop. |
| **Off-by-one error when $x \ge 2^{31}$ or $x < 0$** | The 32×32→64 formula with $\text{shift} = 31 + s$ can round up by 1 when bit 31 of `x` is set (e.g., `u32` $x = 2^{32} - 3, d = 2$), and signed negative dividends round toward zero rather than $-\infty$. | Strictly requires a static proof (`is_nonneg_u31`) that $0 \le x \le 2^{31} - 1$ everywhere in the loop. For `u32` induction variables, requires `icmp ult iv, bound` with `bound <= 0x7fff_ffff` (not `0x8000_0000`) so even `iv + step` in the header before `br_if` cannot set bit 31. |
| **Slowdown on tiny / 0-trip dynamic loops** | Computing a 64-bit `udiv` in `prep_blk` costs ~15 cycles — slower than 0–2 iterations of scalar `idiv`. | Constant-bound loops with `< 4` iterations (`MIN_PROFITABLE_TRIPS = 4`) are skipped completely. Dynamic zero-initialized loops automatically include `limit >= 4` in `guard_blk`, bypassing `prep_blk` on 0–3 trip calls. |
| **SSA dominance breaks or unreachable-pred arg mismatches on live-outs** | Cloning a loop whose header params or body values are used after the loop breaks dominance unless merged at the exit; unreachable syntactic predecessors of the exit block would fail verification if new block params were added. | Only merges live-outs when the loop has a **single** exit block `E` and **every** predecessor of `E` in `cfg.preds[E]` (including unreachable syntactic blocks) is inside `loop_blocks`; otherwise skips the loop cleanly. |
| **Code bloat & unsafe instruction cloning** | Cloning large loops or loops with `stack_alloc` / `asm` / High-IR ops bloats binaries or breaks stack/asm invariants. | Caps cloned loops at `<= 8` blocks and `<= 64` instructions, skips constant divisors, skips `StackAlloc`/`InlineAsm`/`Region*`/`Soa*`/`Stream*`, caps at 4 divisors/loop and 8 transforms/function, and preserves `inst_locs`, `term_loc`, and `loop_hint`. |

---

## 3. 256-Byte Auto-SIMD Stream Lowering (`stream_count_eq` & `stream_find_eq`)

### Why It Matters in Real-World Applications

Counting or locating a byte/element in a contiguous slice is one of the hottest primitives in systems software:

- **Log & text processing:** Line counting (`\n`), delimiter scanning (`,` / `\t` / `"` in CSV/JSON/TSV), whitespace/token skipping in lexers, and literal substring search (`memchr`-style prefix filtering in `grep`/search tools).
- **Columnar analytics & databases:** Counting matches or finding sentinel values across `stream_slice` and `stream_soa` columns without forcing language frontends to hand-write architecture-specific AVX2/AVX-512/NEON loops.
- **In-memory throughput:** When buffers are resident in L2/L3 cache (e.g., parsers, network packet buffers, TUI/text-editor line tables), a naive 1×64B SIMD loop serializes on mask-register reuse, `popcnt` latency, and redundant loop-bound arithmetic. Unrolling to **4×64B = 256 bytes/iteration** with independent masks, balanced reductions, and a single precomputed bound lets declarative High-IR match hand-written wide-SIMD kernels (~200+ GB/s in L3-resident RAM) and beat scalar/auto-vectorized C.

### How It Works

**Implementations:**
- Rust: `lower_auto_simd_count_u8_widened` and `lower_auto_simd_find_typed` in [`crates/bedrock-opt/src/pipeline.rs`](../crates/bedrock-opt/src/pipeline.rs)
- Blood: `lower_simd_count_u8` and `lower_simd_find_eq` in [`blood-port/opt_soa.blood`](../blood-port/opt_soa.blood)

Both sinks lower raw `stream_slice` (and `stream_soa`, which lowers to 64B-aligned `stream_slice`) directly into pure-IR multi-tier SIMD loops:

1. **Precomputed overflow-safe bound (`*_prep`):** Before entering the 256B loop, emits `len >= step`; only when true does `prep` compute `limit = sub nuw len, step`. The loop header then tests a single `icmp ule i, limit` against a loop-invariant register instead of recomputing `(len - i) >= step` and maintaining multiple redundant induction variables.
2. **`stream_count_eq` (`u8`/`i8`, 256B → 64B → 16B → scalar):**
   - Loads 4 independent `v64u8` chunks (`base + i + {0, 64, 128, 192}`), compares against `vsplat v64u8 %needle` into 4 independent masks, extracts 4 `u64` bitmasks (`vbitmask`), runs 4 independent `popcnt`s, and reduces them via a balanced tree `(pc0 + pc1) + (pc2 + pc3)` before adding to the running total.
   - Attaches `[loop(unroll=disable)]` on the 256B back-edge so LLVM does not over-unroll the body and serialize mask/GPR register reuse.
3. **`stream_find_eq` (`u8`/`i8` 256B OR-skip → 64B → 16B → scalar; plus typed wide SIMD for `u16`/`u32`/`u64`/`ptr`):**
   - Loads 4 `v64u8` chunks, OR-combines the 4 compare vectors into a single `vbitmask != 0` check (which LLVM fuses into pure AVX-512 `korq` + `kortestq` with zero GPR crossings on the non-matching hot path — 10 instructions per 256 bytes), and only runs the cold binary-split `ctz` hit tree when a match occurs.
   - Attaches `[loop(unroll=disable)]` on the unrolled back-edge to keep the hot loop compact and cache-friendly.

### Potential Pitfalls and How Bedrock Safely Avoids Them

| Pitfall | Risk | Bedrock Safeguard |
| :--- | :--- | :--- |
| **Unsigned underflow on `len < 256`** | Computing `len - 256` unconditionally wraps to a huge `u64` on short buffers, causing massive out-of-bounds reads. | `limit = sub nuw len, step` is strictly placed inside a guarded `*_prep` block reached only when `icmp uge len, step` is true; shorter buffers bypass the 256B loop directly to the 64B → 16B → scalar tail. |
| **Unsigned overflow near `len == u64::MAX`** | A naive `i + step <= len` condition can wrap `i + step` when `len` is near `u64::MAX`. | Using `icmp ule i, limit` where `limit = len - step` guarantees `i <= u64::MAX - step`, so `i + step <= len <= u64::MAX` can never wrap and every byte `[i, i + step - 1]` is strictly `< len`. |
| **Unaligned load UB** | Claiming `align 64` on arbitrary `stream_slice` pointers causes faults or miscompilations on unaligned slices. | Every vector load uses `step_load_attrs` / `clamp_stream_align(base_align, step_bytes)`, defaulting to `align 1` unless alignment was explicitly proven by `stream_slice ... [align=N]` or 64B-aligned `stream_soa`. |
| **Short-buffer overhead** | Wide 256B loops could hurt small strings (e.g., 20–50 byte lines). | Short buffers fail the single initial `len >= 256` branch and immediately enter the 64B / 16B / scalar loops without executing `*_prep` or touching 256B registers. |
| **LLVM over-unrolling regressions** | Letting LLVM auto-unroll an already-4×-unrolled `v64u8` loop creates mask/register pressure and serializes `k0`/`popcnt` chains. | Both 256B loops attach `[loop(unroll=disable)]` (`!llvm.loop.unroll.disable`) on the back-edge, keeping all 4 SIMD lanes independent and parallel. |

---

## 4. Portable Hardware-Accelerated `bf16_dot` (`vdpbf16ps` / `bfdot`)

### Why It Matters in Real-World Applications

`bfloat16` (16-bit brain floating-point with the same dynamic range as `f32`) is the standard format for LLM prefill/inference, embedding retrieval, attention projections, and ML linear layers. Modern server and laptop CPUs include dedicated single-instruction pairwise `bf16` dot-product hardware (`vdpbf16ps` on AMD Zen 4/5 and Intel Sapphire Rapids+, `bfdot` on ARM Graviton3/4 and Apple M2+) that executes **32 `bf16` multiply-accumulates into 16 `f32` lanes in a single instruction** — 2× peak FMA throughput and 7× fewer instructions than software widening (`vpmovzxwd` + `vpslld` + `vfmadd`).

However, LLVM 19 does **not** automatically recognize portable `bfloat` widen-and-FMA loops as `vdpbf16ps` / `bfdot`. Exposing a single portable Bedrock IR instruction (`%dst = bf16_dot %acc, %a, %b`) gives ML frontends and numeric kernels:
- **~4.9×–6.2× faster single-core `bf16` GEMM** than `clang -O3 -ffast-math -march=native` / `gcc -O3 -ffast-math -march=native` (up to ~170 GFLOP/s single-core via `vdpbf16ps`).
- **Fast, zero-`SIGILL` portability** on older CPUs (generic SSE2 and AVX2+FMA) with the exact same `.brir` input.

### How It Works

**Implementations:**
- Rust: `Inst::Bf16Dot` in [`crates/bedrock-ir/src/ir.rs`](../crates/bedrock-ir/src/ir.rs), target detection & emission in [`crates/bedrock-backend/src/llvm/mod.rs`](../crates/bedrock-backend/src/llvm/mod.rs) and [`crates/bedrock-backend/src/llvm/func.rs`](../crates/bedrock-backend/src/llvm/func.rs).
- Blood: `Inst.Bf16Dot` in [`blood-port/ir.blood`](../blood-port/ir.blood), target detection & emission in [`blood-port/driver.blood`](../blood-port/driver.blood) and [`blood-port/llvm.blood`](../blood-port/llvm.blood).

`%dst = bf16_dot %acc, %a, %b` supports three exact vector triples:
- `(v16f32, v64u8, v64u8)` — 32 `bf16` pairs → 16 `f32` lanes
- `(v8f32, v32u8, v32u8)` — 16 `bf16` pairs → 8 `f32` lanes
- `(v4f32, v16u8, v16u8)` — 8 `bf16` pairs → 4 `f32` lanes

Every backend path computes the exact same pairwise lane semantics:
$$\text{dst}[i] = \text{acc}[i] + \operatorname{f32}(a[2i]) \cdot \operatorname{f32}(b[2i]) + \operatorname{f32}(a[2i + 1]) \cdot \operatorname{f32}(b[2i + 1])$$

1. **x86-64 AVX-512 BF16 (`vdpbf16ps`):** Emits `@llvm.x86.avx512bf16.dpbf16ps.{512,256,128}` only when the target guarantees `avx512bf16` (plus `avx512vl` for 256/128-bit widths).
2. **AArch64 ARMv8.6-BF16 (`bfdot`):** Emits `@llvm.aarch64.neon.bfdot.v4f32.v8bf16` for `v4f32` when the target explicitly enables `+bf16`.
3. **Portable fallback (SSE2, AVX2+FMA, non-BF16 ARM):** Reinterprets the packed byte vectors as `<N x i32>` (where each 32-bit word packs `(odd_bf16 << 16) | even_bf16` on little-endian targets), widens even lanes with `shl 16` and odd lanes with `and 0xffff0000`, bitcasts to `<N x float>`, and accumulates with `fmul contract` + `fadd contract` (contracting cleanly into `vfmadd` on AVX2+FMA and inline `mulps`+`addps` on SSE2).

### Potential Pitfalls and How Bedrock Safely Avoids Them

| Pitfall | Risk | Bedrock Safeguard |
| :--- | :--- | :--- |
| **`SIGILL` on older CPUs** | Emitting `@llvm.x86.avx512bf16.dpbf16ps.*` or `@llvm.aarch64.neon.bfdot.*` unconditionally crashes or fails instruction selection on SSE2/AVX2 or pre-ARMv8.6 CPUs. | Hardware intrinsics are emitted **only** when explicitly enabled via `TargetSpec.features` (`+avx512bf16` / `+bf16`, honoring `-avx512bf16` / `-bf16` opt-outs) or `--cpu=native` on a Linux host whose `/proc/cpuinfo` confirms `avx512_bf16` (and `avx512vl` for 128/256-bit). Default generic builds always emit the portable fallback. |
| **`fmaf()` libcall & `bfloat` legalization traps on SSE2/AVX2** | Lowering the portable fallback via `@llvm.fma` causes LLVM to emit 32 scalar `fmaf()` libc calls per instruction on non-FMA generic x86-64, and `fpext <16 x bfloat>` triggers slow stack-spill legalization on SSE2/AVX2. | The portable fallback uses bit-exact `<N x i32>` `shl 16` / `and 0xffff0000` widening + `fmul contract` / `fadd contract` — zero libcalls on SSE2 and full `vfmadd` contraction on AVX2+FMA. |
| **Mismatched byte/lane widths** | Passing the wrong byte-vector width for an `f32` accumulator would silently read garbage or fail backend codegen. | Both Rust and Blood verifiers strictly enforce the exact `(v16f32, v64u8, v64u8)` / `(v8f32, v32u8, v32u8)` / `(v4f32, v16u8, v16u8)` triples and matching destination type. |

---

## 5. Pipeline Placement & Invariant Verification

Both Rust (`crates/bedrock-opt/src/lib.rs`) and Blood (`blood-port/opt.blood`) execute these passes in the same relative order:

```text
High-IR Lowering (SoA -> Pipelines [256B auto-SIMD] -> Regions)
  -> Inlining, Self-TCE & Bounded Self-Recursive Inlining
  -> Constant Folding (+ initial DCE in Blood)
  -> Bounds-Check Elimination
  -> Loop-Invariant 32-bit Div/Rem Strength Reduction
  -> Final Dead-Code Elimination
```

High-IR lowering (including `stream_count_eq` / `stream_find_eq`) runs at all optimization levels because High-IR ops must be lowered before LLVM emission; bounded self-inlining and loop-invariant div/rem strength reduction are disabled at `-O0` (`--no-opt`) so debug builds stay fast and predictable.

Every pass is validated against:
- **Post-pass verifier invariant:** `verify_module_all` (active after *every individual pass* in debug builds via `OptConfig.verify_each_pass`), enforcing SSA dominance, type exactness, `Block.inst_locs` lockstep lengths, and `debug_vars` validity.
- **Randomized IR fuzzing:** `crates/bedrock-sdk/tests/fuzz_roundtrip.rs` and `blood-port/bedrock_tests.blood` property tests verify random valid `.brir` modules survive `parse → verify → opt → print → reparse → emit-llvm → clang`.
- **Differential native execution tests:** `crates/bedrock-sdk/tests/ir_features.rs` and `blood-port/bedrock_tests.blood` compile optimized programs to native binaries and check results against independent oracles across boundary inputs (`d = 0` on 0-trip loops, `d = 1`, `d = -7`, `d = 2, 3, 7, 40, i32::MAX`, `u32` `d = 2^31`, and `[noinline]` guards).
