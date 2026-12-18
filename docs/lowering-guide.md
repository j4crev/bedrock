# Bedrock Lowering Guide

Concrete recipes for lowering common language constructs into Bedrock IR (`.brir`) or via the Rust `bedrock-sdk` SDK. For the complete instruction and syntax reference, see [docs/brir-spec.md](brir-spec.md) (or run `bedrock spec`).

---

## 1. Control Flow & Mutable Locals (`if`/`else`, `while`)

Bedrock IR uses **block parameters** instead of `phi` nodes, and the entry block never takes block parameters.

### Option A: Direct SSA with block parameters (cleanest `.brir`)

```brir
; sum(n): returns 0 + 1 + ... + (n - 1)
fn @sum(%n: u64) -> u64 {
  entry:
    %zero = iconst u64 0
    %one = iconst u64 1
    br loop(%zero, %zero)

  loop(%i: u64, %acc: u64):
    %cond = icmp ult %i, %n
    br_if %cond, body(), done(%acc)

  body:
    %next_acc = add %acc, %i
    %next_i = add %i, %one
    br loop(%next_i, %next_acc)

  done(%result: u64):
    ret %result
}
```

### Option B: `stack_alloc` locals (simplest for non-Rust text emitters)

If your frontend emits `.brir` text and you don't want to compute SSA yourself, allocate each mutable local with `stack_alloc` and `load`/`store` it—LLVM's `mem2reg` promotes stack slots back into registers at `-O3`:

```brir
fn @abs_i64(%x: i64) -> i64 {
  entry:
    %res = stack_alloc 8, align 8
    %zero = iconst i64 0
    %is_neg = icmp slt %x, %zero
    br_if %is_neg, neg(), pos()

  neg:
    %nx = sub %zero, %x
    store i64 %res, %nx
    br done()

  pos:
    store i64 %res, %x
    br done()

  done:
    %out = load i64 %res
    ret %out
}
```

> **Note when mixing `stack_alloc` locals with scoped `region`s or `stream<T>`:** Keep `region` handles, `stream<T>` values, and pointers returned by `region_alloc` in direct SSA values rather than spilling them into `stack_alloc` slots. Because `stack_alloc` is hoisted to function entry (outliving `region_enter`..`region_exit`), storing a `region_alloc` pointer into a `stack_alloc` slot is rejected by `E_VERIFY_REGION` (store mutable region-scoped pointers in a slot allocated inside the same region or pass them via block parameters).

### Rust SDK (`IrBuilder` + automatic SSA)

In Rust, you don't need either manual block params or `stack_alloc`—declare mutable locals on `IrBuilder` and let `SsaBuilder` insert minimal block parameters automatically:

```rust
use bedrock_sdk::ir::{IcmpOp, ModuleBuilder, Type};

let mut mb = ModuleBuilder::new();
let mut b = mb.begin_ir_builder("sum", Type::U64);
let n = b.add_param("n", Type::U64);
let v_i = b.declare_named_var("i", Type::U64);
let v_acc = b.declare_named_var("acc", Type::U64);

let entry = b.create_and_switch("entry");
let loop_bb = b.create_block("loop");
let body_bb = b.create_block("body");
let done_bb = b.create_block("done");

b.seal_block(entry).unwrap();
let zero = b.iconst(Type::U64, 0);
let one = b.iconst(Type::U64, 1);
b.def_var(v_i, zero).unwrap();
b.def_var(v_acc, zero).unwrap();
b.br(loop_bb, vec![]);

b.switch_to_block(loop_bb);
let cur_i = b.use_var(v_i).unwrap();
let cond = b.icmp(IcmpOp::Ult, cur_i, n);
b.br_if(cond, body_bb, vec![], done_bb, vec![]);

b.switch_to_block(body_bb);
b.seal_block(body_bb).unwrap();
let acc = b.use_var(v_acc).unwrap();
let next_acc = b.add(acc, cur_i);
let next_i = b.add(cur_i, one);
b.def_var(v_acc, next_acc).unwrap();
b.def_var(v_i, next_i).unwrap();
b.br(loop_bb, vec![]);

b.switch_to_block(done_bb);
b.seal_block(done_bb).unwrap();
b.seal_block(loop_bb).unwrap(); // all predecessors of loop_bb are now emitted
let result = b.use_var(v_acc).unwrap();
b.ret(result);
```

When lowering general statements (`return`, `break`, `continue`, nested `if`/`while`):
- Check `b.is_terminated()` before emitting fallthrough branches or subsequent statements in a block.
- Seal a loop's exit block *after* lowering the loop body if `break` statements branch to it (just like sealing the loop header after backedges/`continue` edges). Dropping `IrBuilder` also auto-seals any remaining blocks via `seal_all_blocks()`, or call `b.seal_all_blocks()?` explicitly to handle `SsaError`.
- Use `b.ret_void()` for `Type::Void` functions and `b.unreachable()` for statically unreachable merge blocks (e.g., when every branch returns).

### Forward Declarations, Mutual Recursion, & Arithmetic in Rust (`IrBuilder`)

`ModuleBuilder::begin_ir_builder` creates and immediately builds a single function. For arbitrary call order or mutual recursion, pre-declare functions in pass 1 with `declare_func` (or `declare_func_multi`), then populate bodies in pass 2 with `ir_builder`:

```rust
use bedrock_sdk::ir::{Callee, FcmpOp, ModuleBuilder, Type};

let mut mb = ModuleBuilder::new();
let puts = mb.declare_extern("puts", vec![Type::Ptr], Type::I32); // ExternId
let is_even_id = mb.declare_func("is_even", Type::Bool);           // FuncId
let is_odd_id = mb.declare_func("is_odd", Type::Bool);             // FuncId

// Store mixed internal (`FuncId`) and external (`ExternId`) targets as `Callee`:
let target: Callee = is_odd_id.into();
let _ext_target: Callee = puts.into();

{
    let mut b = mb.ir_builder(is_even_id);
    let n = b.add_param("n", Type::I64);
    let entry = b.create_and_switch("entry");
    b.seal_block(entry).unwrap();

    // Intern string/byte constants directly through `IrBuilder`:
    let _msg = b.intern_cstr("hi", "hello");

    // `b.call(...)` accepts FuncId, ExternId, or Callee and returns Option<ValueId>
    // (`None` for void functions, `Some(val)` for single-value returns):
    let one = b.iconst(Type::I64, 1);
    let n1 = b.sub(n, one);
    let res = b.call(target, vec![n1]).unwrap();
    b.ret(res);
}
```

`IrBuilder` provides 1:1 shorthands matching `.brir` mnemonics (as well as generic `int_bin`/`float_bin`/`float_unary` dispatchers):

- **Integer ops:** `b.add`, `b.sub`, `b.mul`, `b.sdiv`, `b.udiv`, `b.srem`, `b.urem`, `b.and`, `b.or`, `b.xor`, `b.shl`, `b.ushr`, `b.sshr`, `b.rotl`, `b.rotr`, `b.icmp(IcmpOp::..., lhs, rhs)`
- **Float ops:** `b.fconst(Type::F64, 1.5)`, `b.fadd`, `b.fsub`, `b.fmul`, `b.fdiv`, `b.fmin`, `b.fmax`, `b.fneg`, `b.fabs`, `b.fsqrt`, `b.fcmp(FcmpOp::..., lhs, rhs)`
- **Casts & selection:** `b.zext(ty, v)`, `b.sext(ty, v)`, `b.trunc(ty, v)`, `b.sitofp(Type::F64, v)`, `b.uitofp(Type::F64, v)`, `b.fptosi(Type::I64, v)`, `b.fptoui(Type::I64, v)`, `b.fpext(Type::F64, v)`, `b.fptrunc(Type::F32, v)`, `b.bitcast(ty, v)`, `b.select(cond, t, f)`

---

## 2. Structs, Tagged Enums, and `match`

Bedrock operates on scalars and opaque `ptr`. Lay out aggregates with explicit byte offsets (`stack_alloc` + `ptr_add` + `load`/`store`) and dispatch enum tags with `switch`:

```brir
; enum Value { Empty = 0, Int(i64) = 1 } -> size 16, align 8: tag @ +0 (u8), payload @ +8 (i64)
fn @unwrap_or(%val_ptr: ptr, %fallback: i64) -> i64 {
  entry:
    %tag = load u8 %val_ptr
    switch %tag, default on_empty(), [1 => on_int()]

  on_int:
    %off8 = iconst u64 8
    %payload_ptr = ptr_add %val_ptr, %off8
    %v = load i64 %payload_ptr
    ret %v

  on_empty:
    ret %fallback
}
```

In Rust (`bedrock-sdk`), use `LayoutEngine` so you never compute offsets or padding by hand:

```rust
use bedrock_sdk::ir::Type;
use bedrock_sdk::{LayoutEngine, LayoutType};

let le = LayoutEngine::host();

// Struct layout: alloc, store, load, and copy
let pt = le.struct_layout(&[
    LayoutType::Scalar(Type::I64),
    LayoutType::Scalar(Type::I64),
]).unwrap();
let pt_slot = le.alloc_struct_ir(&mut b, &pt);
le.store_struct_field_ir(&mut b, pt_slot, &pt, 0, val_x).unwrap();
let x = le.load_struct_field_ir(&mut b, pt_slot, &pt, 0).unwrap();
le.copy_struct_ir(&mut b, dst_slot, pt_slot, &pt);

// Tagged enum layout: alloc, store/load tag & payload, dispatch with `switch`
let val_enum = le.enum_layout(None, &[vec![], vec![LayoutType::Scalar(Type::I64)]]).unwrap();
let slot = le.alloc_enum_ir(&mut b, &val_enum);
le.store_enum_tag_ir(&mut b, slot, &val_enum, 1).unwrap();
le.store_enum_field_ir(&mut b, slot, &val_enum, 1, 0, val_i64).unwrap();
le.copy_enum_ir(&mut b, dst_enum_slot, slot, &val_enum);

// `b.switch` accepts bare `BlockId`s or `BranchTarget::with_args(bb, args)`:
let tag = le.load_enum_tag_ir(&mut b, slot, &val_enum);
b.switch(tag, on_empty_bb, [(1, on_int_bb)]);
// Inside `on_int_bb`:
let payload = le.load_enum_field_ir(&mut b, slot, &val_enum, 1, 0).unwrap();

// Fixed-size array with bounds-checked indexing (`trap_if` exits with code 101 + `@loc`):
let arr_l = le.array_layout(&LayoutType::Scalar(Type::I64), 4).unwrap();
let arr = le.alloc_array_ir(&mut b, &arr_l);
let idx_u64 = b.bitcast(Type::U64, idx_i64); // catches both negative and >= len
let len_u64 = b.iconst(Type::U64, 4);
let oob = b.icmp(IcmpOp::Uge, idx_u64, len_u64);
b.trap_if(oob, "index out of bounds");
let elem = le.load_elem_ir(&mut b, arr, &arr_l, idx_u64).unwrap();
le.copy_array_ir(&mut b, dst_arr, arr, &arr_l);
```

---

## 3. Slices, Strings, and `(value, err)` Returns

Represent slices/strings as two SSA values `(ptr, u64)`—no heap wrapper or hidden runtime needed. Use **multi-value returns** for fallible functions instead of exceptions:

```brir
; checked_div(a, b) -> (result, ok)
; Guards BOTH division by zero AND signed overflow (`i64::MIN / -1`), both of which are UB in LLVM `sdiv`.
fn @checked_div(%a: i64, %b: i64) -> (i64, bool) {
  entry:
    %zero = iconst i64 0
    %is_zero = icmp eq %b, %zero
    %min = iconst i64 -9223372036854775808
    %neg1 = iconst i64 -1
    %is_min = icmp eq %a, %min
    %is_neg1 = icmp eq %b, %neg1
    %is_ovf = and %is_min, %is_neg1
    %bad = or %is_zero, %is_ovf
    br_if %bad, err(), ok()

  err:
    %f = iconst bool false
    ret %zero, %f

  ok:
    %q = sdiv %a, %b
    %t = iconst bool true
    ret %q, %t
}

fn @caller(%x: i64, %y: i64) -> i64 {
  entry:
    %q, %ok = call @checked_div(%x, %y)
    %zero = iconst i64 0
    %out = select %ok, %q, %zero
    ret %out
}
```

In Rust (`bedrock-sdk`), use `declare_func_multi` (or `begin_ir_builder_multi`), `ret_multi`, and `call_multi`:

```rust
let div_id = mb.declare_func_multi("checked_div", vec![Type::I64, Type::Bool]);
// Inside `checked_div`:
b.ret_multi(vec![q, is_ok]);
// At call site:
let rets = b.call_multi(div_id, vec![x, y]); // [q, ok]
```

---

## 4. Closures and Interfaces / Static Vtables

Lower **closures** to a `(fn_ptr, env_ptr)` pair and **interfaces/traits** to a `(data_ptr, vtable_ptr)` fat pointer where the vtable lives in read-only static `data`:

```brir
fn @counter_get(%env: ptr) -> i64 {
  entry:
    %v = load i64 %env
    ret %v
}

; Read-only vtable in .rodata containing function pointers
data @CounterVtable align 8 = [ func @counter_get ]

fn @invoke_getter(%data: ptr, %vtable: ptr) -> i64 {
  entry:
    %fp = load ptr %vtable [readonly]
    %res = call_indirect %fp(%data) : (ptr) -> i64
    ret %res
}
```

For loop/collection closures, Bedrock's `stream_map` / `stream_filter` / `stream_reduce` also accept explicit capture arguments directly (`stream_map %s, @scale(%factor)`) and fuse + inline the entire pipeline with zero indirect call overhead.

In Rust (`bedrock-sdk`), emit static vtables with `declare_data_items` + `DataInit::SymAddr`, function pointers with `func_addr`, and indirect calls with `call_indirect`:

```rust
use bedrock_sdk::ir::{
    DataInit, DataLinkage, DataRelocTarget, MemAttrs, StreamElem, Type,
};

// Read-only static vtable in .rodata:
let vtable = mb.declare_data_items(
    "CounterVtable",
    DataLinkage::Local,
    false, // read-only
    8,     // align 8
    vec![DataInit::SymAddr { target: DataRelocTarget::Func(counter_get_id), addend: 0 }],
);

// Inside a function builder `b`:
let vtable_ptr = b.data_addr(vtable);
let fp = b.load_with_attrs(
    Type::Ptr,
    vtable_ptr,
    MemAttrs { readonly: true, ..MemAttrs::default() },
);
let res = b.call_indirect(fp, vec![Type::Ptr], vec![Type::I64], vec![data_ptr])[0];

// Scoped arena (escape-verified by `module.verify()`):
let r = b.region_enter();
let sz = b.iconst(Type::U64, 16);
let tmp = b.region_alloc(r, sz, 8);
// ... use `tmp` ...
b.region_exit(r); // remember LIFO exit before any early `ret`/`br` out of the arena

// Fused stream pipeline with capture args (`bedrock-opt` fuses to one zero-alloc loop):
let s0 = b.stream_slice(StreamElem::I64, arr_ptr, len_u64);
let s1 = b.stream_filter(s0, is_gt_fid, vec![thresh]);
let s2 = b.stream_map(s1, affine_fid, vec![scale, bias]);
let total = b.stream_reduce(s2, zero, sum_step_fid, vec![]);
```

---

## 5. Multi-Module Builds & C FFI

Mark public symbols `export` in one module and import them with `extern` in another—Bedrock checks cross-module symbol and signature compatibility before linking:

```brir
; math.brir
export fn @square(%x: i64) -> i64 {
  entry:
    %r = mul %x, %x
    ret %r
}
```

```brir
; main.brir
extern fn @square(i64) -> i64

fn @main() -> i32 {
  entry:
    %six = iconst i64 6
    %sq = call @square(%six)
    %out = trunc i32 %sq
    ret %out
}
```

Compile and link them together (with optional incremental `.o` caching):

```sh
bedrock check math.brir main.brir --diagnostics=json
bedrock build math.brir main.brir --cache-dir=.bedrock-cache -o app
```

- **Rust SDK:** Mark exported functions with `b.set_exported()` (or `b.set_linkage(FnLinkage::Export)`) and pass `&[("math", &math_mod), ("main", &main_mod)]` to `compile_modules_and_link`:
  ```rust
  use std::path::Path;
  use bedrock_sdk::ir::{ModuleBuilder, Type};
  use bedrock_sdk::{compile_modules_and_link, BuildConfig};

  // In math module:
  let mut b = math_mb.begin_ir_builder("square", Type::I64);
  b.set_exported();
  // ...

  compile_modules_and_link(
      &[("math", &math_mod), ("main", &main_mod)],
      Path::new("app"),
      &BuildConfig::default(),
  ).unwrap();
  ```
- **Rust SDK C FFI & variadic calls (`bedrock_sdk::c_abi`):** Use `CExternFn::declare` / `CExternFn::declare_variadic` to bind a C signature once and invoke it with automatic ABI lowering and C default argument promotions across Linux/macOS x86-64 and ARM64:
  ```rust
  use bedrock_sdk::c_abi::{CAbi, CArgValue, CExternFn, CType};

  let printf = CExternFn::declare_variadic(
      &mut mb,
      "printf",            // IR symbol name
      "printf",            // C linker symbol name
      &[CType::Ptr],       // fixed params
      Some(&CType::I32),   // return type (`None` for void)
      CAbi::host(),
  );
  // Inside a function builder `b`:
  printf.emit_call_variadic(
      &mut b,
      &[CArgValue::Scalar(fmt_ptr)],
      &[(CType::I64, CArgValue::Scalar(val_i64))],
      None,                // optional sret slot
  );
  ```
- **Non-Rust (`libbedrock`):** Pass a `BedrockModuleInput[2]` array to `bedrock_build(...)` via [crates/bedrock-capi/include/bedrock.h](../crates/bedrock-capi/include/bedrock.h).

---

## 6. Debugging Lowering Mistakes Fast

1. Attach `@loc("source.lang":line:col)` to instructions/terminators and add `dbg_var` entries so both traps and `-g` DWARF debuggers point back to your source language. In Rust:
   ```rust
   use bedrock_sdk::ir::SourceLoc;
   use bedrock_sdk::BuildConfig;

   b.set_loc(SourceLoc { file: "app.lang".into(), line: 12, col: 5 });
   b.add_debug_var("x", param_val, Some(1)); // 1-based arg index for params
   b.add_debug_var("total", local_val, None); // `None` for locals

   let cfg = BuildConfig { debug_info: true, ..BuildConfig::default() };
   ```
2. Verify, inspect, and test IR early:
   - **CLI:** Run `bedrock check ... --diagnostics=json` (or `bedrock_check` in `libbedrock`) to get all parser, type, dominance, and link errors in a single pass with spans and `fix_hint`s.
   - **Rust SDK:** Call `module.verify()` to catch IR bugs before codegen, `module.to_string()` (or `format_module(&module)`) to inspect canonical `.brir` text, and `compile_and_run_captured(&module, &cfg, &[])` in integration tests to capture exit status, stdout, and stderr.
3. Run `bedrock opt file.brir --dump-passes` to watch every high-level lowering pass (SoA, stream fusion, regions, bounds-check elimination) transform your IR step by step.
4. For a complete standalone Rust compiler example (`cargo run --manifest-path examples/minilang/Cargo.toml -- run examples/minilang/programs/geometry.ml`), see [examples/minilang/](../examples/minilang/README.md); for a full-stack reference compiler test suite (generics, tagged enums, closures, arenas, atomic RC + threads, C struct FFI, ThinLTO, and DWARF), see [crates/bedrock-sdk/tests/reflang.rs](../crates/bedrock-sdk/tests/reflang.rs).
