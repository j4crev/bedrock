//! Deterministic, zero-dependency fuzzing and round-trip property tests covering:
//! 1. Recovering `.brir` lexer/parser resilience on corpus mutations, random token soup,
//!    pathological nesting, and boundary literals (never panics; partial modules verify cleanly).
//! 2. Canonical IR round-trip idempotency (`format -> parse -> verify -> format`) on every
//!    example `.brir` file both before and after `bedrock-opt` (with `verify_each_pass: true`).
//! 3. Randomized valid multi-block SSA modules (arithmetic, floats, FMF, CFGs, loops, switch,
//!    memory, `soa`, `region`, `stream_*`, `tail fn`) checked through verify, round-trip,
//!    optimize (`verify_each_pass: true`), LLVM emission, `verify_llvm_ir`, and real `clang`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use bedrock_backend::{
    emit_llvm_ir_with_options, find_clang, verify_llvm_ir, CompileOptions, OptLevel, TempDir,
};
use bedrock_opt::{optimize_module, OptConfig};
use bedrock_sdk::ir::{
    format_module, parse_module, parse_module_recovering, verify_module_all, FastMathFlags, FcmpOp,
    FloatBinOp, FnAttrs, IcmpOp, InlineHint, LoopHint, MemAttrs, MemoryEffect, Module,
    ModuleBuilder, StreamElem, Type,
};

/// Simple deterministic Xorshift64 PRNG so failures are always reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn gen_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.gen_range(items.len())]
    }
}

fn example_brir_files() -> Vec<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.join("../..");
    let mut files = Vec::new();
    for rel in ["examples", "examples/benchmarks"] {
        let dir = root.join(rel);
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("brir") {
                    files.push(path);
                }
            }
        }
    }
    files.sort();
    assert!(!files.is_empty(), "expected .brir corpus under examples/");
    files
}

fn assert_parse_and_verify_no_panic(src: &str) {
    let (module, _spans, _errors) = parse_module_recovering(src);
    // Even on partial/erroneous modules, running the full verifier must never panic.
    let _ = verify_module_all(&module);
}

const FEATURE_SEEDS: &[&str] = &[
    r#"
trap_handler @on_trap
fn @on_trap(%msg: ptr, %file: ptr, %line: u32, %col: u32) -> void {
  entry:
    trap "nested"
}
fn @main() -> i32 {
  entry:
    %r = region_enter
    %p = region_alloc %r, 64, 8
    %x = iconst i64 42
    store i64 %p, %x [align=8]
    %v = load i64 %p [align=8, nonnull, range=0..100]
    assume true
    region_exit %r
    %z = iconst i32 0
    ret %z
}
"#,
    r#"
soa @Pts { a: i64, b: f64, c: i32 }
tbaa @IntTy
dbg_type @Pair = struct(size=16, align=8) { x: i64 @0, y: i64 @8 }
extern fn @ext_pure(i64) -> i64 [pure, readonly, willreturn, noinline]
tail fn @step(%n: i64) -> i64 {
  entry:
    %c = iconst i64 0
    %d = icmp sle %n, %c
    br_if %d, done, cont
  done:
    ret %n
  cont:
    %one = iconst i64 1
    %m = sub %n, %one
    tail_call @step(%m)
}
"#,
    r#"
fn @vec_ops(%p: ptr, %n: i64) -> i32 {
  entry:
    %v = vsplat v4i32 7
    %s = vscale
    %x = fconst f32 1.5
    %y = fadd reassoc contract nnan %x, %x
    %z = fcmp ogt fast %y, %x
    %b = asm "=r,r"(%n) "mov $1, $0" : i64
    %r = iconst i32 0
    ret %r
}
"#,
];

fn mutate_string(base: &str, rng: &mut Rng) -> String {
    let mut bytes = base.as_bytes().to_vec();
    let ops = 1 + rng.gen_range(5);
    const TOKEN_ALPHABET: &[&[u8]] = &[
        b" ",
        b"\n",
        b":",
        b",",
        b"=",
        b"(",
        b")",
        b"{",
        b"}",
        b"[",
        b"]",
        b"<",
        b">",
        b"%",
        b"@",
        b"$",
        b"\"",
        b"\\",
        b"//",
        b"fn ",
        b"ret ",
        b"br_if ",
        b"switch ",
        b"load ",
        b"store ",
        b"iconst ",
        b"i128 ",
        b"u64 ",
        b"f32 ",
        b"nxv4i32 ",
        b"soa ",
        b"region_enter",
        b"stream_slice",
        b"tail_call ",
        b"asm ",
        b"tbaa ",
        b"dbg_type ",
        b"trap_handler ",
        b"align=8",
        b"range=0..10",
        b"fast ",
        b"9999999999999999999999999999999999999999999",
        b"-1",
        b"0xdeadbeef",
        b"\\0",
        b"\\xZZ",
        "\u{00E9}".as_bytes(),
        "\u{2603}".as_bytes(),
    ];

    for _ in 0..ops {
        if bytes.is_empty() {
            bytes.extend_from_slice(rng.pick(TOKEN_ALPHABET));
            continue;
        }
        match rng.gen_range(6) {
            // Byte flip
            0 => {
                let idx = rng.gen_range(bytes.len());
                bytes[idx] ^= (1 + rng.gen_range(127)) as u8;
            }
            // Insert token fragment
            1 => {
                let idx = rng.gen_range(bytes.len() + 1);
                let frag = *rng.pick(TOKEN_ALPHABET);
                bytes.splice(idx..idx, frag.iter().copied());
            }
            // Delete span
            2 => {
                let start = rng.gen_range(bytes.len());
                let max_len = (bytes.len() - start).min(24);
                let del = 1 + rng.gen_range(max_len);
                bytes.drain(start..start + del);
            }
            // Duplicate slice
            3 => {
                let start = rng.gen_range(bytes.len());
                let max_len = (bytes.len() - start).min(32);
                let len = 1 + rng.gen_range(max_len);
                let chunk = bytes[start..start + len].to_vec();
                let dst = rng.gen_range(bytes.len() + 1);
                bytes.splice(dst..dst, chunk);
            }
            // Truncate
            4 => {
                let cut = rng.gen_range(bytes.len());
                bytes.truncate(cut);
            }
            // Swap two slices/lines
            _ => {
                let idx = rng.gen_range(bytes.len());
                bytes[idx] = match rng.gen_range(4) {
                    0 => 0,
                    1 => b'\n',
                    2 => b'\t',
                    _ => b'\r',
                };
            }
        }
    }

    String::from_utf8_lossy(&bytes).into_owned()
}

#[test]
fn parse_module_recovering_never_panics_on_mutations() {
    let mut seeds: Vec<String> = example_brir_files()
        .into_iter()
        .map(|p| fs::read_to_string(p).unwrap())
        .collect();
    seeds.extend(FEATURE_SEEDS.iter().map(|s| (*s).to_string()));

    let mut rng = Rng::new(0xBADC_0FFE_E0DD_F00D);
    // 1,200 deterministic mutations across the corpus + feature seeds
    for _ in 0..1200 {
        let base = rng.pick(&seeds);
        let mutated = mutate_string(base, &mut rng);
        assert_parse_and_verify_no_panic(&mutated);
    }
}

#[test]
fn parse_module_recovering_never_panics_on_random_inputs() {
    const TOKENS: &[&str] = &[
        "fn",
        "export",
        "linkonce",
        "tail",
        "extern",
        "data",
        "soa",
        "tbaa",
        "dbg_type",
        "trap_handler",
        "@f",
        "@g",
        "@d",
        "%a",
        "%b",
        "%0",
        "entry",
        "L1",
        "i1",
        "i8",
        "i16",
        "i32",
        "i64",
        "i128",
        "u8",
        "u64",
        "u128",
        "f16",
        "bf16",
        "f32",
        "f64",
        "ptr",
        "void",
        "region",
        "v4i32",
        "nxv4i32",
        "add",
        "sub",
        "mul",
        "sdiv",
        "fadd",
        "fma",
        "icmp",
        "fcmp",
        "eq",
        "slt",
        "ogt",
        "iconst",
        "fconst",
        "load",
        "store",
        "stack_alloc",
        "call",
        "tail_call",
        "call_indirect",
        "br",
        "br_if",
        "switch",
        "ret",
        "trap",
        "trap_if",
        "soa_alloc",
        "soa_load",
        "soa_store",
        "soa_free",
        "region_enter",
        "region_alloc",
        "region_exit",
        "stream_slice",
        "stream_soa",
        "stream_range",
        "stream_map",
        "stream_filter",
        "stream_reduce",
        "stream_count_eq",
        "stream_find_eq",
        "asm",
        "assume",
        "(",
        ")",
        "{",
        "}",
        "[",
        "]",
        ",",
        ":",
        "=",
        "->",
        ";",
        "..",
        "0",
        "1",
        "-1",
        "42",
        "1e999",
        "nan",
        "inf",
        "\"hi\\0\"",
        "\"unclosed",
        "// comment",
        "\n",
    ];

    let mut rng = Rng::new(0x5EED_1234_ABCD_5678);
    // 600 random structured token-soup programs
    for _ in 0..600 {
        let len = 1 + rng.gen_range(80);
        let mut s = String::new();
        for _ in 0..len {
            s.push_str(rng.pick(TOKENS));
            if rng.gen_bool() {
                s.push(' ');
            }
        }
        assert_parse_and_verify_no_panic(&s);
    }

    // 400 random raw byte/ASCII strings
    for _ in 0..400 {
        let len = rng.gen_range(128);
        let bytes: Vec<u8> = (0..len).map(|_| rng.gen_range(128) as u8).collect();
        let s = String::from_utf8_lossy(&bytes);
        assert_parse_and_verify_no_panic(&s);
    }
}

#[test]
fn parser_deep_nesting_and_boundary_inputs() {
    let cases = [
        "".to_string(),
        "   \n\t\r\n  ".to_string(),
        "// only a comment".to_string(),
        "\"".to_string(),
        "\"\\".to_string(),
        "\"\\x".to_string(),
        "\"\\u{".to_string(),
        "(".repeat(500) + &")".repeat(500),
        "{".repeat(500) + &"}".repeat(500),
        "[".repeat(500) + &"]".repeat(500),
        format!("fn @{}() -> void {{ entry: ret }}", "a".repeat(4096)),
        format!(
            "fn @m() -> i128 {{ entry: %x = iconst i128 {} ret %x }}",
            "9".repeat(200)
        ),
        format!(
            "fn @m() -> f64 {{ entry: %x = fconst f64 1.{}e99999 ret %x }}",
            "5".repeat(200)
        ),
        "fn @m() -> void {\nentry:\n".to_string()
            + &"  %a = iconst i32 1\n".repeat(400)
            + "  ret\n}",
        "data @d = [".to_string() + &"i8 1, ".repeat(300) + "i8 2]",
        "dbg_type @t = struct(size=8, align=8) { ".to_string() + &"f: ptr @0, ".repeat(200) + "}",
    ];

    for c in &cases {
        assert_parse_and_verify_no_panic(c);
    }
}

fn assert_module_roundtrip_and_opt(
    label: &str,
    module: &Module,
    check_clang: bool,
    temp: &TempDir,
) {
    // 1. Original module must verify cleanly.
    if let Err(errs) = verify_module_all(module) {
        panic!("{label}: initial verify failed: {errs:?}");
    }

    // 2. Canonical format -> parse -> verify -> format must be idempotent.
    let text1 = format_module(module);
    let reparsed1 = parse_module(&text1)
        .unwrap_or_else(|e| panic!("{label}: reparse failed: {e}\n--- IR ---\n{text1}"));
    if let Err(errs) = verify_module_all(&reparsed1) {
        panic!("{label}: reparsed verify failed: {errs:?}\n--- IR ---\n{text1}");
    }
    let text2 = format_module(&reparsed1);
    assert_eq!(text1, text2, "{label}: format_module is not idempotent");

    // 3. Full optimization pipeline with per-pass verification enabled.
    let mut opt_mod = module.clone();
    let cfg = OptConfig {
        verify_each_pass: true,
        ..OptConfig::default()
    };
    optimize_module(&mut opt_mod, &cfg);
    if let Err(errs) = verify_module_all(&opt_mod) {
        panic!("{label}: post-opt verify failed: {errs:?}");
    }

    // 4. Optimized module must also round-trip idempotently.
    let opt_text1 = format_module(&opt_mod);
    let opt_reparsed = parse_module(&opt_text1).unwrap_or_else(|e| {
        panic!("{label}: post-opt reparse failed: {e}\n--- OPT IR ---\n{opt_text1}")
    });
    if let Err(errs) = verify_module_all(&opt_reparsed) {
        panic!("{label}: post-opt reparsed verify failed: {errs:?}\n--- OPT IR ---\n{opt_text1}");
    }
    let opt_text2 = format_module(&opt_reparsed);
    assert_eq!(
        opt_text1, opt_text2,
        "{label}: post-opt format_module is not idempotent"
    );

    // 5. LLVM IR emission + structural verification (and optional clang syntax/codegen check).
    let opts = CompileOptions {
        opt_level: OptLevel::Speed,
        ..CompileOptions::default()
    };
    let ll = emit_llvm_ir_with_options(&opt_mod, &opts)
        .unwrap_or_else(|e| panic!("{label}: emit_llvm_ir failed: {e}"));
    verify_llvm_ir(&ll)
        .unwrap_or_else(|e| panic!("{label}: verify_llvm_ir failed: {e}\n--- LL ---\n{ll}"));

    if check_clang {
        if let Some(clang) = find_clang() {
            let safe_name = label.replace(|c: char| !c.is_ascii_alphanumeric(), "_");
            let ll_path = temp.path().join(format!("{safe_name}.ll"));
            let o_path = temp.path().join(format!("{safe_name}.o"));
            fs::write(&ll_path, &ll).unwrap();
            let out = Command::new(clang)
                .args(["-O2", "-Wno-override-module", "-c", "-x", "ir"])
                .arg(&ll_path)
                .arg("-o")
                .arg(&o_path)
                .output()
                .expect("invoke clang");
            assert!(
                out.status.success(),
                "{label}: clang rejected emitted LLVM IR:\n{}\n--- LL ---\n{ll}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

#[test]
fn corpus_brir_roundtrip_opt_and_clang_accept() {
    let temp = TempDir::new("fuzz_corpus").unwrap();
    for path in example_brir_files() {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let src = fs::read_to_string(&path).unwrap();
        let module = parse_module(&src).unwrap_or_else(|e| panic!("{name}: parse failed: {e}"));
        assert_module_roundtrip_and_opt(&name, &module, true, &temp);
    }
}

fn gen_random_valid_module(seed: u64) -> Module {
    let mut rng = Rng::new(seed);
    let mut mb = ModuleBuilder::new();

    // Optional extern with varied function attributes
    let ext_attrs = FnAttrs {
        memory: if rng.gen_bool() {
            MemoryEffect::None
        } else {
            MemoryEffect::Read
        },
        willreturn: true,
        inline: if rng.gen_bool() {
            InlineHint::NoInline
        } else {
            InlineHint::Default
        },
        cold: rng.gen_bool(),
        ..FnAttrs::default()
    };
    let ext_fn = mb.declare_extern("ext_helper", vec![Type::I64], Type::I64);
    mb.set_extern_attrs(ext_fn, ext_attrs);

    // Optional helper function for inlining / calls / streams
    let helper_id = {
        let mut b = mb.begin_ir_builder("helper", Type::I64);
        let x = b.add_param("x", Type::I64);
        b.create_and_switch("entry");
        let k = b.iconst(Type::I64, 1 + rng.gen_range(17) as i64);
        let r = match rng.gen_range(4) {
            0 => b.add(x, k),
            1 => b.sub(x, k),
            2 => b.mul(x, k),
            _ => b.xor(x, k),
        };
        b.ret(r);
        let id = b.func_id();
        b.finish().unwrap();
        id
    };

    // Predicate helper for stream_filter
    let pred_id = {
        let mut b = mb.begin_ir_builder("pred", Type::Bool);
        let x = b.add_param("x", Type::I64);
        b.create_and_switch("entry");
        let thr = b.iconst(Type::I64, rng.gen_range(10) as i64);
        let cmp = b.icmp(IcmpOp::Sgt, x, thr);
        b.ret(cmp);
        let id = b.func_id();
        b.finish().unwrap();
        id
    };

    // Reduce helper for stream_reduce
    let red_id = {
        let mut b = mb.begin_ir_builder("red", Type::I64);
        let acc = b.add_param("acc", Type::I64);
        let x = b.add_param("x", Type::I64);
        b.create_and_switch("entry");
        let r = b.add(acc, x);
        b.ret(r);
        let id = b.func_id();
        b.finish().unwrap();
        id
    };

    // Optional SoA schema (with intentionally dead fields to exercise dead-column elim)
    let schema = mb.declare_soa(
        "Row",
        vec![
            ("hot".into(), Type::I64),
            ("dead_f".into(), Type::F64),
            ("tag".into(), Type::I32),
        ],
    );

    // Optional tail-recursive function using `tail_call`
    {
        let mut b = mb.begin_ir_builder("tail_sum", Type::I64);
        b.set_tail(true);
        let tail_id = b.func_id();
        let n = b.add_param("n", Type::I64);
        let acc = b.add_param("acc", Type::I64);
        b.create_and_switch("entry");
        let zero = b.iconst(Type::I64, 0);
        let done = b.icmp(IcmpOp::Sle, n, zero);
        let b_done = b.create_block("done");
        let b_step = b.create_block("step");
        b.br_if(done, b_done, vec![], b_step, vec![]);
        b.switch_to_block(b_done);
        b.ret(acc);
        b.switch_to_block(b_step);
        let one = b.iconst(Type::I64, 1);
        let n1 = b.sub(n, one);
        let acc1 = b.add(acc, n);
        b.tail_call(tail_id, vec![n1, acc1]);
        b.finish().unwrap();
    }

    // Main randomized function exercising CFG, loops, memory, floats, SoA, region, streams
    let mut b = mb.begin_ir_builder("main_fn", Type::I64);
    let n = b.add_param("n", Type::I64);
    let ptr_arg = b.add_param("buf", Type::Ptr);
    let entry = b.create_and_switch("entry");
    let _ = entry;

    let mut acc = b.iconst(Type::I64, rng.gen_range(5) as i64);

    // Randomized arithmetic chain
    for _ in 0..3 + rng.gen_range(4) {
        let rhs = b.iconst(Type::I64, 1 + rng.gen_range(31) as i64);
        acc = match rng.gen_range(8) {
            0 => b.add(acc, rhs),
            1 => b.sub(acc, rhs),
            2 => b.mul(acc, rhs),
            3 => b.and(acc, rhs),
            4 => b.or(acc, rhs),
            5 => b.xor(acc, rhs),
            6 => {
                let sh = b.iconst(Type::I64, rng.gen_range(8) as i64);
                b.shl(acc, sh)
            }
            _ => b.call(helper_id, vec![acc]).unwrap(),
        };
    }

    // Float arithmetic with granular FastMathFlags
    if rng.gen_bool() {
        let fa = b.fconst(Type::F64, 1.5);
        let fb = b.fconst(Type::F64, 2.25);
        let fmf = FastMathFlags {
            nnan: rng.gen_bool(),
            ninf: rng.gen_bool(),
            contract: rng.gen_bool(),
            reassoc: rng.gen_bool(),
            ..FastMathFlags::NONE
        };
        let fc = b.float_bin_fmf(FloatBinOp::Fadd, fa, fb, fmf);
        let fg = b.fcmp(FcmpOp::Gt, fc, fa);
        let one = b.iconst(Type::I64, 1);
        let zero = b.iconst(Type::I64, 0);
        let delta = b.select(fg, one, zero);
        acc = b.add(acc, delta);
    }

    // Stack allocation + aligned load/store with range metadata
    if rng.gen_bool() {
        let slot = b.stack_alloc(16, 8);
        let mut attrs = MemAttrs::new().with_natural_align(Type::I64);
        attrs.range = Some((0, 1000));
        b.store_with_attrs(
            Type::I64,
            slot,
            acc,
            MemAttrs::new().with_natural_align(Type::I64),
        );
        let loaded = b.load_with_attrs(Type::I64, slot, attrs);
        acc = b.add(acc, loaded);
    }

    // Optional call to pure/readonly extern
    if rng.gen_bool() {
        let ext_res = b.call(ext_fn, vec![acc]).unwrap();
        acc = b.xor(acc, ext_res);
    }

    // Optional lexical region arena
    if rng.gen_bool() {
        let reg = b.region_enter();
        let sz = b.iconst(Type::U64, 32);
        let mem = b.region_alloc(reg, sz, 8);
        b.store_aligned(Type::I64, mem, acc, 8);
        let val = b.load_aligned(Type::I64, mem, 8);
        acc = b.add(acc, val);
        b.region_exit(reg);
    }

    // Optional SoA table with dead column
    if rng.gen_bool() {
        let count = b.iconst(Type::U64, 4);
        let tbl = b.soa_alloc(schema, count);
        let idx0 = b.iconst(Type::U64, 0);
        b.soa_store(schema, 0, tbl, idx0, acc);
        let fdead = b.fconst(Type::F64, std::f64::consts::PI);
        b.soa_store(schema, 1, tbl, idx0, fdead);
        let got = b.soa_load(schema, 0, tbl, idx0);
        acc = b.add(acc, got);
        b.soa_free(tbl);
    }

    // Optional fused stream pipeline (covers reduce, count_eq, and find_eq auto-SIMD paths)
    if rng.gen_bool() {
        let zero_u = b.iconst(Type::U64, 0);
        let slice_len = b.iconst(Type::U64, 8);
        match rng.gen_range(3) {
            0 => {
                let s = b.stream_slice(StreamElem::I64, ptr_arg, slice_len);
                let s = if rng.gen_bool() {
                    b.stream_filter(s, pred_id, vec![])
                } else {
                    s
                };
                let s = if rng.gen_bool() {
                    b.stream_map(s, helper_id, vec![])
                } else {
                    s
                };
                let reduced = b.stream_reduce(s, acc, red_id, vec![]);
                acc = b.add(acc, reduced);
            }
            1 => {
                let s = b.stream_range(zero_u, slice_len);
                let needle = b.iconst(Type::U64, rng.gen_range(8) as i64);
                let cnt = b.stream_count_eq(s, needle);
                let cnt_i = b.bitcast(Type::I64, cnt);
                acc = b.add(acc, cnt_i);
            }
            _ => {
                let s = b.stream_slice(StreamElem::U8, ptr_arg, slice_len);
                let needle = b.iconst(Type::U8, b'\n' as i64);
                let pos = b.stream_find_eq(s, needle);
                let pos_i = b.bitcast(Type::I64, pos);
                acc = b.add(acc, pos_i);
            }
        }
    }

    // Diamond or counted loop with LoopHint
    match rng.gen_range(3) {
        0 => {
            let zero = b.iconst(Type::I64, 0);
            let cond = b.icmp(IcmpOp::Sgt, n, zero);
            let b_then = b.create_block("then_blk");
            let b_else = b.create_block("else_blk");
            let b_join = b.create_block("join_blk");
            let joined = b.add_block_param(b_join, "joined", Type::I64);
            b.br_if(cond, b_then, vec![], b_else, vec![]);
            b.switch_to_block(b_then);
            let tval = b.add(acc, n);
            b.br(b_join, vec![tval]);
            b.switch_to_block(b_else);
            let eval = b.sub(acc, n);
            b.br(b_join, vec![eval]);
            b.switch_to_block(b_join);
            b.ret(joined);
        }
        1 => {
            let b_hdr = b.create_block("loop_hdr");
            let b_body = b.create_block("loop_body");
            let b_exit = b.create_block("loop_exit");
            let i_p = b.add_block_param(b_hdr, "i", Type::I64);
            let s_p = b.add_block_param(b_hdr, "s", Type::I64);
            let zero = b.iconst(Type::I64, 0);
            b.br(b_hdr, vec![zero, acc]);
            b.switch_to_block(b_hdr);
            let cond = b.icmp(IcmpOp::Slt, i_p, n);
            b.br_if(cond, b_body, vec![], b_exit, vec![]);
            b.switch_to_block(b_body);
            let one = b.iconst(Type::I64, 1);
            let i_next = b.add(i_p, one);
            let s_next = b.add(s_p, i_p);
            let hint = LoopHint {
                unroll: None,
                vectorize: Some(true),
                vectorize_width: Some(4),
                interleave_count: None,
                ..LoopHint::default()
            };
            b.set_loop_hint(hint);
            b.br(b_hdr, vec![i_next, s_next]);
            b.switch_to_block(b_exit);
            b.ret(s_p);
        }
        _ => {
            let b_c0 = b.create_block("c0");
            let b_c1 = b.create_block("c1");
            let b_def = b.create_block("def");
            let b_end = b.create_block("end");
            let res_p = b.add_block_param(b_end, "res", Type::I64);
            b.switch(n, b_def, vec![(0, b_c0), (1, b_c1)]);
            b.switch_to_block(b_c0);
            let ten = b.iconst(Type::I64, 10);
            let v0 = b.add(acc, ten);
            b.br(b_end, vec![v0]);
            b.switch_to_block(b_c1);
            let twenty = b.iconst(Type::I64, 20);
            let v1 = b.add(acc, twenty);
            b.br(b_end, vec![v1]);
            b.switch_to_block(b_def);
            b.br(b_end, vec![acc]);
            b.switch_to_block(b_end);
            b.ret(res_p);
        }
    }

    b.finish().unwrap();
    mb.finish()
}

#[test]
fn generated_valid_modules_opt_roundtrip_and_clang_accept() {
    let temp = TempDir::new("fuzz_gen").unwrap();
    for seed in 1..=64u64 {
        let module = gen_random_valid_module(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let label = format!("gen_seed_{seed}");
        // Run full clang acceptance on a representative batch so tests stay fast.
        let check_clang = seed <= 12;
        assert_module_roundtrip_and_opt(&label, &module, check_clang, &temp);
    }
}
