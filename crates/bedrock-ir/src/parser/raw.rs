use crate::ir::{
    AtomicRmwOp, BranchHint, DataLinkage, DebugTypeId, FastMathFlags, FcmpOp, FloatBinOp,
    FloatUnaryOp, FnAttrs, FnLinkage, HalfConvertOp, IcmpOp, IntBinOp, IntFlags, LoopHint,
    MemAttrs, MemOrder, OverflowOp, ParamAttr, SourceLoc, StreamElem, Type,
};

use super::TextLoc;

pub(super) enum RawDataInit {
    Bytes(Vec<u8>),
    Zero(u64),
    SymAddr {
        kind: RawRelocKind,
        name: String,
        addend: i64,
        line: usize,
        col: usize,
    },
}

pub(super) enum RawRelocKind {
    Data,
    Func,
    TailFunc,
    Extern,
}

pub(super) struct ParsedDataRaw {
    pub(super) name: String,
    pub(super) symbol: String,
    pub(super) linkage: DataLinkage,
    pub(super) writable: bool,
    pub(super) thread_local: bool,
    pub(super) unnamed_addr: bool,
    pub(super) align: u32,
    pub(super) items: Vec<RawDataInit>,
    pub(super) loc: TextLoc,
}

pub(super) struct RawDebugVar {
    pub(super) name: String,
    pub(super) value: String,
    pub(super) dbg_type: Option<DebugTypeId>,
    pub(super) arg_index: Option<u32>,
    pub(super) loc: Option<SourceLoc>,
    pub(super) line: usize,
    pub(super) col: usize,
}

pub(super) struct ParsedFuncRaw {
    pub(super) name: String,
    pub(super) linkage: FnLinkage,
    pub(super) is_tail: bool,
    pub(super) source_loc: Option<SourceLoc>,
    pub(super) params: Vec<(String, Type)>,
    pub(super) param_attrs: Vec<Option<ParamAttr>>,
    pub(super) rets: Vec<Type>,
    pub(super) attrs: FnAttrs,
    pub(super) debug_vars: Vec<RawDebugVar>,
    pub(super) blocks: Vec<RawBlock>,
    pub(super) loc: TextLoc,
}

pub(super) struct RawBlock {
    pub(super) name: String,
    pub(super) line: usize,
    pub(super) col: usize,
    pub(super) params: Vec<(String, Type)>,
    pub(super) insts: Vec<(RawInst, Option<SourceLoc>, TextLoc)>,
    pub(super) term: RawTerm,
    pub(super) term_loc: Option<SourceLoc>,
    pub(super) loop_hint: Option<LoopHint>,
    pub(super) branch_hint: Option<BranchHint>,
    pub(super) term_span: TextLoc,
}

pub(super) enum RawInst {
    IConst {
        dst: String,
        ty: Type,
        value: i128,
        line: usize,
        col: usize,
    },
    FConst {
        dst: String,
        ty: Type,
        bits: u64,
        line: usize,
        col: usize,
    },
    IntBin {
        dst: String,
        op: IntBinOp,
        lhs: String,
        rhs: String,
        flags: IntFlags,
        line: usize,
        col: usize,
    },
    IntOverflow {
        dsts: [String; 2],
        op: OverflowOp,
        lhs: String,
        rhs: String,
        line: usize,
        col: usize,
    },
    FloatUnary {
        dst: String,
        op: FloatUnaryOp,
        val: String,
        fmf: FastMathFlags,
        line: usize,
        col: usize,
    },
    FloatBin {
        dst: String,
        op: FloatBinOp,
        lhs: String,
        rhs: String,
        fmf: FastMathFlags,
        line: usize,
        col: usize,
    },
    Fma {
        dst: String,
        a: String,
        b: String,
        c: String,
        fmf: FastMathFlags,
        line: usize,
        col: usize,
    },
    Bf16Dot {
        dst: String,
        acc: String,
        a: String,
        b: String,
        line: usize,
        col: usize,
    },
    VReduceAdd {
        dst: String,
        val: String,
        fmf: FastMathFlags,
        line: usize,
        col: usize,
    },
    HalfConvert {
        dst: String,
        op: HalfConvertOp,
        val: String,
        line: usize,
        col: usize,
    },
    TrapIf {
        cond: String,
        message: String,
        loc: Option<SourceLoc>,
        line: usize,
        col: usize,
    },
    Assume {
        cond: String,
        line: usize,
        col: usize,
    },
    VScale {
        dst: String,
        ty: Type,
        line: usize,
        col: usize,
    },
    InlineAsm {
        dsts: Vec<String>,
        template: String,
        constraints: String,
        args: Vec<String>,
        ret_tys: Vec<Type>,
        side_effects: bool,
        align_stack: bool,
        intel_dialect: bool,
        line: usize,
        col: usize,
    },
    Icmp {
        dst: String,
        op: IcmpOp,
        lhs: String,
        rhs: String,
        line: usize,
        col: usize,
    },
    Fcmp {
        dst: String,
        op: FcmpOp,
        lhs: String,
        rhs: String,
        fmf: FastMathFlags,
        line: usize,
        col: usize,
    },
    Select {
        dst: String,
        cond: String,
        then_val: String,
        else_val: String,
        line: usize,
        col: usize,
    },
    Zext {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    Sext {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    Trunc {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    IntToFloat {
        dst: String,
        ty: Type,
        val: String,
        signed: bool,
        line: usize,
        col: usize,
    },
    FloatToInt {
        dst: String,
        ty: Type,
        val: String,
        signed: bool,
        line: usize,
        col: usize,
    },
    FpExt {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    FpTrunc {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    Bitcast {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    PtrToInt {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    IntToPtr {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    Bswap {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    VSplat {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    VBitmask {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    VExtract {
        dst: String,
        vec: String,
        lane: u32,
        line: usize,
        col: usize,
    },
    VInsert {
        dst: String,
        vec: String,
        val: String,
        lane: u32,
        line: usize,
        col: usize,
    },
    VShuffle {
        dst: String,
        a: String,
        b: String,
        lanes: Vec<u32>,
        line: usize,
        col: usize,
    },
    VSelect {
        dst: String,
        mask: String,
        then_val: String,
        else_val: String,
        line: usize,
        col: usize,
    },
    Popcnt {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    Ctz {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    Clz {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    StackAlloc {
        dst: String,
        size: u32,
        align: u32,
        line: usize,
        col: usize,
    },
    DataAddr {
        dst: String,
        data: String,
        line: usize,
        col: usize,
    },
    FuncAddr {
        dst: String,
        func: String,
        line: usize,
        col: usize,
    },
    TailFuncAddr {
        dst: String,
        func: String,
        line: usize,
        col: usize,
    },
    PtrAdd {
        dst: String,
        base: String,
        offset: String,
        inbounds: bool,
        line: usize,
        col: usize,
    },
    Load {
        dst: String,
        ty: Type,
        addr: String,
        attrs: MemAttrs,
        line: usize,
        col: usize,
    },
    Store {
        ty: Type,
        addr: String,
        val: String,
        attrs: MemAttrs,
        line: usize,
        col: usize,
    },
    Memcpy {
        dst: String,
        src: String,
        len: String,
        line: usize,
        col: usize,
    },
    Memmove {
        dst: String,
        src: String,
        len: String,
        line: usize,
        col: usize,
    },
    Memset {
        dst: String,
        val: String,
        len: String,
        line: usize,
        col: usize,
    },
    Memcmp {
        dst: String,
        lhs: String,
        rhs: String,
        len: String,
        line: usize,
        col: usize,
    },
    Memeq {
        dst: String,
        lhs: String,
        rhs: String,
        len: String,
        line: usize,
        col: usize,
    },
    AtomicLoad {
        dst: String,
        ty: Type,
        addr: String,
        order: MemOrder,
        line: usize,
        col: usize,
    },
    AtomicStore {
        ty: Type,
        addr: String,
        val: String,
        order: MemOrder,
        line: usize,
        col: usize,
    },
    AtomicRmw {
        dst: String,
        op: AtomicRmwOp,
        addr: String,
        val: String,
        order: MemOrder,
        line: usize,
        col: usize,
    },
    AtomicCmpxchg {
        dsts: [String; 2],
        addr: String,
        expected: String,
        desired: String,
        success: MemOrder,
        failure: MemOrder,
        line: usize,
        col: usize,
    },
    Fence {
        order: MemOrder,
    },
    Call {
        dsts: Vec<String>,
        callee: String,
        args: Vec<String>,
        arg_attrs: Vec<Option<ParamAttr>>,
        line: usize,
        col: usize,
    },
    CallIndirect {
        dsts: Vec<String>,
        callee_ptr: String,
        args: Vec<String>,
        param_tys: Vec<Type>,
        param_attrs: Vec<Option<ParamAttr>>,
        ret_tys: Vec<Type>,
        line: usize,
        col: usize,
    },
    SoaAlloc {
        dst: String,
        schema: String,
        count: String,
        allocator: Option<String>,
        line: usize,
        col: usize,
    },
    SoaFree {
        table: String,
        deallocator: Option<String>,
        line: usize,
        col: usize,
    },
    SoaLoad {
        dst: String,
        schema_field: String,
        table: String,
        index: String,
        line: usize,
        col: usize,
    },
    SoaStore {
        schema_field: String,
        table: String,
        index: String,
        val: String,
        line: usize,
        col: usize,
    },
    StreamSlice {
        dst: String,
        elem: StreamElem,
        base: String,
        len: String,
        alias_region: Option<u32>,
        align: Option<u32>,
        line: usize,
        col: usize,
    },
    StreamSoa {
        dst: String,
        schema_field: String,
        table: String,
        len: String,
        line: usize,
        col: usize,
    },
    StreamRange {
        dst: String,
        start: String,
        end: String,
        line: usize,
        col: usize,
    },
    StreamMap {
        dst: String,
        stream: String,
        func: String,
        env: Vec<String>,
        line: usize,
        col: usize,
    },
    StreamFilter {
        dst: String,
        stream: String,
        pred: String,
        env: Vec<String>,
        line: usize,
        col: usize,
    },
    StreamReduce {
        dst: String,
        stream: String,
        init: String,
        func: String,
        env: Vec<String>,
        line: usize,
        col: usize,
    },
    StreamCountEq {
        dst: String,
        stream: String,
        needle: String,
        line: usize,
        col: usize,
    },
    StreamFindEq {
        dst: String,
        stream: String,
        needle: String,
        line: usize,
        col: usize,
    },
    StreamFindAny {
        dst: String,
        stream: String,
        needles: Vec<String>,
        line: usize,
        col: usize,
    },
    RegionEnter {
        dst: String,
        allocator: Option<String>,
        deallocator: Option<String>,
        line: usize,
        col: usize,
    },
    RegionAlloc {
        dst: String,
        region: String,
        size: String,
        align: u32,
        line: usize,
        col: usize,
    },
    RegionExit {
        region: String,
        line: usize,
        col: usize,
    },
}

pub(super) struct RawTarget {
    pub(super) block: String,
    pub(super) args: Vec<String>,
    pub(super) line: usize,
    pub(super) col: usize,
}

pub(super) enum RawTerm {
    Br(RawTarget),
    BrIf {
        cond: String,
        then_target: RawTarget,
        else_target: RawTarget,
        line: usize,
        col: usize,
    },
    Switch {
        scrutinee: String,
        default: RawTarget,
        cases: Vec<(i64, RawTarget)>,
        line: usize,
        col: usize,
    },
    Ret {
        vals: Vec<String>,
        line: usize,
        col: usize,
    },
    TailCall {
        callee: String,
        args: Vec<String>,
        line: usize,
        col: usize,
    },
    TailCallIndirect {
        callee_ptr: String,
        args: Vec<String>,
        param_tys: Vec<Type>,
        ret_tys: Vec<Type>,
        line: usize,
        col: usize,
    },
    Trap {
        message: String,
        loc: Option<SourceLoc>,
    },
    Unreachable,
    /// Synthetic terminator injected after syntax error recovery so downstream checks do not
    /// emit bogus "unterminated block" cascades.
    Recovered,
}

impl RawInst {
    pub(super) fn dst_names(&self) -> Vec<&str> {
        match self {
            RawInst::IConst { dst, .. }
            | RawInst::FConst { dst, .. }
            | RawInst::IntBin { dst, .. }
            | RawInst::FloatUnary { dst, .. }
            | RawInst::FloatBin { dst, .. }
            | RawInst::Fma { dst, .. }
            | RawInst::Bf16Dot { dst, .. }
            | RawInst::VReduceAdd { dst, .. }
            | RawInst::HalfConvert { dst, .. }
            | RawInst::Icmp { dst, .. }
            | RawInst::Fcmp { dst, .. }
            | RawInst::Select { dst, .. }
            | RawInst::Zext { dst, .. }
            | RawInst::Sext { dst, .. }
            | RawInst::Trunc { dst, .. }
            | RawInst::IntToFloat { dst, .. }
            | RawInst::FloatToInt { dst, .. }
            | RawInst::FpExt { dst, .. }
            | RawInst::FpTrunc { dst, .. }
            | RawInst::Bitcast { dst, .. }
            | RawInst::PtrToInt { dst, .. }
            | RawInst::IntToPtr { dst, .. }
            | RawInst::Bswap { dst, .. }
            | RawInst::VSplat { dst, .. }
            | RawInst::VBitmask { dst, .. }
            | RawInst::VExtract { dst, .. }
            | RawInst::VInsert { dst, .. }
            | RawInst::VShuffle { dst, .. }
            | RawInst::VSelect { dst, .. }
            | RawInst::Popcnt { dst, .. }
            | RawInst::Ctz { dst, .. }
            | RawInst::Clz { dst, .. }
            | RawInst::StackAlloc { dst, .. }
            | RawInst::DataAddr { dst, .. }
            | RawInst::FuncAddr { dst, .. }
            | RawInst::TailFuncAddr { dst, .. }
            | RawInst::PtrAdd { dst, .. }
            | RawInst::Load { dst, .. }
            | RawInst::AtomicLoad { dst, .. }
            | RawInst::AtomicRmw { dst, .. }
            | RawInst::SoaAlloc { dst, .. }
            | RawInst::SoaLoad { dst, .. }
            | RawInst::StreamSlice { dst, .. }
            | RawInst::StreamSoa { dst, .. }
            | RawInst::StreamRange { dst, .. }
            | RawInst::StreamMap { dst, .. }
            | RawInst::StreamFilter { dst, .. }
            | RawInst::StreamReduce { dst, .. }
            | RawInst::Memcmp { dst, .. }
            | RawInst::Memeq { dst, .. }
            | RawInst::StreamCountEq { dst, .. }
            | RawInst::StreamFindEq { dst, .. }
            | RawInst::StreamFindAny { dst, .. }
            | RawInst::RegionEnter { dst, .. }
            | RawInst::RegionAlloc { dst, .. }
            | RawInst::VScale { dst, .. } => vec![dst.as_str()],
            RawInst::IntOverflow { dsts, .. } | RawInst::AtomicCmpxchg { dsts, .. } => {
                vec![dsts[0].as_str(), dsts[1].as_str()]
            }
            RawInst::Call { dsts, .. }
            | RawInst::CallIndirect { dsts, .. }
            | RawInst::InlineAsm { dsts, .. } => dsts.iter().map(String::as_str).collect(),
            RawInst::TrapIf { .. }
            | RawInst::Assume { .. }
            | RawInst::Store { .. }
            | RawInst::Memcpy { .. }
            | RawInst::Memmove { .. }
            | RawInst::Memset { .. }
            | RawInst::AtomicStore { .. }
            | RawInst::Fence { .. }
            | RawInst::SoaFree { .. }
            | RawInst::SoaStore { .. }
            | RawInst::RegionExit { .. } => Vec::new(),
        }
    }
}
