use std::collections::{HashMap, HashSet};

use crate::ir::{
    AtomicRmwOp, Block, BlockId, BranchHint, BranchTarget, Callee, DataDecl, DataId, DataInit,
    DataLinkage, DebugField, DebugTypeDecl, DebugTypeId, DebugTypeKind, DebugTypeRef, DebugVar,
    ExternFn, ExternId, FastMathFlags, FcmpOp, FloatBinOp, FloatUnaryOp, FnAttrs, FnLinkage,
    FuncId, Function, HalfConvertOp, IcmpOp, Inst, IntBinOp, IntFlags, LoopHint, MemAttrs,
    MemOrder, Module, OverflowOp, ParamAttr, SoaField, SoaId, SoaSchema, SourceLoc, StreamElem,
    TbaaTypeDecl, TbaaTypeId, Term, Type, ValueId,
};
use crate::ssa::{SsaBuilder, SsaError, VarId};

/// Ergonomic Rust API for language frontends targeting Bedrock IR directly.
pub struct ModuleBuilder {
    module: Module,
    interned_data: HashMap<Vec<u8>, DataId>,
    data_names: HashSet<String>,
    intern_seq: u32,
}

impl ModuleBuilder {
    pub fn new() -> Self {
        Self {
            module: Module::new(),
            interned_data: HashMap::new(),
            data_names: HashSet::new(),
            intern_seq: 0,
        }
    }

    pub fn declare_data(
        &mut self,
        name: impl Into<String>,
        bytes: Vec<u8>,
        writable: bool,
    ) -> DataId {
        let name = name.into();
        self.data_names.insert(name.clone());
        let id = DataId(self.module.data.len() as u32);
        self.module
            .data
            .push(DataDecl::local_bytes(name, bytes, writable));
        id
    }

    pub fn declare_data_items(
        &mut self,
        name: impl Into<String>,
        linkage: DataLinkage,
        writable: bool,
        align: u32,
        items: Vec<DataInit>,
    ) -> DataId {
        let name = name.into();
        self.data_names.insert(name.clone());
        let symbol = DataDecl::default_symbol(&name, linkage);
        let id = DataId(self.module.data.len() as u32);
        self.module.data.push(DataDecl {
            name,
            symbol,
            linkage,
            writable,
            thread_local: false,
            unnamed_addr: false,
            align,
            items,
        });
        id
    }

    pub fn declare_tls_data(
        &mut self,
        name: impl Into<String>,
        linkage: DataLinkage,
        writable: bool,
        align: u32,
        items: Vec<DataInit>,
    ) -> DataId {
        let name = name.into();
        self.data_names.insert(name.clone());
        let symbol = DataDecl::default_symbol(&name, linkage);
        let id = DataId(self.module.data.len() as u32);
        self.module.data.push(DataDecl {
            name,
            symbol,
            linkage,
            writable,
            thread_local: true,
            unnamed_addr: false,
            align,
            items,
        });
        id
    }

    pub fn declare_extern_data(
        &mut self,
        name: impl Into<String>,
        symbol: impl Into<String>,
        writable: bool,
    ) -> DataId {
        let name = name.into();
        self.data_names.insert(name.clone());
        let id = DataId(self.module.data.len() as u32);
        self.module.data.push(DataDecl {
            name,
            symbol: symbol.into(),
            linkage: DataLinkage::Extern,
            writable,
            thread_local: false,
            unnamed_addr: false,
            align: 1,
            items: Vec::new(),
        });
        id
    }

    pub fn declare_extern_tls_data(
        &mut self,
        name: impl Into<String>,
        symbol: impl Into<String>,
        writable: bool,
    ) -> DataId {
        let name = name.into();
        self.data_names.insert(name.clone());
        let id = DataId(self.module.data.len() as u32);
        self.module.data.push(DataDecl {
            name,
            symbol: symbol.into(),
            linkage: DataLinkage::Extern,
            writable,
            thread_local: true,
            unnamed_addr: false,
            align: 1,
            items: Vec::new(),
        });
        id
    }

    /// Interns an immutable byte blob, deduplicating identical byte sequences across the module.
    pub fn intern_bytes(&mut self, prefix: &str, bytes: &[u8]) -> DataId {
        if let Some(&id) = self.interned_data.get(bytes) {
            return id;
        }
        let name = loop {
            let candidate = format!("{prefix}_{}", self.intern_seq);
            self.intern_seq += 1;
            if !self.data_names.contains(&candidate) {
                break candidate;
            }
        };
        let owned = bytes.to_vec();
        let id = self.declare_data(name, owned.clone(), false);
        self.module.data[id.0 as usize].unnamed_addr = true;
        self.interned_data.insert(owned, id);
        id
    }

    /// Marks a read-only non-TLS data declaration as `unnamed_addr` for linker string/constant merging.
    pub fn set_data_unnamed_addr(&mut self, id: DataId, unnamed_addr: bool) {
        self.module.data[id.0 as usize].unnamed_addr = unnamed_addr;
    }

    /// Interns a NUL-terminated UTF-8 C string, deduplicating identical strings across the module.
    pub fn intern_cstr(&mut self, prefix: &str, s: &str) -> DataId {
        let mut bytes = Vec::with_capacity(s.len() + 1);
        bytes.extend_from_slice(s.as_bytes());
        bytes.push(0);
        self.intern_bytes(prefix, &bytes)
    }

    pub fn find_func(&self, name: &str) -> Option<FuncId> {
        self.module.find_func(name)
    }

    pub fn find_extern(&self, name: &str) -> Option<ExternId> {
        self.module.find_extern(name)
    }

    pub fn find_data(&self, name: &str) -> Option<DataId> {
        self.module.find_data(name)
    }

    pub fn find_debug_type(&self, name: &str) -> Option<DebugTypeId> {
        self.module.find_debug_type(name)
    }

    pub fn find_tbaa_type(&self, name: &str) -> Option<TbaaTypeId> {
        self.module.find_tbaa_type(name)
    }

    /// Declares a module-level TBAA type node (`tbaa @name` or `tbaa @name : @parent`).
    pub fn declare_tbaa_type(
        &mut self,
        name: impl Into<String>,
        parent: Option<TbaaTypeId>,
    ) -> TbaaTypeId {
        let id = TbaaTypeId(self.module.tbaa_types.len() as u32);
        self.module.tbaa_types.push(TbaaTypeDecl {
            name: name.into(),
            parent,
        });
        id
    }

    /// Sets LLVM optimization attributes (`pure`, `readonly`, `willreturn`, `speculatable`, `noundef`, `noinline`, `cold`) on an `extern fn`.
    pub fn set_extern_attrs(&mut self, id: ExternId, attrs: FnAttrs) {
        if let Some(ext) = self.module.externs.get_mut(id.0 as usize) {
            ext.attrs = attrs;
        }
    }

    /// Configures a module-level custom trap/panic handler (`trap_handler @sym`) invoked by `trap` and `trap_if`.
    ///
    /// The target function or `extern fn` must use the standard C ABI with signature
    /// `(ptr /*msg*/, u64 /*msg_len*/, ptr /*file*/, u64 /*file_len*/, u32 /*line*/, u32 /*col*/) -> void`.
    pub fn set_trap_handler(&mut self, handler: impl Into<Callee>) {
        self.module.trap_handler = Some(handler.into());
    }

    /// Returns the configured module-level custom trap/panic handler, if any.
    pub fn trap_handler(&self) -> Option<Callee> {
        self.module.trap_handler
    }

    /// Declares a module-level composite/derived DWARF debug type (`struct`, `union`, `array`, or `pointer`).
    pub fn declare_debug_type(
        &mut self,
        name: impl Into<String>,
        kind: DebugTypeKind,
    ) -> DebugTypeId {
        let id = DebugTypeId(self.module.debug_types.len() as u32);
        self.module.debug_types.push(DebugTypeDecl {
            name: name.into(),
            kind,
        });
        id
    }

    /// Declares a composite DWARF `struct` debug type with named fields and byte offsets.
    pub fn declare_debug_struct(
        &mut self,
        name: impl Into<String>,
        size_bytes: u32,
        align_bytes: u32,
        fields: Vec<DebugField>,
    ) -> DebugTypeId {
        self.declare_debug_type(
            name,
            DebugTypeKind::Struct {
                size_bytes,
                align_bytes,
                fields,
            },
        )
    }

    /// Declares a composite DWARF `union` debug type with named fields and byte offsets.
    pub fn declare_debug_union(
        &mut self,
        name: impl Into<String>,
        size_bytes: u32,
        align_bytes: u32,
        fields: Vec<DebugField>,
    ) -> DebugTypeId {
        self.declare_debug_type(
            name,
            DebugTypeKind::Union {
                size_bytes,
                align_bytes,
                fields,
            },
        )
    }

    /// Declares a composite DWARF `array` debug type (`elem[count]`).
    pub fn declare_debug_array(
        &mut self,
        name: impl Into<String>,
        elem: DebugTypeRef,
        count: u32,
        size_bytes: u32,
        align_bytes: u32,
    ) -> DebugTypeId {
        self.declare_debug_type(
            name,
            DebugTypeKind::Array {
                elem,
                count,
                size_bytes,
                align_bytes,
            },
        )
    }

    /// Declares a derived DWARF pointer debug type (`pointee*`).
    pub fn declare_debug_pointer(
        &mut self,
        name: impl Into<String>,
        pointee: DebugTypeRef,
    ) -> DebugTypeId {
        self.declare_debug_type(name, DebugTypeKind::Pointer { pointee })
    }

    pub fn declare_soa(&mut self, name: impl Into<String>, fields: Vec<(String, Type)>) -> SoaId {
        let id = SoaId(self.module.soas.len() as u32);
        self.module.soas.push(SoaSchema {
            name: name.into(),
            fields: fields
                .into_iter()
                .map(|(fname, ty)| SoaField { name: fname, ty })
                .collect(),
        });
        id
    }

    pub fn declare_extern(
        &mut self,
        name: impl Into<String>,
        params: Vec<Type>,
        ret: Type,
    ) -> ExternId {
        let name = name.into();
        let symbol = Module::default_extern_symbol(&name);
        let rets = if ret == Type::Void { vec![] } else { vec![ret] };
        let id = ExternId(self.module.externs.len() as u32);
        self.module.externs.push(ExternFn {
            name,
            symbol,
            params,
            param_attrs: Vec::new(),
            variadic: false,
            rets,
            attrs: FnAttrs::default(),
        });
        id
    }

    pub fn declare_extern_symbol(
        &mut self,
        name: impl Into<String>,
        symbol: impl Into<String>,
        params: Vec<Type>,
        rets: Vec<Type>,
    ) -> ExternId {
        let id = ExternId(self.module.externs.len() as u32);
        self.module.externs.push(ExternFn {
            name: name.into(),
            symbol: symbol.into(),
            params,
            param_attrs: Vec::new(),
            variadic: false,
            rets,
            attrs: FnAttrs::default(),
        });
        id
    }

    pub fn declare_extern_full(
        &mut self,
        name: impl Into<String>,
        symbol: impl Into<String>,
        params: Vec<Type>,
        param_attrs: Vec<Option<ParamAttr>>,
        variadic: bool,
        rets: Vec<Type>,
    ) -> ExternId {
        let id = ExternId(self.module.externs.len() as u32);
        self.module.externs.push(ExternFn {
            name: name.into(),
            symbol: symbol.into(),
            params,
            param_attrs,
            variadic,
            rets,
            attrs: FnAttrs::default(),
        });
        id
    }

    pub fn ensure_extern(&mut self, name: &str, params: Vec<Type>, ret: Type) -> ExternId {
        self.module.ensure_extern(name, params, ret)
    }

    /// Pre-declares a defined function with a single return type (or `Type::Void`) and returns its
    /// [`FuncId`] for two-pass lowering (forward calls / mutual recursion). Populate its body
    /// later with [`Self::ir_builder`].
    pub fn declare_func(&mut self, name: impl Into<String>, ret: Type) -> FuncId {
        self.begin_function(name, ret).0
    }

    /// Pre-declares a defined function with multiple return types and returns its [`FuncId`] for
    /// two-pass lowering. Populate its body later with [`Self::ir_builder`].
    pub fn declare_func_multi(&mut self, name: impl Into<String>, rets: Vec<Type>) -> FuncId {
        self.begin_function_multi(name, rets).0
    }

    pub fn begin_function(&mut self, name: impl Into<String>, ret: Type) -> (FuncId, FnBuilder) {
        let rets = if ret == Type::Void { vec![] } else { vec![ret] };
        self.begin_function_multi(name, rets)
    }

    pub fn begin_function_multi(
        &mut self,
        name: impl Into<String>,
        rets: Vec<Type>,
    ) -> (FuncId, FnBuilder) {
        let id = FuncId(self.module.functions.len() as u32);
        let func = Function::new_multi(name, rets);
        self.module.functions.push(func);
        (id, FnBuilder { func_id: id })
    }

    /// Creates a function and returns a stateful [`IrBuilder`] cursor bound to it.
    pub fn begin_ir_builder(&mut self, name: impl Into<String>, ret: Type) -> IrBuilder<'_> {
        let (func_id, _) = self.begin_function(name, ret);
        IrBuilder::new(self, func_id)
    }

    /// Creates a multi-return function and returns a stateful [`IrBuilder`] cursor bound to it.
    pub fn begin_ir_builder_multi(
        &mut self,
        name: impl Into<String>,
        rets: Vec<Type>,
    ) -> IrBuilder<'_> {
        let (func_id, _) = self.begin_function_multi(name, rets);
        IrBuilder::new(self, func_id)
    }

    /// Opens a stateful [`IrBuilder`] cursor on an existing function in this module.
    pub fn ir_builder(&mut self, func_id: FuncId) -> IrBuilder<'_> {
        IrBuilder::new(self, func_id)
    }

    pub fn func(&self, id: FuncId) -> &Function {
        &self.module.functions[id.0 as usize]
    }

    pub fn func_mut(&mut self, id: FuncId) -> &mut Function {
        &mut self.module.functions[id.0 as usize]
    }

    pub fn module(&self) -> &Module {
        &self.module
    }

    pub fn finish(self) -> Module {
        self.module
    }
}

impl Default for ModuleBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Handle for constructing a single function inside a `ModuleBuilder`.
#[derive(Copy, Clone, Debug)]
pub struct FnBuilder {
    pub func_id: FuncId,
}

impl FnBuilder {
    pub fn set_tail(&self, mb: &mut ModuleBuilder, is_tail: bool) {
        mb.func_mut(self.func_id).is_tail = is_tail;
    }

    pub fn set_linkage(&self, mb: &mut ModuleBuilder, linkage: FnLinkage) {
        mb.func_mut(self.func_id).linkage = linkage;
    }

    pub fn set_source_loc(&self, mb: &mut ModuleBuilder, loc: Option<SourceLoc>) {
        mb.func_mut(self.func_id).source_loc = loc;
    }

    pub fn set_inst_loc(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        inst_idx: usize,
        loc: SourceLoc,
    ) {
        mb.func_mut(self.func_id).set_inst_loc(block, inst_idx, loc);
    }

    pub fn set_term_loc(&self, mb: &mut ModuleBuilder, block: BlockId, loc: SourceLoc) {
        mb.func_mut(self.func_id).set_term_loc(block, loc);
    }

    pub fn name_value(
        &self,
        mb: &mut ModuleBuilder,
        val: ValueId,
        name: impl Into<String>,
    ) -> ValueId {
        mb.func_mut(self.func_id).set_value_name(val, name);
        val
    }

    pub fn is_terminated(&self, mb: &ModuleBuilder, block: BlockId) -> bool {
        mb.func(self.func_id).blocks[block.0 as usize]
            .term
            .is_terminated()
    }

    /// Attaches a `SourceLoc` to the most recently appended instruction in `block`.
    pub fn set_last_inst_loc(&self, mb: &mut ModuleBuilder, block: BlockId, loc: SourceLoc) {
        let f = mb.func_mut(self.func_id);
        if let Some(last_idx) = f.blocks[block.0 as usize].insts.len().checked_sub(1) {
            f.set_inst_loc(block, last_idx, loc);
        }
    }

    /// Records a local variable or parameter debug binding for DWARF emission.
    pub fn add_debug_var(
        &self,
        mb: &mut ModuleBuilder,
        name: impl Into<String>,
        value: ValueId,
        arg_index: Option<u32>,
        loc: Option<SourceLoc>,
    ) {
        self.add_debug_var_typed(mb, name, value, arg_index, loc, None);
    }

    /// Records a local variable or parameter debug binding with an optional composite DWARF debug type.
    pub fn add_debug_var_typed(
        &self,
        mb: &mut ModuleBuilder,
        name: impl Into<String>,
        value: ValueId,
        arg_index: Option<u32>,
        loc: Option<SourceLoc>,
        dbg_type: Option<DebugTypeId>,
    ) {
        mb.func_mut(self.func_id).add_debug_var(DebugVar {
            name: name.into(),
            value,
            arg_index,
            loc,
            dbg_type,
        });
    }

    pub fn add_param(&self, mb: &mut ModuleBuilder, name: impl Into<String>, ty: Type) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let v = f.alloc_value(ty, Some(name.into()));
        f.params.push(v);
        if !f.param_attrs.is_empty() {
            f.param_attrs.push(None);
        }
        v
    }

    pub fn add_param_with_attr(
        &self,
        mb: &mut ModuleBuilder,
        name: impl Into<String>,
        ty: Type,
        attr: Option<ParamAttr>,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let v = f.alloc_value(ty, Some(name.into()));
        if attr.is_some() && f.param_attrs.len() < f.params.len() {
            f.param_attrs.resize(f.params.len(), None);
        }
        f.params.push(v);
        if !f.param_attrs.is_empty() || attr.is_some() {
            f.param_attrs.push(attr);
        }
        v
    }

    pub fn create_block(&self, mb: &mut ModuleBuilder, name: impl Into<String>) -> BlockId {
        let f = mb.func_mut(self.func_id);
        let id = BlockId(f.blocks.len() as u32);
        f.blocks.push(Block::new(name));
        id
    }

    pub fn add_block_param(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        name: impl Into<String>,
        ty: Type,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let v = f.alloc_value(ty, Some(name.into()));
        f.blocks[block.0 as usize].params.push(v);
        v
    }

    pub fn iconst(&self, mb: &mut ModuleBuilder, block: BlockId, ty: Type, value: i64) -> ValueId {
        self.iconst128(mb, block, ty, value as i128)
    }

    pub fn iconst128(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        value: i128,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::IConst { dst, ty, value });
        dst
    }

    pub fn fconst(&self, mb: &mut ModuleBuilder, block: BlockId, ty: Type, value: f64) -> ValueId {
        let bits = match ty {
            Type::F32 => (value as f32).to_bits() as u64,
            _ => value.to_bits(),
        };
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::FConst { dst, ty, bits });
        dst
    }

    pub fn int_bin(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: IntBinOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> ValueId {
        self.int_bin_with_flags(mb, block, op, lhs, rhs, IntFlags::NONE)
    }

    pub fn int_bin_with_flags(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: IntBinOp,
        lhs: ValueId,
        rhs: ValueId,
        flags: IntFlags,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(lhs).expect("lhs value must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize].insts.push(Inst::IntBin {
            dst,
            op,
            lhs,
            rhs,
            flags,
        });
        dst
    }

    pub fn float_bin(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: FloatBinOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> ValueId {
        self.float_bin_fast(mb, block, op, lhs, rhs, false)
    }

    pub fn float_bin_fast(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: FloatBinOp,
        lhs: ValueId,
        rhs: ValueId,
        fast: bool,
    ) -> ValueId {
        self.float_bin_fmf(mb, block, op, lhs, rhs, FastMathFlags::from_fast(fast))
    }

    pub fn float_bin_fmf(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: FloatBinOp,
        lhs: ValueId,
        rhs: ValueId,
        fmf: FastMathFlags,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(lhs).expect("lhs value must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize].insts.push(Inst::FloatBin {
            dst,
            op,
            lhs,
            rhs,
            fmf,
        });
        dst
    }

    pub fn fma(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        fast: bool,
    ) -> ValueId {
        self.fma_fmf(mb, block, a, b, c, FastMathFlags::from_fast(fast))
    }

    pub fn fma_fmf(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        fmf: FastMathFlags,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(a).expect("a value must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Fma { dst, a, b, c, fmf });
        dst
    }

    pub fn bf16_dot(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        acc: ValueId,
        a: ValueId,
        b: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(acc).expect("acc value must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Bf16Dot { dst, acc, a, b });
        dst
    }

    pub fn vreduce_add(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        val: ValueId,
        fast: bool,
    ) -> ValueId {
        self.vreduce_add_fmf(mb, block, val, FastMathFlags::from_fast(fast))
    }

    pub fn vreduce_add_fmf(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        val: ValueId,
        fmf: FastMathFlags,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let elem = f
            .value_type(val)
            .and_then(Type::vec_elem)
            .unwrap_or(Type::F32);
        let dst = f.alloc_value(elem, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::VReduceAdd { dst, val, fmf });
        dst
    }

    pub fn half_convert(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: HalfConvertOp,
        val: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let vty = f.value_type(val).unwrap();
        let out_ty = match (op, vty) {
            (HalfConvertOp::Bf16ToF32, Type::V16U8 | Type::V8U16) => Type::V8F32,
            (HalfConvertOp::Bf16ToF32, Type::V32U8) => Type::V16F32,
            (HalfConvertOp::F32ToBf16, Type::V8F32) => Type::V8U16,
            (HalfConvertOp::F32ToBf16, Type::V16F32) => Type::V32U8,
            (HalfConvertOp::F16ToF32 | HalfConvertOp::Bf16ToF32, _) => Type::F32,
            (HalfConvertOp::F32ToF16 | HalfConvertOp::F32ToBf16, _) => Type::U16,
        };
        let dst = f.alloc_value(out_ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::HalfConvert { dst, op, val });
        dst
    }

    pub fn trap_if(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        cond: ValueId,
        message: impl Into<String>,
        loc: Option<SourceLoc>,
    ) {
        mb.func_mut(self.func_id).blocks[block.0 as usize].push_inst(
            Inst::TrapIf {
                cond,
                message: message.into(),
                loc: loc.clone(),
            },
            loc,
        );
    }

    pub fn assume(&self, mb: &mut ModuleBuilder, block: BlockId, cond: ValueId) {
        mb.func_mut(self.func_id).blocks[block.0 as usize]
            .insts
            .push(Inst::Assume { cond });
    }

    pub fn vscale(&self, mb: &mut ModuleBuilder, block: BlockId, ty: Type) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::VScale { dst, ty });
        dst
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inline_asm(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        template: impl Into<String>,
        constraints: impl Into<String>,
        args: Vec<ValueId>,
        ret_tys: Vec<Type>,
        side_effects: bool,
        align_stack: bool,
        intel_dialect: bool,
    ) -> Vec<ValueId> {
        let f = mb.func_mut(self.func_id);
        let dsts: Vec<ValueId> = ret_tys.iter().map(|&ty| f.alloc_value(ty, None)).collect();
        f.blocks[block.0 as usize].insts.push(Inst::InlineAsm {
            dsts: dsts.clone(),
            template: template.into(),
            constraints: constraints.into(),
            args,
            ret_tys,
            side_effects,
            align_stack,
            intel_dialect,
        });
        dsts
    }

    pub fn set_attrs(&self, mb: &mut ModuleBuilder, attrs: FnAttrs) {
        mb.func_mut(self.func_id).attrs = attrs;
    }

    pub fn set_loop_hint(&self, mb: &mut ModuleBuilder, block: BlockId, hint: Option<LoopHint>) {
        mb.func_mut(self.func_id).blocks[block.0 as usize].loop_hint = hint;
    }

    /// Attaches a `[likely]` / `[unlikely]` branch-weight hint to `block`'s `br_if` terminator.
    pub fn set_branch_hint(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        hint: Option<BranchHint>,
    ) {
        mb.func_mut(self.func_id).blocks[block.0 as usize].branch_hint = hint;
    }

    pub fn icmp(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: IcmpOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let lty = f.value_type(lhs).expect("lhs value must exist");
        let res_ty = if lty.is_vec() { lty } else { Type::Bool };
        let dst = f.alloc_value(res_ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Icmp { dst, op, lhs, rhs });
        dst
    }

    pub fn fcmp(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: FcmpOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> ValueId {
        self.fcmp_fmf(mb, block, op, lhs, rhs, FastMathFlags::NONE)
    }

    pub fn fcmp_fmf(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: FcmpOp,
        lhs: ValueId,
        rhs: ValueId,
        fmf: FastMathFlags,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let lty = f.value_type(lhs).expect("lhs value must exist");
        let res_ty = lty.float_vec_mask().unwrap_or(Type::Bool);
        let dst = f.alloc_value(res_ty, None);
        f.blocks[block.0 as usize].insts.push(Inst::Fcmp {
            dst,
            op,
            lhs,
            rhs,
            fmf,
        });
        dst
    }

    pub fn select(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        cond: ValueId,
        then_val: ValueId,
        else_val: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(then_val).expect("then_val must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize].insts.push(Inst::Select {
            dst,
            cond,
            then_val,
            else_val,
        });
        dst
    }

    pub fn zext(&self, mb: &mut ModuleBuilder, block: BlockId, ty: Type, val: ValueId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Zext { dst, ty, val });
        dst
    }

    pub fn sext(&self, mb: &mut ModuleBuilder, block: BlockId, ty: Type, val: ValueId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Sext { dst, ty, val });
        dst
    }

    pub fn trunc(&self, mb: &mut ModuleBuilder, block: BlockId, ty: Type, val: ValueId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Trunc { dst, ty, val });
        dst
    }

    pub fn int_to_float(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        val: ValueId,
        signed: bool,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize].insts.push(Inst::IntToFloat {
            dst,
            ty,
            val,
            signed,
        });
        dst
    }

    pub fn float_to_int(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        val: ValueId,
        signed: bool,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize].push_inst(
            Inst::FloatToInt {
                dst,
                ty,
                val,
                signed,
            },
            None,
        );
        dst
    }

    pub fn fpext(&self, mb: &mut ModuleBuilder, block: BlockId, ty: Type, val: ValueId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize].push_inst(Inst::FpExt { dst, ty, val }, None);
        dst
    }

    pub fn fptrunc(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        val: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize].push_inst(Inst::FpTrunc { dst, ty, val }, None);
        dst
    }

    pub fn int_overflow(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: OverflowOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> (ValueId, ValueId) {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(lhs).expect("lhs must exist");
        let res = f.alloc_value(ty, None);
        let ovf = f.alloc_value(Type::Bool, None);
        f.blocks[block.0 as usize].insts.push(Inst::IntOverflow {
            dsts: [res, ovf],
            op,
            lhs,
            rhs,
        });
        (res, ovf)
    }

    pub fn float_unary(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: FloatUnaryOp,
        val: ValueId,
    ) -> ValueId {
        self.float_unary_fmf(mb, block, op, val, FastMathFlags::NONE)
    }

    pub fn float_unary_fmf(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: FloatUnaryOp,
        val: ValueId,
        fmf: FastMathFlags,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(val).expect("val must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::FloatUnary { dst, op, val, fmf });
        dst
    }

    pub fn bitcast(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        val: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Bitcast { dst, ty, val });
        dst
    }

    pub fn ptr_to_int(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        val: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::PtrToInt { dst, ty, val });
        dst
    }

    pub fn int_to_ptr(&self, mb: &mut ModuleBuilder, block: BlockId, val: ValueId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Ptr, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::IntToPtr { dst, val });
        dst
    }

    pub fn bswap(&self, mb: &mut ModuleBuilder, block: BlockId, val: ValueId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(val).expect("val must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Bswap { dst, val });
        dst
    }

    pub fn memcpy(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        dst: ValueId,
        src: ValueId,
        len: ValueId,
    ) {
        let f = mb.func_mut(self.func_id);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Memcpy { dst, src, len });
    }

    pub fn memmove(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        dst: ValueId,
        src: ValueId,
        len: ValueId,
    ) {
        let f = mb.func_mut(self.func_id);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Memmove { dst, src, len });
    }

    pub fn memset(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        dst: ValueId,
        val: ValueId,
        len: ValueId,
    ) {
        let f = mb.func_mut(self.func_id);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Memset { dst, val, len });
    }

    pub fn memcmp(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        lhs: ValueId,
        rhs: ValueId,
        len: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::I32, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Memcmp { dst, lhs, rhs, len });
        dst
    }

    pub fn memeq(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        lhs: ValueId,
        rhs: ValueId,
        len: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Bool, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Memeq { dst, lhs, rhs, len });
        dst
    }

    pub fn vsplat(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        val: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::VSplat { dst, ty, val });
        dst
    }

    pub fn vbitmask(&self, mb: &mut ModuleBuilder, block: BlockId, val: ValueId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let mask_ty = f
            .value_type(val)
            .and_then(Type::bitmask_type)
            .unwrap_or(Type::I32);
        let dst = f.alloc_value(mask_ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::VBitmask { dst, val });
        dst
    }

    pub fn vextract(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        vec: ValueId,
        lane: u32,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let elem = f
            .value_type(vec)
            .and_then(Type::vec_elem)
            .expect("vec must be SIMD");
        let dst = f.alloc_value(elem, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::VExtract { dst, vec, lane });
        dst
    }

    pub fn vinsert(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        vec: ValueId,
        val: ValueId,
        lane: u32,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let vty = f.value_type(vec).expect("vec must exist");
        let dst = f.alloc_value(vty, None);
        f.blocks[block.0 as usize].insts.push(Inst::VInsert {
            dst,
            vec,
            val,
            lane,
        });
        dst
    }

    pub fn vshuffle(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        a: ValueId,
        b: ValueId,
        lanes: Vec<u32>,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let vty = f.value_type(a).expect("vec must exist");
        let dst = f.alloc_value(vty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::VShuffle { dst, a, b, lanes });
        dst
    }

    pub fn vselect(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        mask: ValueId,
        then_val: ValueId,
        else_val: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let vty = f.value_type(then_val).expect("then_val must exist");
        let dst = f.alloc_value(vty, None);
        f.blocks[block.0 as usize].insts.push(Inst::VSelect {
            dst,
            mask,
            then_val,
            else_val,
        });
        dst
    }

    pub fn popcnt(&self, mb: &mut ModuleBuilder, block: BlockId, val: ValueId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(val).expect("val must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Popcnt { dst, val });
        dst
    }

    pub fn ctz(&self, mb: &mut ModuleBuilder, block: BlockId, val: ValueId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(val).expect("val must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Ctz { dst, val });
        dst
    }

    pub fn clz(&self, mb: &mut ModuleBuilder, block: BlockId, val: ValueId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(val).expect("val must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::Clz { dst, val });
        dst
    }

    pub fn stack_alloc(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        size: u32,
        align: u32,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Ptr, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::StackAlloc { dst, size, align });
        dst
    }

    pub fn data_addr(&self, mb: &mut ModuleBuilder, block: BlockId, data: DataId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Ptr, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::DataAddr { dst, data });
        dst
    }

    pub fn func_addr(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        callee: impl Into<Callee>,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Ptr, None);
        f.blocks[block.0 as usize].push_inst(
            Inst::FuncAddr {
                dst,
                callee: callee.into(),
            },
            None,
        );
        dst
    }

    pub fn tail_func_addr(&self, mb: &mut ModuleBuilder, block: BlockId, func: FuncId) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Ptr, None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::TailFuncAddr { dst, func });
        dst
    }

    pub fn ptr_add(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        base: ValueId,
        offset: ValueId,
    ) -> ValueId {
        self.ptr_add_with_inbounds(mb, block, base, offset, false)
    }

    pub fn ptr_add_inbounds(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        base: ValueId,
        offset: ValueId,
    ) -> ValueId {
        self.ptr_add_with_inbounds(mb, block, base, offset, true)
    }

    pub fn ptr_add_with_inbounds(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        base: ValueId,
        offset: ValueId,
        inbounds: bool,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Ptr, None);
        f.blocks[block.0 as usize].insts.push(Inst::PtrAdd {
            dst,
            base,
            offset,
            inbounds,
        });
        dst
    }

    pub fn load(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        addr: ValueId,
        attrs: MemAttrs,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize].insts.push(Inst::Load {
            dst,
            ty,
            addr,
            attrs,
        });
        dst
    }

    pub fn store(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        addr: ValueId,
        val: ValueId,
        attrs: MemAttrs,
    ) {
        mb.func_mut(self.func_id).blocks[block.0 as usize]
            .insts
            .push(Inst::Store {
                ty,
                addr,
                val,
                attrs,
            });
    }

    pub fn atomic_load(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        addr: ValueId,
        order: MemOrder,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize].insts.push(Inst::AtomicLoad {
            dst,
            ty,
            addr,
            order,
        });
        dst
    }

    pub fn atomic_store(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        ty: Type,
        addr: ValueId,
        val: ValueId,
        order: MemOrder,
    ) {
        mb.func_mut(self.func_id).blocks[block.0 as usize]
            .insts
            .push(Inst::AtomicStore {
                ty,
                addr,
                val,
                order,
            });
    }

    pub fn atomic_rmw(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        op: AtomicRmwOp,
        addr: ValueId,
        val: ValueId,
        order: MemOrder,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(val).expect("val must exist");
        let dst = f.alloc_value(ty, None);
        f.blocks[block.0 as usize].insts.push(Inst::AtomicRmw {
            dst,
            op,
            addr,
            val,
            order,
        });
        dst
    }

    #[allow(clippy::too_many_arguments)]
    pub fn atomic_cmpxchg(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        addr: ValueId,
        expected: ValueId,
        desired: ValueId,
        success: MemOrder,
        failure: MemOrder,
    ) -> (ValueId, ValueId) {
        let f = mb.func_mut(self.func_id);
        let ty = f.value_type(expected).expect("expected must exist");
        let old = f.alloc_value(ty, None);
        let ok = f.alloc_value(Type::Bool, None);
        f.blocks[block.0 as usize].insts.push(Inst::AtomicCmpxchg {
            dsts: [old, ok],
            addr,
            expected,
            desired,
            success,
            failure,
        });
        (old, ok)
    }

    pub fn fence(&self, mb: &mut ModuleBuilder, block: BlockId, order: MemOrder) {
        mb.func_mut(self.func_id).blocks[block.0 as usize]
            .insts
            .push(Inst::Fence { order });
    }

    pub fn call(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        callee: Callee,
        args: Vec<ValueId>,
    ) -> Option<ValueId> {
        let dsts = self.call_multi(mb, block, callee, args);
        dsts.into_iter().next()
    }

    pub fn call_multi(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        callee: Callee,
        args: Vec<ValueId>,
    ) -> Vec<ValueId> {
        self.call_multi_with_attrs(mb, block, callee, args, Vec::new())
    }

    pub fn call_multi_with_attrs(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        callee: Callee,
        args: Vec<ValueId>,
        arg_attrs: Vec<Option<ParamAttr>>,
    ) -> Vec<ValueId> {
        let ret_tys = mb
            .module
            .callee_signature(callee)
            .expect("callee must exist")
            .2;
        let f = mb.func_mut(self.func_id);
        let dsts: Vec<ValueId> = ret_tys
            .into_iter()
            .map(|ty| f.alloc_value(ty, None))
            .collect();
        f.blocks[block.0 as usize].insts.push(Inst::Call {
            dsts: dsts.clone(),
            callee,
            args,
            arg_attrs,
        });
        dsts
    }

    pub fn call_indirect(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        callee_ptr: ValueId,
        param_tys: Vec<Type>,
        ret_tys: Vec<Type>,
        args: Vec<ValueId>,
    ) -> Vec<ValueId> {
        self.call_indirect_with_attrs(mb, block, callee_ptr, param_tys, Vec::new(), ret_tys, args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call_indirect_with_attrs(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        callee_ptr: ValueId,
        param_tys: Vec<Type>,
        param_attrs: Vec<Option<ParamAttr>>,
        ret_tys: Vec<Type>,
        args: Vec<ValueId>,
    ) -> Vec<ValueId> {
        let f = mb.func_mut(self.func_id);
        let dsts: Vec<ValueId> = ret_tys.iter().map(|&ty| f.alloc_value(ty, None)).collect();
        f.blocks[block.0 as usize].push_inst(
            Inst::CallIndirect {
                dsts: dsts.clone(),
                callee_ptr,
                param_tys,
                param_attrs,
                ret_tys,
                args,
            },
            None,
        );
        dsts
    }

    pub fn soa_alloc(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        schema: SoaId,
        count: ValueId,
    ) -> ValueId {
        self.soa_alloc_with(mb, block, schema, count, None)
    }

    pub fn soa_alloc_with(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        schema: SoaId,
        count: ValueId,
        allocator: Option<ValueId>,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Soa(schema), None);
        f.blocks[block.0 as usize].insts.push(Inst::SoaAlloc {
            dst,
            schema,
            count,
            allocator,
        });
        dst
    }

    pub fn soa_free(&self, mb: &mut ModuleBuilder, block: BlockId, table: ValueId) {
        self.soa_free_with(mb, block, table, None);
    }

    pub fn soa_free_with(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        table: ValueId,
        deallocator: Option<ValueId>,
    ) {
        let f = mb.func_mut(self.func_id);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::SoaFree { table, deallocator });
    }

    pub fn soa_load(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        schema: SoaId,
        field: u32,
        table: ValueId,
        index: ValueId,
    ) -> ValueId {
        let fty = mb.module.soas[schema.0 as usize].fields[field as usize].ty;
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(fty, None);
        f.blocks[block.0 as usize].insts.push(Inst::SoaLoad {
            dst,
            schema,
            field,
            table,
            index,
        });
        dst
    }

    #[allow(clippy::too_many_arguments)]
    pub fn soa_store(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        schema: SoaId,
        field: u32,
        table: ValueId,
        index: ValueId,
        val: ValueId,
    ) {
        mb.func_mut(self.func_id).blocks[block.0 as usize]
            .insts
            .push(Inst::SoaStore {
                schema,
                field,
                table,
                index,
                val,
            });
    }

    pub fn stream_slice(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        elem: StreamElem,
        base: ValueId,
        len: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Stream(elem), None);
        f.blocks[block.0 as usize].insts.push(Inst::StreamSlice {
            dst,
            elem,
            base,
            len,
            alias_region: None,
            align: None,
        });
        dst
    }

    pub fn stream_soa(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        schema: SoaId,
        field: u32,
        table: ValueId,
        len: ValueId,
    ) -> ValueId {
        let fty = mb.module.soas[schema.0 as usize].fields[field as usize].ty;
        let elem = StreamElem::from_type(fty).expect("soa field must be streamable");
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Stream(elem), None);
        f.blocks[block.0 as usize].insts.push(Inst::StreamSoa {
            dst,
            schema,
            field,
            table,
            len,
        });
        dst
    }

    pub fn stream_range(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        start: ValueId,
        end: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Stream(StreamElem::U64), None);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::StreamRange { dst, start, end });
        dst
    }

    pub fn stream_map(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        stream: ValueId,
        func: FuncId,
    ) -> ValueId {
        self.stream_map_env(mb, block, stream, func, Vec::new())
    }

    pub fn stream_map_env(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        stream: ValueId,
        func: FuncId,
        env: Vec<ValueId>,
    ) -> ValueId {
        let ret_ty = mb.module.functions[func.0 as usize].ret_single();
        let out_elem = StreamElem::from_type(ret_ty).expect("map fn return must be streamable");
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Stream(out_elem), None);
        f.blocks[block.0 as usize].insts.push(Inst::StreamMap {
            dst,
            stream,
            func,
            env,
        });
        dst
    }

    pub fn stream_filter(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        stream: ValueId,
        pred: FuncId,
    ) -> ValueId {
        self.stream_filter_env(mb, block, stream, pred, Vec::new())
    }

    pub fn stream_filter_env(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        stream: ValueId,
        pred: FuncId,
        env: Vec<ValueId>,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let st = f.value_type(stream).expect("stream must exist");
        let dst = f.alloc_value(st, None);
        f.blocks[block.0 as usize].insts.push(Inst::StreamFilter {
            dst,
            stream,
            pred,
            env,
        });
        dst
    }

    pub fn stream_reduce(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        stream: ValueId,
        init: ValueId,
        func: FuncId,
    ) -> ValueId {
        self.stream_reduce_env(mb, block, stream, init, func, Vec::new())
    }

    pub fn stream_reduce_env(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        stream: ValueId,
        init: ValueId,
        func: FuncId,
        env: Vec<ValueId>,
    ) -> ValueId {
        let ret_ty = mb.module.functions[func.0 as usize].ret_single();
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(ret_ty, None);
        f.blocks[block.0 as usize].insts.push(Inst::StreamReduce {
            dst,
            stream,
            init,
            func,
            env,
        });
        dst
    }

    pub fn stream_count_eq(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        stream: ValueId,
        needle: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::U64, None);
        f.blocks[block.0 as usize].insts.push(Inst::StreamCountEq {
            dst,
            stream,
            needle,
        });
        dst
    }

    pub fn stream_find_eq(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        stream: ValueId,
        needle: ValueId,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::U64, None);
        f.blocks[block.0 as usize].insts.push(Inst::StreamFindEq {
            dst,
            stream,
            needle,
        });
        dst
    }

    pub fn stream_find_any(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        stream: ValueId,
        needles: Vec<ValueId>,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::U64, None);
        f.blocks[block.0 as usize].insts.push(Inst::StreamFindAny {
            dst,
            stream,
            needles,
        });
        dst
    }

    pub fn region_enter(&self, mb: &mut ModuleBuilder, block: BlockId) -> ValueId {
        self.region_enter_with(mb, block, None, None)
    }

    pub fn region_enter_with(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        allocator: Option<ValueId>,
        deallocator: Option<ValueId>,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Region, None);
        f.blocks[block.0 as usize].insts.push(Inst::RegionEnter {
            dst,
            allocator,
            deallocator,
        });
        dst
    }

    pub fn region_alloc(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        region: ValueId,
        size: ValueId,
        align: u32,
    ) -> ValueId {
        let f = mb.func_mut(self.func_id);
        let dst = f.alloc_value(Type::Ptr, None);
        f.blocks[block.0 as usize].insts.push(Inst::RegionAlloc {
            dst,
            region,
            size,
            align,
        });
        dst
    }

    pub fn region_exit(&self, mb: &mut ModuleBuilder, block: BlockId, region: ValueId) {
        let f = mb.func_mut(self.func_id);
        f.blocks[block.0 as usize]
            .insts
            .push(Inst::RegionExit { region });
    }

    pub fn terminate(&self, mb: &mut ModuleBuilder, block: BlockId, term: Term) {
        mb.func_mut(self.func_id).blocks[block.0 as usize].term = term;
    }

    pub fn br(&self, mb: &mut ModuleBuilder, block: BlockId, target: BlockId, args: Vec<ValueId>) {
        self.terminate(
            mb,
            block,
            Term::Br(BranchTarget {
                block: target,
                args,
            }),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn br_if(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        cond: ValueId,
        then_block: BlockId,
        then_args: Vec<ValueId>,
        else_block: BlockId,
        else_args: Vec<ValueId>,
    ) {
        self.terminate(
            mb,
            block,
            Term::BrIf {
                cond,
                then_target: BranchTarget {
                    block: then_block,
                    args: then_args,
                },
                else_target: BranchTarget {
                    block: else_block,
                    args: else_args,
                },
            },
        );
    }

    pub fn switch(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        scrutinee: ValueId,
        default: BranchTarget,
        cases: Vec<(i64, BranchTarget)>,
    ) {
        self.terminate(
            mb,
            block,
            Term::Switch {
                scrutinee,
                default,
                cases,
            },
        );
    }

    pub fn ret(&self, mb: &mut ModuleBuilder, block: BlockId, val: ValueId) {
        self.terminate(mb, block, Term::Ret(vec![val]));
    }

    pub fn ret_void(&self, mb: &mut ModuleBuilder, block: BlockId) {
        self.terminate(mb, block, Term::Ret(Vec::new()));
    }

    pub fn ret_multi(&self, mb: &mut ModuleBuilder, block: BlockId, vals: Vec<ValueId>) {
        self.terminate(mb, block, Term::Ret(vals));
    }

    pub fn trap(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        message: impl Into<String>,
        loc: Option<SourceLoc>,
    ) {
        self.terminate(
            mb,
            block,
            Term::Trap {
                message: message.into(),
                loc: loc.clone(),
            },
        );
        if let Some(l) = loc {
            mb.func_mut(self.func_id).blocks[block.0 as usize].term_loc = Some(l);
        }
    }

    pub fn unreachable(&self, mb: &mut ModuleBuilder, block: BlockId) {
        self.terminate(mb, block, Term::Unreachable);
    }

    pub fn tail_call(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        callee: impl Into<Callee>,
        args: Vec<ValueId>,
    ) {
        self.terminate(
            mb,
            block,
            Term::TailCall {
                callee: callee.into(),
                args,
            },
        );
    }

    pub fn tail_call_indirect(
        &self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        callee_ptr: ValueId,
        param_tys: Vec<Type>,
        ret_tys: Vec<Type>,
        args: Vec<ValueId>,
    ) {
        self.terminate(
            mb,
            block,
            Term::TailCallIndirect {
                callee_ptr,
                param_tys,
                ret_tys,
                args,
            },
        );
    }

    pub fn target(block: BlockId, args: Vec<ValueId>) -> BranchTarget {
        BranchTarget { block, args }
    }
}

/// Stateful, cursor-based IR builder unifying `&mut ModuleBuilder`, `FuncId`, the active
/// insertion `BlockId`, the ambient [`SourceLoc`], and an integrated [`SsaBuilder`].
///
/// Every instruction and terminator emitted through `IrBuilder` appends to the currently
/// selected block and automatically inherits `current_loc` (when set). Call [`Self::finish`]
/// when done to eagerly surface any [`SsaError`] (if dropped without calling `finish`, any
/// sealing error is still recorded on the [`Function`] and reported by [`Module::verify`]).
///
/// # Example: Mutable Loop Variables via Automatic SSA
///
/// ```
/// use bedrock_ir::{IcmpOp, ModuleBuilder, Type};
///
/// let mut mb = ModuleBuilder::new();
/// {
///     let mut b = mb.begin_ir_builder("sum_to_n", Type::U64);
///     let n = b.add_param("n", Type::U64);
///     let v_i = b.declare_named_var("i", Type::U64);
///     let v_acc = b.declare_named_var("acc", Type::U64);
///
///     let entry = b.create_and_switch("entry");
///     let loop_bb = b.create_block("loop");
///     let body_bb = b.create_block("body");
///     let done_bb = b.create_block("done");
///
///     b.seal_block(entry).unwrap();
///     let zero = b.iconst(Type::U64, 0);
///     let one = b.iconst(Type::U64, 1);
///     b.def_var(v_i, zero).unwrap();
///     b.def_var(v_acc, zero).unwrap();
///     b.br(loop_bb, vec![]);
///
///     b.switch_to_block(loop_bb);
///     let cur_i = b.use_var(v_i).unwrap();
///     let cond = b.icmp(IcmpOp::Ult, cur_i, n);
///     b.br_if(cond, body_bb, vec![], done_bb, vec![]);
///
///     b.switch_to_block(body_bb);
///     b.seal_block(body_bb).unwrap();
///     let acc = b.use_var(v_acc).unwrap();
///     let next_acc = b.add(acc, cur_i);
///     let next_i = b.add(cur_i, one);
///     b.def_var(v_acc, next_acc).unwrap();
///     b.def_var(v_i, next_i).unwrap();
///     b.br(loop_bb, vec![]);
///
///     b.switch_to_block(done_bb);
///     b.seal_block(done_bb).unwrap();
///     b.seal_block(loop_bb).unwrap();
///     let result = b.use_var(v_acc).unwrap();
///     b.ret(result);
///     b.finish().unwrap();
/// }
///
/// let module = mb.finish();
/// module.verify().unwrap();
/// ```
pub struct IrBuilder<'m> {
    mb: &'m mut ModuleBuilder,
    fb: FnBuilder,
    current_block: Option<BlockId>,
    current_loc: Option<SourceLoc>,
    ssa: SsaBuilder,
    sealed: bool,
}

impl<'m> IrBuilder<'m> {
    pub fn new(mb: &'m mut ModuleBuilder, func_id: FuncId) -> Self {
        let fb = FnBuilder { func_id };
        Self {
            mb,
            fb,
            current_block: None,
            current_loc: None,
            ssa: SsaBuilder::new(fb),
            sealed: false,
        }
    }

    pub fn func_id(&self) -> FuncId {
        self.fb.func_id
    }

    pub fn fn_builder(&self) -> FnBuilder {
        self.fb
    }

    pub fn mb(&self) -> &ModuleBuilder {
        self.mb
    }

    pub fn mb_mut(&mut self) -> &mut ModuleBuilder {
        self.mb
    }

    pub fn func(&self) -> &Function {
        self.mb.func(self.fb.func_id)
    }

    pub fn func_mut(&mut self) -> &mut Function {
        self.mb.func_mut(self.fb.func_id)
    }

    pub fn value_type(&self, val: ValueId) -> Option<Type> {
        self.func().value_type(val)
    }

    pub fn set_tail(&mut self, is_tail: bool) {
        self.fb.set_tail(self.mb, is_tail);
    }

    pub fn set_linkage(&mut self, linkage: FnLinkage) {
        self.fb.set_linkage(self.mb, linkage);
    }

    /// Marks the current function as exported (`export fn`) for multi-module linking or C FFI.
    pub fn set_exported(&mut self) {
        self.set_linkage(FnLinkage::Export);
    }

    /// Marks the current function as weak/deduplicated (`linkonce fn`) for cross-module generics.
    pub fn set_linkonce(&mut self) {
        self.set_linkage(FnLinkage::LinkOnce);
    }

    /// Sets LLVM optimization attributes (`pure`, `readonly`, `willreturn`, `speculatable`, `noundef`) on this function.
    pub fn set_fn_attrs(&mut self, attrs: FnAttrs) {
        self.fb.set_attrs(self.mb, attrs);
    }

    /// Interns an immutable byte blob in the owning [`ModuleBuilder`], deduplicating identical bytes.
    pub fn intern_bytes(&mut self, prefix: &str, bytes: &[u8]) -> DataId {
        self.mb.intern_bytes(prefix, bytes)
    }

    /// Interns a NUL-terminated UTF-8 C string in the owning [`ModuleBuilder`], deduplicating identical strings.
    pub fn intern_cstr(&mut self, prefix: &str, s: &str) -> DataId {
        self.mb.intern_cstr(prefix, s)
    }

    pub fn set_source_loc(&mut self, loc: Option<SourceLoc>) {
        self.fb.set_source_loc(self.mb, loc);
    }

    /// Sets the ambient [`SourceLoc`] automatically attached to every subsequent emitted
    /// instruction and terminator until changed or cleared.
    pub fn set_loc(&mut self, loc: SourceLoc) {
        self.current_loc = Some(loc);
    }

    pub fn clear_loc(&mut self) {
        self.current_loc = None;
    }

    pub fn current_loc(&self) -> Option<&SourceLoc> {
        self.current_loc.as_ref()
    }

    pub fn add_param(&mut self, name: impl Into<String>, ty: Type) -> ValueId {
        self.fb.add_param(self.mb, name, ty)
    }

    pub fn add_param_with_attr(
        &mut self,
        name: impl Into<String>,
        ty: Type,
        attr: Option<ParamAttr>,
    ) -> ValueId {
        self.fb.add_param_with_attr(self.mb, name, ty, attr)
    }

    pub fn add_debug_var(
        &mut self,
        name: impl Into<String>,
        value: ValueId,
        arg_index: Option<u32>,
    ) {
        let loc = self.current_loc.clone();
        let value = self.ssa.resolve_val(value);
        self.fb.add_debug_var(self.mb, name, value, arg_index, loc);
    }

    /// Records a local variable or parameter debug binding with an explicit composite DWARF type.
    pub fn add_debug_var_typed(
        &mut self,
        name: impl Into<String>,
        value: ValueId,
        arg_index: Option<u32>,
        dbg_type: DebugTypeId,
    ) {
        let loc = self.current_loc.clone();
        let value = self.ssa.resolve_val(value);
        self.fb
            .add_debug_var_typed(self.mb, name, value, arg_index, loc, Some(dbg_type));
    }

    pub fn name_value(&mut self, val: ValueId, name: impl Into<String>) -> ValueId {
        self.fb.name_value(self.mb, val, name)
    }

    pub fn create_block(&mut self, name: impl Into<String>) -> BlockId {
        self.sealed = false;
        self.fb.create_block(self.mb, name)
    }

    /// Creates a new block and immediately switches insertion to it.
    pub fn create_and_switch(&mut self, name: impl Into<String>) -> BlockId {
        let bb = self.create_block(name);
        self.current_block = Some(bb);
        bb
    }

    pub fn switch_to_block(&mut self, block: BlockId) {
        self.current_block = Some(block);
    }

    pub fn current_block(&self) -> Option<BlockId> {
        self.current_block
    }

    #[inline]
    fn bb(&self) -> BlockId {
        self.current_block
            .expect("IrBuilder has no active block; call switch_to_block() first")
    }

    pub fn is_terminated(&self) -> bool {
        self.current_block
            .is_some_and(|b| self.fb.is_terminated(self.mb, b))
    }

    pub fn is_block_terminated(&self, block: BlockId) -> bool {
        self.fb.is_terminated(self.mb, block)
    }

    pub fn add_block_param(
        &mut self,
        block: BlockId,
        name: impl Into<String>,
        ty: Type,
    ) -> ValueId {
        self.fb.add_block_param(self.mb, block, name, ty)
    }

    #[inline]
    fn attach_last_loc(&mut self, bb: BlockId) {
        if let Some(last) = self.mb.func_mut(self.fb.func_id).blocks[bb.0 as usize]
            .insts
            .last_mut()
        {
            last.visit_uses_mut(|v| *v = self.ssa.resolve_val(*v));
        }
        if let Some(loc) = self.current_loc.clone() {
            self.fb.set_last_inst_loc(self.mb, bb, loc);
        } else {
            self.mb.func_mut(self.fb.func_id).blocks[bb.0 as usize].normalize_inst_locs();
        }
    }

    // ---- Integrated Braun SSA variable API ----

    pub fn declare_var(&mut self, ty: Type) -> VarId {
        self.ssa.declare_var(ty)
    }

    pub fn declare_named_var(&mut self, name: impl Into<String>, ty: Type) -> VarId {
        self.ssa.declare_named_var(name, ty)
    }

    pub fn def_var(&mut self, var: VarId, val: ValueId) -> Result<(), SsaError> {
        self.sealed = false;
        let bb = self.bb();
        self.ssa.def_var(self.mb, bb, var, val)
    }

    pub fn use_var(&mut self, var: VarId) -> Result<ValueId, SsaError> {
        self.sealed = false;
        let bb = self.bb();
        self.ssa.use_var(self.mb, bb, var)
    }

    pub fn seal_block(&mut self, block: BlockId) -> Result<(), SsaError> {
        self.ssa.seal_block(self.mb, block)
    }

    pub fn seal_current_block(&mut self) -> Result<(), SsaError> {
        let bb = self.bb();
        self.ssa.seal_block(self.mb, bb)
    }

    pub fn seal_all_blocks(&mut self) -> Result<(), SsaError> {
        self.ssa.seal_all_blocks(self.mb)?;
        self.sealed = true;
        Ok(())
    }

    /// Explicitly seals all remaining SSA blocks and consumes this builder, returning any
    /// [`SsaError`] immediately instead of deferring it to `module.verify()`.
    pub fn finish(mut self) -> Result<(), SsaError> {
        self.seal_all_blocks()
    }

    /// Resolves a `ValueId` returned by `use_var` through any trivial-phi simplifications.
    pub fn resolve_val(&self, val: ValueId) -> ValueId {
        self.ssa.resolve_val(val)
    }

    // ---- Constants & Arithmetic ----

    pub fn iconst(&mut self, ty: Type, value: i64) -> ValueId {
        let bb = self.bb();
        let v = self.fb.iconst(self.mb, bb, ty, value);
        self.attach_last_loc(bb);
        v
    }

    pub fn iconst128(&mut self, ty: Type, value: i128) -> ValueId {
        let bb = self.bb();
        let v = self.fb.iconst128(self.mb, bb, ty, value);
        self.attach_last_loc(bb);
        v
    }

    pub fn bool_const(&mut self, value: bool) -> ValueId {
        self.iconst(Type::Bool, i64::from(value))
    }

    pub fn null_ptr(&mut self) -> ValueId {
        self.iconst(Type::Ptr, 0)
    }

    pub fn fconst(&mut self, ty: Type, value: f64) -> ValueId {
        let bb = self.bb();
        let v = self.fb.fconst(self.mb, bb, ty, value);
        self.attach_last_loc(bb);
        v
    }

    pub fn int_bin(&mut self, op: IntBinOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.int_bin(self.mb, bb, op, lhs, rhs);
        self.attach_last_loc(bb);
        v
    }

    pub fn add(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Add, lhs, rhs)
    }

    pub fn sub(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Sub, lhs, rhs)
    }

    pub fn mul(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Mul, lhs, rhs)
    }

    pub fn sdiv(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Sdiv, lhs, rhs)
    }

    pub fn udiv(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Udiv, lhs, rhs)
    }

    pub fn srem(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Srem, lhs, rhs)
    }

    pub fn urem(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Urem, lhs, rhs)
    }

    pub fn and(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::And, lhs, rhs)
    }

    pub fn or(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Or, lhs, rhs)
    }

    pub fn xor(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Xor, lhs, rhs)
    }

    pub fn shl(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Shl, lhs, rhs)
    }

    pub fn ushr(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Ushr, lhs, rhs)
    }

    pub fn sshr(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Sshr, lhs, rhs)
    }

    pub fn rotl(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Rotl, lhs, rhs)
    }

    pub fn rotr(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin(IntBinOp::Rotr, lhs, rhs)
    }

    pub fn int_bin_with_flags(
        &mut self,
        op: IntBinOp,
        lhs: ValueId,
        rhs: ValueId,
        flags: IntFlags,
    ) -> ValueId {
        let bb = self.bb();
        let v = self.fb.int_bin_with_flags(self.mb, bb, op, lhs, rhs, flags);
        self.attach_last_loc(bb);
        v
    }

    pub fn add_nsw(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin_with_flags(IntBinOp::Add, lhs, rhs, IntFlags::NSW)
    }

    pub fn sub_nsw(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin_with_flags(IntBinOp::Sub, lhs, rhs, IntFlags::NSW)
    }

    pub fn mul_nsw(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin_with_flags(IntBinOp::Mul, lhs, rhs, IntFlags::NSW)
    }

    pub fn add_nuw(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin_with_flags(IntBinOp::Add, lhs, rhs, IntFlags::NUW)
    }

    pub fn sub_nuw(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin_with_flags(IntBinOp::Sub, lhs, rhs, IntFlags::NUW)
    }

    pub fn mul_nuw(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.int_bin_with_flags(IntBinOp::Mul, lhs, rhs, IntFlags::NUW)
    }

    pub fn int_overflow(
        &mut self,
        op: OverflowOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> (ValueId, ValueId) {
        let bb = self.bb();
        let v = self.fb.int_overflow(self.mb, bb, op, lhs, rhs);
        self.attach_last_loc(bb);
        v
    }

    pub fn float_unary(&mut self, op: FloatUnaryOp, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.float_unary(self.mb, bb, op, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn float_unary_fmf(
        &mut self,
        op: FloatUnaryOp,
        val: ValueId,
        fmf: FastMathFlags,
    ) -> ValueId {
        let bb = self.bb();
        let v = self.fb.float_unary_fmf(self.mb, bb, op, val, fmf);
        self.attach_last_loc(bb);
        v
    }

    pub fn fneg(&mut self, val: ValueId) -> ValueId {
        self.float_unary(FloatUnaryOp::Fneg, val)
    }

    pub fn fabs(&mut self, val: ValueId) -> ValueId {
        self.float_unary(FloatUnaryOp::Fabs, val)
    }

    pub fn fsqrt(&mut self, val: ValueId) -> ValueId {
        self.float_unary(FloatUnaryOp::Fsqrt, val)
    }

    pub fn float_bin(&mut self, op: FloatBinOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.float_bin(self.mb, bb, op, lhs, rhs);
        self.attach_last_loc(bb);
        v
    }

    pub fn fadd(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.float_bin(FloatBinOp::Fadd, lhs, rhs)
    }

    pub fn fsub(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.float_bin(FloatBinOp::Fsub, lhs, rhs)
    }

    pub fn fmul(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.float_bin(FloatBinOp::Fmul, lhs, rhs)
    }

    pub fn fdiv(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.float_bin(FloatBinOp::Fdiv, lhs, rhs)
    }

    pub fn fmin(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.float_bin(FloatBinOp::Fmin, lhs, rhs)
    }

    pub fn fmax(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.float_bin(FloatBinOp::Fmax, lhs, rhs)
    }

    pub fn float_bin_fast(
        &mut self,
        op: FloatBinOp,
        lhs: ValueId,
        rhs: ValueId,
        fast: bool,
    ) -> ValueId {
        let bb = self.bb();
        let v = self.fb.float_bin_fast(self.mb, bb, op, lhs, rhs, fast);
        self.attach_last_loc(bb);
        v
    }

    pub fn float_bin_fmf(
        &mut self,
        op: FloatBinOp,
        lhs: ValueId,
        rhs: ValueId,
        fmf: FastMathFlags,
    ) -> ValueId {
        let bb = self.bb();
        let v = self.fb.float_bin_fmf(self.mb, bb, op, lhs, rhs, fmf);
        self.attach_last_loc(bb);
        v
    }

    pub fn bf16_dot(&mut self, acc: ValueId, a: ValueId, b: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.bf16_dot(self.mb, bb, acc, a, b);
        self.attach_last_loc(bb);
        v
    }

    pub fn fma(&mut self, a: ValueId, b: ValueId, c: ValueId, fast: bool) -> ValueId {
        let bb = self.bb();
        let v = self.fb.fma(self.mb, bb, a, b, c, fast);
        self.attach_last_loc(bb);
        v
    }

    pub fn fma_fmf(&mut self, a: ValueId, b: ValueId, c: ValueId, fmf: FastMathFlags) -> ValueId {
        let bb = self.bb();
        let v = self.fb.fma_fmf(self.mb, bb, a, b, c, fmf);
        self.attach_last_loc(bb);
        v
    }

    pub fn vreduce_add(&mut self, val: ValueId, fast: bool) -> ValueId {
        let bb = self.bb();
        let v = self.fb.vreduce_add(self.mb, bb, val, fast);
        self.attach_last_loc(bb);
        v
    }

    pub fn vreduce_add_fmf(&mut self, val: ValueId, fmf: FastMathFlags) -> ValueId {
        let bb = self.bb();
        let v = self.fb.vreduce_add_fmf(self.mb, bb, val, fmf);
        self.attach_last_loc(bb);
        v
    }

    pub fn half_convert(&mut self, op: HalfConvertOp, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.half_convert(self.mb, bb, op, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn trap_if(&mut self, cond: ValueId, message: impl Into<String>) {
        let bb = self.bb();
        let cond = self.ssa.resolve_val(cond);
        let loc = self.current_loc.clone();
        self.fb.trap_if(self.mb, bb, cond, message, loc);
    }

    /// Emits an LLVM `@llvm.assume` hint asserting `%cond` is `true` at this program point.
    pub fn assume(&mut self, cond: ValueId) {
        let bb = self.bb();
        self.fb.assume(self.mb, bb, cond);
        self.attach_last_loc(bb);
    }

    /// Queries the runtime scalable-vector multiplier (`@llvm.vscale`) as `i32`/`u32`/`i64`/`u64`.
    pub fn vscale(&mut self, ty: Type) -> ValueId {
        let bb = self.bb();
        let v = self.fb.vscale(self.mb, bb, ty);
        self.attach_last_loc(bb);
        v
    }

    /// Emits an LLVM inline assembly instruction (`asm`).
    #[allow(clippy::too_many_arguments)]
    pub fn inline_asm(
        &mut self,
        template: impl Into<String>,
        constraints: impl Into<String>,
        args: Vec<ValueId>,
        ret_tys: Vec<Type>,
        side_effects: bool,
        align_stack: bool,
        intel_dialect: bool,
    ) -> Vec<ValueId> {
        let bb = self.bb();
        let v = self.fb.inline_asm(
            self.mb,
            bb,
            template,
            constraints,
            args,
            ret_tys,
            side_effects,
            align_stack,
            intel_dialect,
        );
        self.attach_last_loc(bb);
        v
    }

    pub fn icmp(&mut self, op: IcmpOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.icmp(self.mb, bb, op, lhs, rhs);
        self.attach_last_loc(bb);
        v
    }

    pub fn fcmp(&mut self, op: FcmpOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.fcmp(self.mb, bb, op, lhs, rhs);
        self.attach_last_loc(bb);
        v
    }

    pub fn fcmp_fmf(
        &mut self,
        op: FcmpOp,
        lhs: ValueId,
        rhs: ValueId,
        fmf: FastMathFlags,
    ) -> ValueId {
        let bb = self.bb();
        let v = self.fb.fcmp_fmf(self.mb, bb, op, lhs, rhs, fmf);
        self.attach_last_loc(bb);
        v
    }

    pub fn select(&mut self, cond: ValueId, then_val: ValueId, else_val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.select(self.mb, bb, cond, then_val, else_val);
        self.attach_last_loc(bb);
        v
    }

    // ---- Conversions & Bit ops ----

    pub fn zext(&mut self, ty: Type, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.zext(self.mb, bb, ty, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn sext(&mut self, ty: Type, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.sext(self.mb, bb, ty, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn trunc(&mut self, ty: Type, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.trunc(self.mb, bb, ty, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn int_to_float(&mut self, ty: Type, val: ValueId, signed: bool) -> ValueId {
        let bb = self.bb();
        let v = self.fb.int_to_float(self.mb, bb, ty, val, signed);
        self.attach_last_loc(bb);
        v
    }

    pub fn sitofp(&mut self, ty: Type, val: ValueId) -> ValueId {
        self.int_to_float(ty, val, true)
    }

    pub fn uitofp(&mut self, ty: Type, val: ValueId) -> ValueId {
        self.int_to_float(ty, val, false)
    }

    pub fn float_to_int(&mut self, ty: Type, val: ValueId, signed: bool) -> ValueId {
        let bb = self.bb();
        let v = self.fb.float_to_int(self.mb, bb, ty, val, signed);
        self.attach_last_loc(bb);
        v
    }

    pub fn fptosi(&mut self, ty: Type, val: ValueId) -> ValueId {
        self.float_to_int(ty, val, true)
    }

    pub fn fptoui(&mut self, ty: Type, val: ValueId) -> ValueId {
        self.float_to_int(ty, val, false)
    }

    pub fn fpext(&mut self, ty: Type, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.fpext(self.mb, bb, ty, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn fptrunc(&mut self, ty: Type, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.fptrunc(self.mb, bb, ty, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn bitcast(&mut self, ty: Type, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.bitcast(self.mb, bb, ty, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn ptr_to_int(&mut self, ty: Type, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.ptr_to_int(self.mb, bb, ty, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn int_to_ptr(&mut self, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.int_to_ptr(self.mb, bb, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn bswap(&mut self, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.bswap(self.mb, bb, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn popcnt(&mut self, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.popcnt(self.mb, bb, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn ctz(&mut self, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.ctz(self.mb, bb, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn clz(&mut self, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.clz(self.mb, bb, val);
        self.attach_last_loc(bb);
        v
    }

    // ---- SIMD ----

    pub fn vsplat(&mut self, ty: Type, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.vsplat(self.mb, bb, ty, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn vbitmask(&mut self, val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.vbitmask(self.mb, bb, val);
        self.attach_last_loc(bb);
        v
    }

    pub fn vextract(&mut self, vec: ValueId, lane: u32) -> ValueId {
        let bb = self.bb();
        let v = self.fb.vextract(self.mb, bb, vec, lane);
        self.attach_last_loc(bb);
        v
    }

    pub fn vinsert(&mut self, vec: ValueId, val: ValueId, lane: u32) -> ValueId {
        let bb = self.bb();
        let v = self.fb.vinsert(self.mb, bb, vec, val, lane);
        self.attach_last_loc(bb);
        v
    }

    pub fn vshuffle(&mut self, a: ValueId, b: ValueId, lanes: Vec<u32>) -> ValueId {
        let bb = self.bb();
        let v = self.fb.vshuffle(self.mb, bb, a, b, lanes);
        self.attach_last_loc(bb);
        v
    }

    pub fn vselect(&mut self, mask: ValueId, then_val: ValueId, else_val: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.vselect(self.mb, bb, mask, then_val, else_val);
        self.attach_last_loc(bb);
        v
    }

    // ---- Memory, Globals & Atomics ----

    pub fn stack_alloc(&mut self, size: u32, align: u32) -> ValueId {
        let bb = self.bb();
        let v = self.fb.stack_alloc(self.mb, bb, size, align);
        self.attach_last_loc(bb);
        v
    }

    pub fn data_addr(&mut self, data: DataId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.data_addr(self.mb, bb, data);
        self.attach_last_loc(bb);
        v
    }

    pub fn func_addr(&mut self, callee: impl Into<Callee>) -> ValueId {
        let bb = self.bb();
        let v = self.fb.func_addr(self.mb, bb, callee);
        self.attach_last_loc(bb);
        v
    }

    pub fn tail_func_addr(&mut self, func: FuncId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.tail_func_addr(self.mb, bb, func);
        self.attach_last_loc(bb);
        v
    }

    pub fn ptr_add(&mut self, base: ValueId, offset: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.ptr_add(self.mb, bb, base, offset);
        self.attach_last_loc(bb);
        v
    }

    pub fn ptr_add_inbounds(&mut self, base: ValueId, offset: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.ptr_add_inbounds(self.mb, bb, base, offset);
        self.attach_last_loc(bb);
        v
    }

    pub fn ptr_add_const(&mut self, base: ValueId, byte_offset: u64) -> ValueId {
        if byte_offset == 0 {
            return base;
        }
        let off = self.iconst(Type::U64, byte_offset as i64);
        self.ptr_add(base, off)
    }

    pub fn ptr_add_const_inbounds(&mut self, base: ValueId, byte_offset: u64) -> ValueId {
        if byte_offset == 0 {
            return base;
        }
        let off = self.iconst(Type::U64, byte_offset as i64);
        self.ptr_add_inbounds(base, off)
    }

    pub fn load(&mut self, ty: Type, addr: ValueId) -> ValueId {
        self.load_with_attrs(ty, addr, MemAttrs::default())
    }

    pub fn load_aligned(&mut self, ty: Type, addr: ValueId, align: u32) -> ValueId {
        self.load_with_attrs(ty, addr, MemAttrs::new().with_align(align))
    }

    pub fn load_with_attrs(&mut self, ty: Type, addr: ValueId, attrs: MemAttrs) -> ValueId {
        let bb = self.bb();
        let v = self.fb.load(self.mb, bb, ty, addr, attrs);
        self.attach_last_loc(bb);
        v
    }

    pub fn store(&mut self, ty: Type, addr: ValueId, val: ValueId) {
        self.store_with_attrs(ty, addr, val, MemAttrs::default());
    }

    pub fn store_aligned(&mut self, ty: Type, addr: ValueId, val: ValueId, align: u32) {
        self.store_with_attrs(ty, addr, val, MemAttrs::new().with_align(align));
    }

    pub fn store_with_attrs(&mut self, ty: Type, addr: ValueId, val: ValueId, attrs: MemAttrs) {
        let bb = self.bb();
        self.fb.store(self.mb, bb, ty, addr, val, attrs);
        self.attach_last_loc(bb);
    }

    pub fn memcpy(&mut self, dst: ValueId, src: ValueId, len: ValueId) {
        let bb = self.bb();
        self.fb.memcpy(self.mb, bb, dst, src, len);
        self.attach_last_loc(bb);
    }

    pub fn memmove(&mut self, dst: ValueId, src: ValueId, len: ValueId) {
        let bb = self.bb();
        self.fb.memmove(self.mb, bb, dst, src, len);
        self.attach_last_loc(bb);
    }

    pub fn memset(&mut self, dst: ValueId, val: ValueId, len: ValueId) {
        let bb = self.bb();
        self.fb.memset(self.mb, bb, dst, val, len);
        self.attach_last_loc(bb);
    }

    pub fn atomic_load(&mut self, ty: Type, addr: ValueId, order: MemOrder) -> ValueId {
        let bb = self.bb();
        let v = self.fb.atomic_load(self.mb, bb, ty, addr, order);
        self.attach_last_loc(bb);
        v
    }

    pub fn atomic_store(&mut self, ty: Type, addr: ValueId, val: ValueId, order: MemOrder) {
        let bb = self.bb();
        self.fb.atomic_store(self.mb, bb, ty, addr, val, order);
        self.attach_last_loc(bb);
    }

    pub fn atomic_rmw(
        &mut self,
        op: AtomicRmwOp,
        addr: ValueId,
        val: ValueId,
        order: MemOrder,
    ) -> ValueId {
        let bb = self.bb();
        let v = self.fb.atomic_rmw(self.mb, bb, op, addr, val, order);
        self.attach_last_loc(bb);
        v
    }

    pub fn atomic_cmpxchg(
        &mut self,
        addr: ValueId,
        expected: ValueId,
        desired: ValueId,
        success: MemOrder,
        failure: MemOrder,
    ) -> (ValueId, ValueId) {
        let bb = self.bb();
        let v = self
            .fb
            .atomic_cmpxchg(self.mb, bb, addr, expected, desired, success, failure);
        self.attach_last_loc(bb);
        v
    }

    pub fn fence(&mut self, order: MemOrder) {
        let bb = self.bb();
        self.fb.fence(self.mb, bb, order);
        self.attach_last_loc(bb);
    }

    // ---- Calls ----

    pub fn call(&mut self, callee: impl Into<Callee>, args: Vec<ValueId>) -> Option<ValueId> {
        let bb = self.bb();
        let v = self.fb.call(self.mb, bb, callee.into(), args);
        self.attach_last_loc(bb);
        v
    }

    pub fn call_multi(&mut self, callee: impl Into<Callee>, args: Vec<ValueId>) -> Vec<ValueId> {
        let bb = self.bb();
        let v = self.fb.call_multi(self.mb, bb, callee.into(), args);
        self.attach_last_loc(bb);
        v
    }

    pub fn call_multi_with_attrs(
        &mut self,
        callee: impl Into<Callee>,
        args: Vec<ValueId>,
        arg_attrs: Vec<Option<ParamAttr>>,
    ) -> Vec<ValueId> {
        let bb = self.bb();
        let v = self
            .fb
            .call_multi_with_attrs(self.mb, bb, callee.into(), args, arg_attrs);
        self.attach_last_loc(bb);
        v
    }

    pub fn call_indirect(
        &mut self,
        callee_ptr: ValueId,
        param_tys: Vec<Type>,
        ret_tys: Vec<Type>,
        args: Vec<ValueId>,
    ) -> Vec<ValueId> {
        let bb = self.bb();
        let v = self
            .fb
            .call_indirect(self.mb, bb, callee_ptr, param_tys, ret_tys, args);
        self.attach_last_loc(bb);
        v
    }

    pub fn call_indirect_with_attrs(
        &mut self,
        callee_ptr: ValueId,
        param_tys: Vec<Type>,
        param_attrs: Vec<Option<ParamAttr>>,
        ret_tys: Vec<Type>,
        args: Vec<ValueId>,
    ) -> Vec<ValueId> {
        let bb = self.bb();
        let v = self.fb.call_indirect_with_attrs(
            self.mb,
            bb,
            callee_ptr,
            param_tys,
            param_attrs,
            ret_tys,
            args,
        );
        self.attach_last_loc(bb);
        v
    }

    // ---- SoA, Streams & Scoped Regions ----

    pub fn soa_alloc(&mut self, schema: SoaId, count: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.soa_alloc(self.mb, bb, schema, count);
        self.attach_last_loc(bb);
        v
    }

    pub fn soa_alloc_with(
        &mut self,
        schema: SoaId,
        count: ValueId,
        allocator: Option<ValueId>,
    ) -> ValueId {
        let bb = self.bb();
        let v = self
            .fb
            .soa_alloc_with(self.mb, bb, schema, count, allocator);
        self.attach_last_loc(bb);
        v
    }

    pub fn soa_free(&mut self, table: ValueId) {
        let bb = self.bb();
        self.fb.soa_free(self.mb, bb, table);
        self.attach_last_loc(bb);
    }

    pub fn soa_free_with(&mut self, table: ValueId, deallocator: Option<ValueId>) {
        let bb = self.bb();
        self.fb.soa_free_with(self.mb, bb, table, deallocator);
        self.attach_last_loc(bb);
    }

    pub fn soa_load(
        &mut self,
        schema: SoaId,
        field: u32,
        table: ValueId,
        index: ValueId,
    ) -> ValueId {
        let bb = self.bb();
        let v = self.fb.soa_load(self.mb, bb, schema, field, table, index);
        self.attach_last_loc(bb);
        v
    }

    pub fn soa_store(
        &mut self,
        schema: SoaId,
        field: u32,
        table: ValueId,
        index: ValueId,
        val: ValueId,
    ) {
        let bb = self.bb();
        self.fb
            .soa_store(self.mb, bb, schema, field, table, index, val);
        self.attach_last_loc(bb);
    }

    pub fn stream_slice(&mut self, elem: StreamElem, base: ValueId, len: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.stream_slice(self.mb, bb, elem, base, len);
        self.attach_last_loc(bb);
        v
    }

    pub fn stream_soa(
        &mut self,
        schema: SoaId,
        field: u32,
        table: ValueId,
        len: ValueId,
    ) -> ValueId {
        let bb = self.bb();
        let v = self.fb.stream_soa(self.mb, bb, schema, field, table, len);
        self.attach_last_loc(bb);
        v
    }

    pub fn stream_range(&mut self, start: ValueId, end: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.stream_range(self.mb, bb, start, end);
        self.attach_last_loc(bb);
        v
    }

    pub fn stream_map(&mut self, stream: ValueId, func: FuncId, env: Vec<ValueId>) -> ValueId {
        let bb = self.bb();
        let v = self.fb.stream_map_env(self.mb, bb, stream, func, env);
        self.attach_last_loc(bb);
        v
    }

    pub fn stream_filter(&mut self, stream: ValueId, pred: FuncId, env: Vec<ValueId>) -> ValueId {
        let bb = self.bb();
        let v = self.fb.stream_filter_env(self.mb, bb, stream, pred, env);
        self.attach_last_loc(bb);
        v
    }

    pub fn stream_reduce(
        &mut self,
        stream: ValueId,
        init: ValueId,
        func: FuncId,
        env: Vec<ValueId>,
    ) -> ValueId {
        let bb = self.bb();
        let v = self
            .fb
            .stream_reduce_env(self.mb, bb, stream, init, func, env);
        self.attach_last_loc(bb);
        v
    }

    pub fn stream_count_eq(&mut self, stream: ValueId, needle: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.stream_count_eq(self.mb, bb, stream, needle);
        self.attach_last_loc(bb);
        v
    }

    pub fn stream_find_eq(&mut self, stream: ValueId, needle: ValueId) -> ValueId {
        let bb = self.bb();
        let v = self.fb.stream_find_eq(self.mb, bb, stream, needle);
        self.attach_last_loc(bb);
        v
    }

    pub fn stream_find_any(&mut self, stream: ValueId, needles: Vec<ValueId>) -> ValueId {
        let bb = self.bb();
        let stream = self.ssa.resolve_val(stream);
        let needles = needles
            .into_iter()
            .map(|n| self.ssa.resolve_val(n))
            .collect();
        let v = self.fb.stream_find_any(self.mb, bb, stream, needles);
        self.attach_last_loc(bb);
        v
    }

    pub fn memcmp(&mut self, lhs: ValueId, rhs: ValueId, len: ValueId) -> ValueId {
        let bb = self.bb();
        let lhs = self.ssa.resolve_val(lhs);
        let rhs = self.ssa.resolve_val(rhs);
        let len = self.ssa.resolve_val(len);
        let v = self.fb.memcmp(self.mb, bb, lhs, rhs, len);
        self.attach_last_loc(bb);
        v
    }

    pub fn memeq(&mut self, lhs: ValueId, rhs: ValueId, len: ValueId) -> ValueId {
        let bb = self.bb();
        let lhs = self.ssa.resolve_val(lhs);
        let rhs = self.ssa.resolve_val(rhs);
        let len = self.ssa.resolve_val(len);
        let v = self.fb.memeq(self.mb, bb, lhs, rhs, len);
        self.attach_last_loc(bb);
        v
    }

    pub fn region_enter(&mut self) -> ValueId {
        let bb = self.bb();
        let v = self.fb.region_enter(self.mb, bb);
        self.attach_last_loc(bb);
        v
    }

    /// Enters a lexical scoped region backed by custom overflow chunk allocator
    /// `(u64 /*align*/, u64 /*size*/) -> ptr` and deallocator `(ptr) -> void` function pointers
    /// (falling back to libc `malloc`/`free` if null at runtime).
    pub fn region_enter_with_allocator(
        &mut self,
        allocator: ValueId,
        deallocator: ValueId,
    ) -> ValueId {
        let bb = self.bb();
        let allocator = self.ssa.resolve_val(allocator);
        let deallocator = self.ssa.resolve_val(deallocator);
        let v = self
            .fb
            .region_enter_with(self.mb, bb, Some(allocator), Some(deallocator));
        self.attach_last_loc(bb);
        v
    }

    pub fn region_alloc(&mut self, region: ValueId, size: ValueId, align: u32) -> ValueId {
        let bb = self.bb();
        let v = self.fb.region_alloc(self.mb, bb, region, size, align);
        self.attach_last_loc(bb);
        v
    }

    pub fn region_exit(&mut self, region: ValueId) {
        let bb = self.bb();
        self.fb.region_exit(self.mb, bb, region);
        self.attach_last_loc(bb);
    }

    // ---- Terminators ----

    pub fn terminate(&mut self, mut term: Term) {
        let bb = self.bb();
        term.visit_uses_mut(|v| *v = self.ssa.resolve_val(*v));
        self.fb.terminate(self.mb, bb, term);
        self.mb.func_mut(self.fb.func_id).blocks[bb.0 as usize].term_loc = self.current_loc.clone();
    }

    pub fn br(&mut self, target: BlockId, args: Vec<ValueId>) {
        self.terminate(Term::Br(BranchTarget {
            block: target,
            args,
        }));
    }

    /// Attaches LLVM `!llvm.loop.*` optimization hints to the current block's `br` / `br_if` terminator.
    pub fn set_loop_hint(&mut self, hint: LoopHint) {
        let bb = self.bb();
        self.fb.set_loop_hint(self.mb, bb, Some(hint));
    }

    /// Attaches a `[likely]` / `[unlikely]` branch-weight hint to the current block's `br_if` terminator.
    pub fn set_branch_hint(&mut self, hint: BranchHint) {
        let bb = self.bb();
        self.fb.set_branch_hint(self.mb, bb, Some(hint));
    }

    /// Emits `br_if` marked `[likely]` (true branch is hot, false branch is cold).
    pub fn br_if_likely(
        &mut self,
        cond: ValueId,
        then_block: BlockId,
        then_args: Vec<ValueId>,
        else_block: BlockId,
        else_args: Vec<ValueId>,
    ) {
        self.set_branch_hint(BranchHint::Likely);
        self.br_if(cond, then_block, then_args, else_block, else_args);
    }

    /// Emits `br_if` marked `[unlikely]` (true branch is cold, false branch is hot).
    pub fn br_if_unlikely(
        &mut self,
        cond: ValueId,
        then_block: BlockId,
        then_args: Vec<ValueId>,
        else_block: BlockId,
        else_args: Vec<ValueId>,
    ) {
        self.set_branch_hint(BranchHint::Unlikely);
        self.br_if(cond, then_block, then_args, else_block, else_args);
    }

    pub fn br_if(
        &mut self,
        cond: ValueId,
        then_block: BlockId,
        then_args: Vec<ValueId>,
        else_block: BlockId,
        else_args: Vec<ValueId>,
    ) {
        self.terminate(Term::BrIf {
            cond,
            then_target: BranchTarget {
                block: then_block,
                args: then_args,
            },
            else_target: BranchTarget {
                block: else_block,
                args: else_args,
            },
        });
    }

    pub fn switch<T: Into<BranchTarget>>(
        &mut self,
        scrutinee: ValueId,
        default: impl Into<BranchTarget>,
        cases: impl IntoIterator<Item = (i64, T)>,
    ) {
        self.terminate(Term::Switch {
            scrutinee,
            default: default.into(),
            cases: cases.into_iter().map(|(k, t)| (k, t.into())).collect(),
        });
    }

    pub fn ret(&mut self, val: ValueId) {
        self.terminate(Term::Ret(vec![val]));
    }

    pub fn ret_void(&mut self) {
        self.terminate(Term::Ret(Vec::new()));
    }

    pub fn ret_multi(&mut self, vals: Vec<ValueId>) {
        self.terminate(Term::Ret(vals));
    }

    pub fn trap(&mut self, message: impl Into<String>) {
        let loc = self.current_loc.clone();
        self.terminate(Term::Trap {
            message: message.into(),
            loc,
        });
    }

    pub fn unreachable(&mut self) {
        self.terminate(Term::Unreachable);
    }

    pub fn tail_call(&mut self, callee: impl Into<Callee>, args: Vec<ValueId>) {
        self.terminate(Term::TailCall {
            callee: callee.into(),
            args,
        });
    }

    pub fn tail_call_indirect(
        &mut self,
        callee_ptr: ValueId,
        param_tys: Vec<Type>,
        ret_tys: Vec<Type>,
        args: Vec<ValueId>,
    ) {
        self.terminate(Term::TailCallIndirect {
            callee_ptr,
            param_tys,
            ret_tys,
            args,
        });
    }
}

impl Drop for IrBuilder<'_> {
    fn drop(&mut self) {
        if !self.sealed && !std::thread::panicking() {
            if let Err(err) = self.ssa.seal_all_blocks(self.mb) {
                self.mb
                    .func_mut(self.fb.func_id)
                    .deferred_ssa_errors
                    .push(err.to_string());
            }
        }
    }
}
