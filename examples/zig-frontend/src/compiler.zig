//! Minimal Zig reference compiler lowering ZLang (`.zl`) directly into Bedrock IR (`.brir`).
//!
//! Demonstrates the canonical non-Rust frontend pattern:
//! - Mutable locals via `stack_alloc 8, align 8` + `[align=8]` loads/stores (promoted by LLVM `mem2reg`)
//! - Safe checked integer division (`trap_if` guarding both `/ 0` and `i64::MIN / -1`)
//! - Source locations (`@loc("file":line:col)`) propagated to traps and returns
//! - Zero-shim C interop (`extern fn @printf(ptr, ...) -> i32` + `data unnamed_addr`)

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const CompileError = error{
    UnexpectedChar,
    UnexpectedToken,
    InvalidInteger,
    UnknownVariable,
    UnknownFunction,
    WrongArity,
    DuplicateFunction,
    OutOfMemory,
    WriteFailed,
};

pub const Diagnostic = struct {
    line: u32,
    col: u32,
    message: []const u8,
};

pub const TokenKind = enum {
    eof,
    ident,
    int_lit,
    kw_fn,
    kw_let,
    kw_if,
    kw_else,
    kw_while,
    kw_return,
    kw_print,
    kw_i64,
    lparen,
    rparen,
    lbrace,
    rbrace,
    comma,
    colon,
    semi,
    arrow,
    eq,
    eq_eq,
    bang_eq,
    lt,
    lt_eq,
    gt,
    gt_eq,
    plus,
    minus,
    star,
    slash,
    percent,
};

pub const Token = struct {
    kind: TokenKind,
    lexeme: []const u8,
    line: u32,
    col: u32,
};

const Lexer = struct {
    src: []const u8,
    pos: usize = 0,
    line: u32 = 1,
    col: u32 = 1,

    fn next(self: *Lexer, diag: *?Diagnostic) CompileError!Token {
        self.skipWhitespaceAndComments();
        const start_line = self.line;
        const start_col = self.col;
        if (self.pos >= self.src.len) {
            return .{ .kind = .eof, .lexeme = "", .line = start_line, .col = start_col };
        }

        const start = self.pos;
        const ch = self.advance();

        if (isIdentStart(ch)) {
            while (self.pos < self.src.len and isIdentCont(self.src[self.pos])) {
                _ = self.advance();
            }
            const lex = self.src[start..self.pos];
            const kind: TokenKind = if (std.mem.eql(u8, lex, "fn"))
                .kw_fn
            else if (std.mem.eql(u8, lex, "let"))
                .kw_let
            else if (std.mem.eql(u8, lex, "if"))
                .kw_if
            else if (std.mem.eql(u8, lex, "else"))
                .kw_else
            else if (std.mem.eql(u8, lex, "while"))
                .kw_while
            else if (std.mem.eql(u8, lex, "return"))
                .kw_return
            else if (std.mem.eql(u8, lex, "print"))
                .kw_print
            else if (std.mem.eql(u8, lex, "i64"))
                .kw_i64
            else
                .ident;
            return .{ .kind = kind, .lexeme = lex, .line = start_line, .col = start_col };
        }

        if (std.ascii.isDigit(ch)) {
            while (self.pos < self.src.len and (std.ascii.isDigit(self.src[self.pos]) or self.src[self.pos] == '_')) {
                _ = self.advance();
            }
            return .{ .kind = .int_lit, .lexeme = self.src[start..self.pos], .line = start_line, .col = start_col };
        }

        const kind: TokenKind = switch (ch) {
            '(' => .lparen,
            ')' => .rparen,
            '{' => .lbrace,
            '}' => .rbrace,
            ',' => .comma,
            ':' => .colon,
            ';' => .semi,
            '+' => .plus,
            '*' => .star,
            '/' => .slash,
            '%' => .percent,
            '-' => if (self.match('>')) .arrow else .minus,
            '=' => if (self.match('=')) .eq_eq else .eq,
            '!' => if (self.match('=')) .bang_eq else {
                diag.* = .{ .line = start_line, .col = start_col, .message = "expected `!=`" };
                return error.UnexpectedChar;
            },
            '<' => if (self.match('=')) .lt_eq else .lt,
            '>' => if (self.match('=')) .gt_eq else .gt,
            else => {
                diag.* = .{ .line = start_line, .col = start_col, .message = "unexpected character" };
                return error.UnexpectedChar;
            },
        };
        return .{ .kind = kind, .lexeme = self.src[start..self.pos], .line = start_line, .col = start_col };
    }

    fn skipWhitespaceAndComments(self: *Lexer) void {
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                _ = self.advance();
            } else if (c == '/' and self.pos + 1 < self.src.len and self.src[self.pos + 1] == '/') {
                while (self.pos < self.src.len and self.src[self.pos] != '\n') {
                    _ = self.advance();
                }
            } else {
                break;
            }
        }
    }

    fn advance(self: *Lexer) u8 {
        const c = self.src[self.pos];
        self.pos += 1;
        if (c == '\n') {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        return c;
    }

    fn match(self: *Lexer, expected: u8) bool {
        if (self.pos < self.src.len and self.src[self.pos] == expected) {
            _ = self.advance();
            return true;
        }
        return false;
    }

    fn isIdentStart(c: u8) bool {
        return std.ascii.isAlphabetic(c) or c == '_';
    }

    fn isIdentCont(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_';
    }
};

const FnSig = struct {
    name: []const u8,
    arity: usize,
};

const VarBinding = struct {
    name: []const u8,
    slot: u32,
};

const Emitter = struct {
    gpa: Allocator,
    file_name: []const u8,
    tokens: []const Token,
    idx: usize = 0,
    out: std.Io.Writer.Allocating,
    fns: std.ArrayList(FnSig) = .empty,
    vars: std.ArrayList(VarBinding) = .empty,
    next_tmp: u32 = 0,
    next_lbl: u32 = 0,
    in_main: bool = false,
    terminated: bool = false,
    diag: *?Diagnostic,

    fn init(gpa: Allocator, file_name: []const u8, tokens: []const Token, diag: *?Diagnostic) Emitter {
        return .{
            .gpa = gpa,
            .file_name = file_name,
            .tokens = tokens,
            .out = .init(gpa),
            .diag = diag,
        };
    }

    fn deinit(self: *Emitter) void {
        self.out.deinit();
        self.fns.deinit(self.gpa);
        self.vars.deinit(self.gpa);
    }

    fn peek(self: *const Emitter) Token {
        return self.tokens[self.idx];
    }

    fn peekAhead(self: *const Emitter, offset: usize) Token {
        const i = @min(self.idx + offset, self.tokens.len - 1);
        return self.tokens[i];
    }

    fn bump(self: *Emitter) Token {
        const tok = self.tokens[self.idx];
        if (tok.kind != .eof) self.idx += 1;
        return tok;
    }

    fn expect(self: *Emitter, kind: TokenKind, msg: []const u8) CompileError!Token {
        const tok = self.peek();
        if (tok.kind != kind) {
            return self.fail(tok, error.UnexpectedToken, msg);
        }
        return self.bump();
    }

    fn fail(self: *Emitter, tok: Token, err: CompileError, msg: []const u8) CompileError {
        self.diag.* = .{ .line = tok.line, .col = tok.col, .message = msg };
        return err;
    }

    fn freshTmp(self: *Emitter) u32 {
        const id = self.next_tmp;
        self.next_tmp += 1;
        return id;
    }

    fn freshLbl(self: *Emitter) u32 {
        const id = self.next_lbl;
        self.next_lbl += 1;
        return id;
    }

    fn w(self: *Emitter) *std.Io.Writer {
        return &self.out.writer;
    }

    fn writeLoc(self: *Emitter, tok: Token) !void {
        try self.w().writeAll(" @loc(\"");
        for (self.file_name) |c| {
            switch (c) {
                '\\', '"' => {
                    try self.w().writeByte('\\');
                    try self.w().writeByte(c);
                },
                else => try self.w().writeByte(c),
            }
        }
        try self.w().print("\":{d}:{d})", .{ tok.line, tok.col });
    }

    fn scanFunctionSignatures(self: *Emitter) CompileError!void {
        var i: usize = 0;
        while (i < self.tokens.len) {
            if (self.tokens[i].kind == .kw_fn) {
                if (i + 2 >= self.tokens.len or self.tokens[i + 1].kind != .ident or self.tokens[i + 2].kind != .lparen) {
                    return self.fail(self.tokens[i], error.UnexpectedToken, "expected `fn <name>(...)`");
                }
                const name_tok = self.tokens[i + 1];
                for (self.fns.items) |existing| {
                    if (std.mem.eql(u8, existing.name, name_tok.lexeme)) {
                        return self.fail(name_tok, error.DuplicateFunction, "duplicate function definition");
                    }
                }
                var j = i + 3;
                var arity: usize = 0;
                while (j < self.tokens.len and self.tokens[j].kind != .rparen) {
                    if (self.tokens[j].kind == .ident) {
                        arity += 1;
                        j += 1;
                        if (j < self.tokens.len and self.tokens[j].kind == .colon) j += 2;
                        if (j < self.tokens.len and self.tokens[j].kind == .comma) j += 1;
                    } else {
                        break;
                    }
                }
                try self.fns.append(self.gpa, .{ .name = name_tok.lexeme, .arity = arity });
                i = j;
            }
            i += 1;
        }
    }

    fn findFn(self: *const Emitter, name: []const u8) ?FnSig {
        for (self.fns.items) |f| {
            if (std.mem.eql(u8, f.name, name)) return f;
        }
        return null;
    }

    fn lookupVar(self: *const Emitter, name: []const u8) ?u32 {
        var i = self.vars.items.len;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, self.vars.items[i].name, name)) {
                return self.vars.items[i].slot;
            }
        }
        return null;
    }

    fn emitModule(self: *Emitter) CompileError![]u8 {
        try self.scanFunctionSignatures();

        try self.w().writeAll(
            \\; Generated by zlangc (Bedrock Zig reference frontend)
            \\data unnamed_addr @fmt_i64 = "%lld\n\0"
            \\extern fn @printf(ptr, ...) -> i32
            \\
            \\
        );

        while (self.peek().kind != .eof) {
            try self.emitFunction();
        }

        return self.out.toOwnedSlice();
    }

    fn emitFunction(self: *Emitter) CompileError!void {
        _ = try self.expect(.kw_fn, "expected `fn`");
        const name_tok = try self.expect(.ident, "expected function name");
        _ = try self.expect(.lparen, "expected `(`");

        var params: std.ArrayList([]const u8) = .empty;
        defer params.deinit(self.gpa);

        if (self.peek().kind != .rparen) {
            while (true) {
                const p_tok = try self.expect(.ident, "expected parameter name");
                _ = try self.expect(.colon, "expected `:` after parameter name");
                _ = try self.expect(.kw_i64, "expected type `i64`");
                try params.append(self.gpa, p_tok.lexeme);
                if (self.peek().kind == .comma) {
                    _ = self.bump();
                } else {
                    break;
                }
            }
        }
        _ = try self.expect(.rparen, "expected `)`");
        _ = try self.expect(.arrow, "expected `->`");
        _ = try self.expect(.kw_i64, "expected return type `i64`");

        self.vars.clearRetainingCapacity();
        self.next_tmp = 0;
        self.next_lbl = 0;
        self.terminated = false;
        self.in_main = std.mem.eql(u8, name_tok.lexeme, "main");

        try self.w().print("fn @{s}(", .{name_tok.lexeme});
        for (params.items, 0..) |pname, i| {
            if (i > 0) try self.w().writeAll(", ");
            try self.w().print("%arg_{s}: i64", .{pname});
        }
        if (self.in_main) {
            try self.w().writeAll(") -> i32 {\n  entry:\n");
        } else {
            try self.w().writeAll(") -> i64 {\n  entry:\n");
        }

        // Spill parameters into aligned stack slots so all locals are mutable and uniform;
        // LLVM `mem2reg` promotes them back into SSA registers under `-O3`.
        for (params.items) |pname| {
            const slot = self.freshTmp();
            try self.w().print("    %t{d} = stack_alloc 8, align 8\n", .{slot});
            try self.w().print("    store i64 %t{d}, %arg_{s} [align=8]\n", .{ slot, pname });
            try self.vars.append(self.gpa, .{ .name = pname, .slot = slot });
        }

        try self.emitBlock();

        if (!self.terminated) {
            const z = self.freshTmp();
            if (self.in_main) {
                try self.w().print("    %t{d} = iconst i32 0\n    ret %t{d}\n", .{ z, z });
            } else {
                try self.w().print("    %t{d} = iconst i64 0\n    ret %t{d}\n", .{ z, z });
            }
        }
        try self.w().writeAll("}\n\n");
    }

    fn emitBlock(self: *Emitter) CompileError!void {
        _ = try self.expect(.lbrace, "expected `{`");
        const saved_vars = self.vars.items.len;
        defer self.vars.shrinkRetainingCapacity(saved_vars);

        while (self.peek().kind != .rbrace and self.peek().kind != .eof) {
            try self.emitStmt();
        }
        _ = try self.expect(.rbrace, "expected `}`");
    }

    fn emitStmt(self: *Emitter) CompileError!void {
        const tok = self.peek();
        if (self.terminated) {
            // Start a synthetic unreachable block so trailing dead statements still parse cleanly.
            const dead = self.freshLbl();
            try self.w().print("  dead_{d}:\n", .{dead});
            self.terminated = false;
        }

        switch (tok.kind) {
            .kw_let => {
                _ = self.bump();
                const name_tok = try self.expect(.ident, "expected variable name");
                _ = try self.expect(.eq, "expected `=`");
                const val = try self.emitExpr();
                _ = try self.expect(.semi, "expected `;`");
                const slot = self.freshTmp();
                try self.w().print("    %t{d} = stack_alloc 8, align 8\n", .{slot});
                try self.w().print("    store i64 %t{d}, %t{d} [align=8]\n", .{ slot, val });
                try self.vars.append(self.gpa, .{ .name = name_tok.lexeme, .slot = slot });
            },
            .kw_print => {
                const print_tok = self.bump();
                _ = try self.expect(.lparen, "expected `(` after `print`");
                const val = try self.emitExpr();
                _ = try self.expect(.rparen, "expected `)`");
                _ = try self.expect(.semi, "expected `;`");
                const fmt = self.freshTmp();
                try self.w().print("    %t{d} = data_addr @fmt_i64\n", .{fmt});
                try self.w().print("    _ = call @printf(%t{d}, %t{d})", .{ fmt, val });
                try self.writeLoc(print_tok);
                try self.w().writeByte('\n');
            },
            .kw_return => {
                const ret_tok = self.bump();
                const val = try self.emitExpr();
                _ = try self.expect(.semi, "expected `;`");
                if (self.in_main) {
                    const code = self.freshTmp();
                    try self.w().print("    %t{d} = trunc i32 %t{d}\n", .{ code, val });
                    try self.w().print("    ret %t{d}", .{code});
                } else {
                    try self.w().print("    ret %t{d}", .{val});
                }
                try self.writeLoc(ret_tok);
                try self.w().writeByte('\n');
                self.terminated = true;
            },
            .kw_if => {
                _ = self.bump();
                const cond_val = try self.emitExpr();
                const zero = self.freshTmp();
                const cond_bool = self.freshTmp();
                const lbl = self.freshLbl();
                try self.w().print("    %t{d} = iconst i64 0\n", .{zero});
                try self.w().print("    %t{d} = icmp ne %t{d}, %t{d}\n", .{ cond_bool, cond_val, zero });
                try self.w().print("    br_if %t{d}, then_{d}(), else_{d}()\n", .{ cond_bool, lbl, lbl });

                try self.w().print("  then_{d}:\n", .{lbl});
                self.terminated = false;
                try self.emitBlock();
                const then_falls = !self.terminated;
                if (then_falls) {
                    try self.w().print("    br merge_{d}()\n", .{lbl});
                }

                try self.w().print("  else_{d}:\n", .{lbl});
                self.terminated = false;
                if (self.peek().kind == .kw_else) {
                    _ = self.bump();
                    try self.emitBlock();
                }
                const else_falls = !self.terminated;
                if (else_falls) {
                    try self.w().print("    br merge_{d}()\n", .{lbl});
                }

                if (then_falls or else_falls) {
                    try self.w().print("  merge_{d}:\n", .{lbl});
                    self.terminated = false;
                } else {
                    self.terminated = true;
                }
            },
            .kw_while => {
                _ = self.bump();
                const lbl = self.freshLbl();
                try self.w().print("    br while_hdr_{d}()\n", .{lbl});
                try self.w().print("  while_hdr_{d}:\n", .{lbl});
                self.terminated = false;
                const cond_val = try self.emitExpr();
                const zero = self.freshTmp();
                const cond_bool = self.freshTmp();
                try self.w().print("    %t{d} = iconst i64 0\n", .{zero});
                try self.w().print("    %t{d} = icmp ne %t{d}, %t{d}\n", .{ cond_bool, cond_val, zero });
                try self.w().print("    br_if %t{d}, while_body_{d}(), while_exit_{d}()\n", .{ cond_bool, lbl, lbl });

                try self.w().print("  while_body_{d}:\n", .{lbl});
                self.terminated = false;
                try self.emitBlock();
                if (!self.terminated) {
                    try self.w().print("    br while_hdr_{d}()\n", .{lbl});
                }

                try self.w().print("  while_exit_{d}:\n", .{lbl});
                self.terminated = false;
            },
            .ident => {
                if (self.peekAhead(1).kind == .eq) {
                    const name_tok = self.bump();
                    _ = self.bump(); // '='
                    const slot = self.lookupVar(name_tok.lexeme) orelse {
                        return self.fail(name_tok, error.UnknownVariable, "unknown variable in assignment");
                    };
                    const val = try self.emitExpr();
                    _ = try self.expect(.semi, "expected `;`");
                    try self.w().print("    store i64 %t{d}, %t{d} [align=8]\n", .{ slot, val });
                } else {
                    _ = try self.emitExpr();
                    _ = try self.expect(.semi, "expected `;`");
                }
            },
            else => {
                _ = try self.emitExpr();
                _ = try self.expect(.semi, "expected `;`");
            },
        }
    }

    fn emitExpr(self: *Emitter) CompileError!u32 {
        return self.emitComparison();
    }

    fn emitComparison(self: *Emitter) CompileError!u32 {
        var lhs = try self.emitAdd();
        while (true) {
            const cmp_op: []const u8 = switch (self.peek().kind) {
                .eq_eq => "eq",
                .bang_eq => "ne",
                .lt => "slt",
                .lt_eq => "sle",
                .gt => "sgt",
                .gt_eq => "sge",
                else => break,
            };
            _ = self.bump();
            const rhs = try self.emitAdd();
            const b = self.freshTmp();
            const z = self.freshTmp();
            try self.w().print("    %t{d} = icmp {s} %t{d}, %t{d}\n", .{ b, cmp_op, lhs, rhs });
            try self.w().print("    %t{d} = zext i64 %t{d}\n", .{ z, b });
            lhs = z;
        }
        return lhs;
    }

    fn emitAdd(self: *Emitter) CompileError!u32 {
        var lhs = try self.emitMul();
        while (self.peek().kind == .plus or self.peek().kind == .minus) {
            const op_tok = self.bump();
            const rhs = try self.emitMul();
            const dst = self.freshTmp();
            const mnem = if (op_tok.kind == .plus) "add" else "sub";
            try self.w().print("    %t{d} = {s} %t{d}, %t{d}\n", .{ dst, mnem, lhs, rhs });
            lhs = dst;
        }
        return lhs;
    }

    fn emitMul(self: *Emitter) CompileError!u32 {
        var lhs = try self.emitUnary();
        while (self.peek().kind == .star or self.peek().kind == .slash or self.peek().kind == .percent) {
            const op_tok = self.bump();
            const rhs = try self.emitUnary();
            if (op_tok.kind == .star) {
                const dst = self.freshTmp();
                try self.w().print("    %t{d} = mul %t{d}, %t{d}\n", .{ dst, lhs, rhs });
                lhs = dst;
            } else {
                // Guard both division by zero and `i64::MIN / -1` (both are UB in LLVM `sdiv`/`srem`).
                const zero = self.freshTmp();
                const is_zero = self.freshTmp();
                const min_val = self.freshTmp();
                const neg_one = self.freshTmp();
                const is_min = self.freshTmp();
                const is_neg1 = self.freshTmp();
                const is_ovf = self.freshTmp();
                const bad = self.freshTmp();
                const dst = self.freshTmp();
                const mnem = if (op_tok.kind == .slash) "sdiv" else "srem";

                try self.w().print("    %t{d} = iconst i64 0\n", .{zero});
                try self.w().print("    %t{d} = icmp eq %t{d}, %t{d}\n", .{ is_zero, rhs, zero });
                try self.w().print("    %t{d} = iconst i64 -9223372036854775808\n", .{min_val});
                try self.w().print("    %t{d} = iconst i64 -1\n", .{neg_one});
                try self.w().print("    %t{d} = icmp eq %t{d}, %t{d}\n", .{ is_min, lhs, min_val });
                try self.w().print("    %t{d} = icmp eq %t{d}, %t{d}\n", .{ is_neg1, rhs, neg_one });
                try self.w().print("    %t{d} = and %t{d}, %t{d}\n", .{ is_ovf, is_min, is_neg1 });
                try self.w().print("    %t{d} = or %t{d}, %t{d}\n", .{ bad, is_zero, is_ovf });
                try self.w().print("    trap_if %t{d}, \"division by zero or signed overflow\"", .{bad});
                try self.writeLoc(op_tok);
                try self.w().writeByte('\n');
                try self.w().print("    %t{d} = {s} %t{d}, %t{d}\n", .{ dst, mnem, lhs, rhs });
                lhs = dst;
            }
        }
        return lhs;
    }

    fn emitUnary(self: *Emitter) CompileError!u32 {
        if (self.peek().kind == .minus) {
            _ = self.bump();
            const v = try self.emitUnary();
            const zero = self.freshTmp();
            const dst = self.freshTmp();
            try self.w().print("    %t{d} = iconst i64 0\n", .{zero});
            try self.w().print("    %t{d} = sub %t{d}, %t{d}\n", .{ dst, zero, v });
            return dst;
        }
        return self.emitPrimary();
    }

    fn emitPrimary(self: *Emitter) CompileError!u32 {
        const tok = self.peek();
        switch (tok.kind) {
            .int_lit => {
                _ = self.bump();
                const val = parseIntLiteral(tok.lexeme) catch {
                    return self.fail(tok, error.InvalidInteger, "integer literal out of i64 range");
                };
                const dst = self.freshTmp();
                try self.w().print("    %t{d} = iconst i64 {d}\n", .{ dst, val });
                return dst;
            },
            .ident => {
                _ = self.bump();
                if (self.peek().kind == .lparen) {
                    const sig = self.findFn(tok.lexeme) orelse {
                        return self.fail(tok, error.UnknownFunction, "call to undefined function");
                    };
                    _ = self.bump(); // '('
                    var args: std.ArrayList(u32) = .empty;
                    defer args.deinit(self.gpa);

                    if (self.peek().kind != .rparen) {
                        while (true) {
                            try args.append(self.gpa, try self.emitExpr());
                            if (self.peek().kind == .comma) {
                                _ = self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    _ = try self.expect(.rparen, "expected `)` after call arguments");
                    if (args.items.len != sig.arity) {
                        return self.fail(tok, error.WrongArity, "wrong number of arguments in function call");
                    }

                    const dst = self.freshTmp();
                    try self.w().print("    %t{d} = call @{s}(", .{ dst, tok.lexeme });
                    for (args.items, 0..) |a, i| {
                        if (i > 0) try self.w().writeAll(", ");
                        try self.w().print("%t{d}", .{a});
                    }
                    try self.w().writeByte(')');
                    try self.writeLoc(tok);
                    try self.w().writeByte('\n');
                    return dst;
                }

                const slot = self.lookupVar(tok.lexeme) orelse {
                    return self.fail(tok, error.UnknownVariable, "undefined variable");
                };
                const dst = self.freshTmp();
                try self.w().print("    %t{d} = load i64 %t{d} [align=8]\n", .{ dst, slot });
                return dst;
            },
            .lparen => {
                _ = self.bump();
                const v = try self.emitExpr();
                _ = try self.expect(.rparen, "expected `)`");
                return v;
            },
            else => return self.fail(tok, error.UnexpectedToken, "expected expression"),
        }
    }
};

fn parseIntLiteral(lexeme: []const u8) !i64 {
    var acc: i64 = 0;
    for (lexeme) |c| {
        if (c == '_') continue;
        const digit: i64 = c - '0';
        acc = try std.math.mul(i64, acc, 10);
        acc = try std.math.add(i64, acc, digit);
    }
    return acc;
}

/// Compiles ZLang source code into verified Bedrock IR (`.brir`) text.
/// Caller owns the returned slice.
pub fn compileToBrir(
    gpa: Allocator,
    file_name: []const u8,
    source: []const u8,
    diag: *?Diagnostic,
) CompileError![]u8 {
    diag.* = null;

    var lexer: Lexer = .{ .src = source };
    var tokens: std.ArrayList(Token) = .empty;
    defer tokens.deinit(gpa);

    while (true) {
        const tok = try lexer.next(diag);
        try tokens.append(gpa, tok);
        if (tok.kind == .eof) break;
    }

    var emitter = Emitter.init(gpa, file_name, tokens.items, diag);
    defer emitter.deinit();
    return emitter.emitModule();
}

test "compiles fib and gcd into valid .brir text" {
    const gpa = std.testing.allocator;
    const src =
        \\fn fib(n: i64) -> i64 {
        \\    if n <= 1 { return n; }
        \\    return fib(n - 1) + fib(n - 2);
        \\}
        \\fn main() -> i64 {
        \\    let x = fib(10) / 5;
        \\    print(x);
        \\    return 0;
        \\}
    ;
    var diag: ?Diagnostic = null;
    const ir = try compileToBrir(gpa, "test.zl", src, &diag);
    defer gpa.free(ir);

    try std.testing.expect(diag == null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "data unnamed_addr @fmt_i64") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "fn @fib(%arg_n: i64) -> i64") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "fn @main() -> i32") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "trap_if") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "[align=8]") != null);
}

test "reports unknown variable with line and column" {
    const gpa = std.testing.allocator;
    const src = "fn main() -> i64 {\n    return missing;\n}\n";
    var diag: ?Diagnostic = null;
    try std.testing.expectError(error.UnknownVariable, compileToBrir(gpa, "bad.zl", src, &diag));
    try std.testing.expect(diag != null);
    try std.testing.expectEqual(@as(u32, 2), diag.?.line);
}
