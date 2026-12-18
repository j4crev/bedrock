use bedrock_sdk::{Diagnostic, Span};

use crate::ast::{
    BinOp, EnumDecl, EnumVariant, Expr, ExternDecl, FnDecl, Item, MatchArm, Stmt, StructDecl,
    TypeName,
};
use crate::lexer::{SpannedTok, Tok};

pub struct Parser {
    toks: Vec<SpannedTok>,
    pos: usize,
}

impl Parser {
    pub fn new(toks: Vec<SpannedTok>) -> Self {
        Self { toks, pos: 0 }
    }

    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }

    fn peek_at(&self, offset: usize) -> &Tok {
        let idx = (self.pos + offset).min(self.toks.len() - 1);
        &self.toks[idx].tok
    }

    fn span(&self) -> Span {
        self.toks[self.pos].span
    }

    fn bump(&mut self) -> SpannedTok {
        let t = self.toks[self.pos].clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn expect(&mut self, want: Tok) -> Result<Span, Diagnostic> {
        let got = self.bump();
        if got.tok == want {
            Ok(got.span)
        } else {
            Err(
                Diagnostic::error(format!("expected `{want:?}`, got `{:?}`", got.tok))
                    .with_span(got.span),
            )
        }
    }

    fn ident(&mut self) -> Result<(String, Span), Diagnostic> {
        let got = self.bump();
        match got.tok {
            Tok::Ident(s) => Ok((s, got.span)),
            other => Err(
                Diagnostic::error(format!("expected identifier, got `{other:?}`"))
                    .with_span(got.span),
            ),
        }
    }

    fn parse_type(&mut self) -> Result<TypeName, Diagnostic> {
        let (name, _) = self.ident()?;
        Ok(match name.as_str() {
            "i64" => TypeName::I64,
            "f64" => TypeName::F64,
            "bool" => TypeName::Bool,
            "void" => TypeName::Void,
            _ => TypeName::Named(name),
        })
    }

    pub fn parse_program(&mut self) -> Result<Vec<Item>, Diagnostic> {
        let mut items = Vec::new();
        while *self.peek() != Tok::Eof {
            match self.peek() {
                Tok::Struct => items.push(Item::Struct(self.parse_struct()?)),
                Tok::Enum => items.push(Item::Enum(self.parse_enum()?)),
                Tok::Extern => items.push(Item::Extern(self.parse_extern()?)),
                Tok::Export => {
                    self.bump();
                    items.push(Item::Fn(self.parse_fn(true)?));
                }
                Tok::Fn => items.push(Item::Fn(self.parse_fn(false)?)),
                other => {
                    return Err(Diagnostic::error(format!(
                        "expected top-level `struct`, `enum`, `extern`, `export`, or `fn`, got `{other:?}`"
                    ))
                    .with_span(self.span()));
                }
            }
        }
        Ok(items)
    }

    fn parse_struct(&mut self) -> Result<StructDecl, Diagnostic> {
        let span = self.expect(Tok::Struct)?;
        let (name, _) = self.ident()?;
        self.expect(Tok::LBrace)?;
        let mut fields = Vec::new();
        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            let (fname, _) = self.ident()?;
            self.expect(Tok::Colon)?;
            let fty = self.parse_type()?;
            fields.push((fname, fty));
            if *self.peek() == Tok::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(Tok::RBrace)?;
        Ok(StructDecl { name, fields, span })
    }

    fn parse_enum(&mut self) -> Result<EnumDecl, Diagnostic> {
        let span = self.expect(Tok::Enum)?;
        let (name, _) = self.ident()?;
        self.expect(Tok::LBrace)?;
        let mut variants = Vec::new();
        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            let (vname, _) = self.ident()?;
            let mut payload = Vec::new();
            if *self.peek() == Tok::LParen {
                self.bump();
                while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
                    payload.push(self.parse_type()?);
                    if *self.peek() == Tok::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(Tok::RParen)?;
            }
            variants.push(EnumVariant {
                name: vname,
                payload,
            });
            if *self.peek() == Tok::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(Tok::RBrace)?;
        Ok(EnumDecl {
            name,
            variants,
            span,
        })
    }

    fn parse_extern(&mut self) -> Result<ExternDecl, Diagnostic> {
        let span = self.expect(Tok::Extern)?;
        self.expect(Tok::Fn)?;
        let (name, _) = self.ident()?;
        self.expect(Tok::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            let (pname, _) = self.ident()?;
            self.expect(Tok::Colon)?;
            let pty = self.parse_type()?;
            params.push((pname, pty));
            if *self.peek() == Tok::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(Tok::RParen)?;
        let ret = if *self.peek() == Tok::Arrow {
            self.bump();
            self.parse_type()?
        } else {
            TypeName::Void
        };
        self.expect(Tok::Semi)?;
        Ok(ExternDecl {
            name,
            params,
            ret,
            span,
        })
    }

    fn parse_fn(&mut self, exported: bool) -> Result<FnDecl, Diagnostic> {
        let span = self.expect(Tok::Fn)?;
        let (name, _) = self.ident()?;
        let type_param = if *self.peek() == Tok::Lt {
            self.bump();
            let (tp, _) = self.ident()?;
            self.expect(Tok::Gt)?;
            Some(tp)
        } else {
            None
        };
        self.expect(Tok::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            let (pname, _) = self.ident()?;
            self.expect(Tok::Colon)?;
            let pty = self.parse_type()?;
            params.push((pname, pty));
            if *self.peek() == Tok::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(Tok::RParen)?;
        let ret = if *self.peek() == Tok::Arrow {
            self.bump();
            self.parse_type()?
        } else {
            TypeName::Void
        };
        let body = self.parse_block()?;
        Ok(FnDecl {
            name,
            exported,
            type_param,
            params,
            ret,
            body,
            span,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, Diagnostic> {
        self.expect(Tok::LBrace)?;
        let mut stmts = Vec::new();
        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(Tok::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, Diagnostic> {
        let sp = self.span();
        match self.peek() {
            Tok::Let => {
                self.bump();
                let (name, _) = self.ident()?;
                let ty = if *self.peek() == Tok::Colon {
                    self.bump();
                    Some(self.parse_type()?)
                } else {
                    None
                };
                self.expect(Tok::Eq)?;
                let init = self.parse_expr()?;
                self.expect(Tok::Semi)?;
                Ok(Stmt::Let {
                    name,
                    ty,
                    init,
                    span: sp,
                })
            }
            Tok::If => {
                self.bump();
                let cond = self.parse_expr()?;
                let then_body = self.parse_block()?;
                let else_body = if *self.peek() == Tok::Else {
                    self.bump();
                    if *self.peek() == Tok::If {
                        vec![self.parse_stmt()?]
                    } else {
                        self.parse_block()?
                    }
                } else {
                    Vec::new()
                };
                Ok(Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    span: sp,
                })
            }
            Tok::While => {
                self.bump();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::While {
                    cond,
                    body,
                    span: sp,
                })
            }
            Tok::Match => {
                self.bump();
                let scrutinee = self.parse_expr()?;
                self.expect(Tok::LBrace)?;
                let mut arms = Vec::new();
                while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                    let arm_sp = self.span();
                    let (mut vname, _) = self.ident()?;
                    if *self.peek() == Tok::ColonColon {
                        self.bump();
                        let (v2, _) = self.ident()?;
                        vname = v2;
                    }
                    let mut bindings = Vec::new();
                    if *self.peek() == Tok::LParen {
                        self.bump();
                        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
                            bindings.push(self.ident()?.0);
                            if *self.peek() == Tok::Comma {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                        self.expect(Tok::RParen)?;
                    }
                    self.expect(Tok::FatArrow)?;
                    let body = if *self.peek() == Tok::LBrace {
                        self.parse_block()?
                    } else {
                        let e = self.parse_expr()?;
                        let esp = e.span();
                        if *self.peek() == Tok::Comma {
                            self.bump();
                        }
                        vec![Stmt::Expr { expr: e, span: esp }]
                    };
                    if *self.peek() == Tok::Comma {
                        self.bump();
                    }
                    arms.push(MatchArm {
                        variant: vname,
                        bindings,
                        body,
                        span: arm_sp,
                    });
                }
                self.expect(Tok::RBrace)?;
                Ok(Stmt::Match {
                    scrutinee,
                    arms,
                    span: sp,
                })
            }
            Tok::Return => {
                self.bump();
                let value = if *self.peek() == Tok::Semi {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect(Tok::Semi)?;
                Ok(Stmt::Return { value, span: sp })
            }
            Tok::Ident(_) if *self.peek_at(1) == Tok::Eq => {
                let (name, _) = self.ident()?;
                self.bump(); // `=`
                let value = self.parse_expr()?;
                self.expect(Tok::Semi)?;
                Ok(Stmt::Assign {
                    name,
                    field: None,
                    value,
                    span: sp,
                })
            }
            Tok::Ident(_)
                if *self.peek_at(1) == Tok::Dot
                    && matches!(self.peek_at(2), Tok::Ident(_))
                    && *self.peek_at(3) == Tok::Eq =>
            {
                let (name, _) = self.ident()?;
                self.bump(); // `.`
                let (field, _) = self.ident()?;
                self.bump(); // `=`
                let value = self.parse_expr()?;
                self.expect(Tok::Semi)?;
                Ok(Stmt::Assign {
                    name,
                    field: Some(field),
                    value,
                    span: sp,
                })
            }
            _ => {
                let expr = self.parse_expr()?;
                self.expect(Tok::Semi)?;
                Ok(Stmt::Expr { expr, span: sp })
            }
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, Diagnostic> {
        self.parse_cmp()
    }

    fn parse_cmp(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                Tok::EqEq => BinOp::Eq,
                Tok::BangEq => BinOp::Ne,
                _ => break,
            };
            let sp = self.bump().span;
            let rhs = self.parse_add()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs), sp);
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            let sp = self.bump().span;
            let rhs = self.parse_mul()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs), sp);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                _ => break,
            };
            let sp = self.bump().span;
            let rhs = self.parse_unary()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs), sp);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, Diagnostic> {
        if *self.peek() == Tok::Minus {
            let sp = self.bump().span;
            let inner = self.parse_unary()?;
            return Ok(Expr::Neg(Box::new(inner), sp));
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, Diagnostic> {
        let mut expr = self.parse_atom()?;
        while *self.peek() == Tok::Dot {
            let sp = self.bump().span;
            let (field, _) = self.ident()?;
            expr = Expr::Field {
                base: Box::new(expr),
                field,
                span: sp,
            };
        }
        Ok(expr)
    }

    fn parse_atom(&mut self) -> Result<Expr, Diagnostic> {
        let tok = self.bump();
        match tok.tok {
            Tok::Int(v) => Ok(Expr::Int(v, tok.span)),
            Tok::Float(v) => Ok(Expr::Float(v, tok.span)),
            Tok::True => Ok(Expr::Bool(true, tok.span)),
            Tok::False => Ok(Expr::Bool(false, tok.span)),
            Tok::Str(s) => Ok(Expr::Str(s, tok.span)),
            Tok::LParen => {
                let e = self.parse_expr()?;
                self.expect(Tok::RParen)?;
                Ok(e)
            }
            Tok::Ident(name) => {
                // `Enum::Variant(...)` or `Enum::Variant`
                if *self.peek() == Tok::ColonColon {
                    self.bump();
                    let (variant, _) = self.ident()?;
                    let mut args = Vec::new();
                    if *self.peek() == Tok::LParen {
                        self.bump();
                        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
                            args.push(self.parse_expr()?);
                            if *self.peek() == Tok::Comma {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                        self.expect(Tok::RParen)?;
                    }
                    return Ok(Expr::EnumLit {
                        enum_name: name,
                        variant,
                        args,
                        span: tok.span,
                    });
                }
                // Generic call `foo::<T>(...)` or `foo<T>(...)` when unambiguous (`Ident < Ident > (`)
                if *self.peek() == Tok::Lt
                    && matches!(self.peek_at(1), Tok::Ident(_))
                    && *self.peek_at(2) == Tok::Gt
                    && *self.peek_at(3) == Tok::LParen
                {
                    self.bump(); // `<`
                    let targ = self.parse_type()?;
                    self.expect(Tok::Gt)?;
                    let args = self.parse_call_args()?;
                    return Ok(Expr::Call {
                        name,
                        type_arg: Some(targ),
                        args,
                        span: tok.span,
                    });
                }
                // Regular call `foo(...)`
                if *self.peek() == Tok::LParen {
                    let args = self.parse_call_args()?;
                    return Ok(Expr::Call {
                        name,
                        type_arg: None,
                        args,
                        span: tok.span,
                    });
                }
                // Struct literal `Point { x: 1, y: 2 }` (only when `{ ident :` follows!)
                if *self.peek() == Tok::LBrace
                    && matches!(self.peek_at(1), Tok::Ident(_))
                    && *self.peek_at(2) == Tok::Colon
                {
                    self.bump(); // `{`
                    let mut fields = Vec::new();
                    while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                        let (fname, _) = self.ident()?;
                        self.expect(Tok::Colon)?;
                        let val = self.parse_expr()?;
                        fields.push((fname, val));
                        if *self.peek() == Tok::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(Tok::RBrace)?;
                    return Ok(Expr::StructLit {
                        name,
                        fields,
                        span: tok.span,
                    });
                }
                Ok(Expr::Var(name, tok.span))
            }
            other => Err(Diagnostic::error(format!(
                "unexpected token `{other:?}` in expression"
            ))
            .with_span(tok.span)),
        }
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>, Diagnostic> {
        self.expect(Tok::LParen)?;
        let mut args = Vec::new();
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            args.push(self.parse_expr()?);
            if *self.peek() == Tok::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(Tok::RParen)?;
        Ok(args)
    }
}
