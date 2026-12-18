mod ast;
mod lexer;
mod lower;
mod parser;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};

use bedrock_sdk::ir::Module;
use bedrock_sdk::{
    compile_modules_with_stats, emit_ir_text, emit_llvm_text_with_config, BuildConfig, LtoMode,
    OptLevel, OutputKind, SourceMap,
};

fn usage() -> ! {
    eprintln!(
        "MiniLang compiler (`minilangc`) powered by Bedrock\n\n\
         Usage:\n  \
         minilangc run   <file.ml...> [-O0|-O2|-O3] [-g] [--lto=thin] [--cache-dir <dir>]\n  \
         minilangc build <file.ml...> [-o <out>] [-O0|-O2|-O3] [-g] [--lto=thin] [--cache-dir <dir>] [--emit-ir | --emit-llvm]"
    );
    process::exit(2);
}

fn compile_file(path: &Path) -> Result<(String, Module), String> {
    let src = fs::read_to_string(path)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let mut sm = SourceMap::new();
    let name = path.display().to_string();
    let fid = sm.add_file(&name, &src);
    let toks = lexer::lex(fid, &src).map_err(|d| d.render(&sm))?;
    let items = parser::Parser::new(toks)
        .parse_program()
        .map_err(|d| d.render(&sm))?;
    let module = lower::compile_items(&sm, &items).map_err(|d| d.render(&sm))?;
    module
        .verify()
        .map_err(|e| format!("IR verification failed for `{name}`: {e}"))?;
    let mod_stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("module")
        .to_string();
    Ok((mod_stem, module))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    let subcmd = args[0].as_str();
    if !matches!(subcmd, "run" | "build") {
        usage();
    }

    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut out_path: Option<PathBuf> = None;
    let mut opt_level = OptLevel::Speed;
    let mut debug_info = false;
    let mut lto = LtoMode::None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut emit_ir = false;
    let mut emit_llvm = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            "-O0" => opt_level = OptLevel::None,
            "-O1" => opt_level = OptLevel::O1,
            "-O2" => opt_level = OptLevel::O2,
            "-O3" => opt_level = OptLevel::Speed,
            "-Os" => opt_level = OptLevel::Size,
            "-g" => debug_info = true,
            "--lto=thin" => lto = LtoMode::Thin,
            "--cache-dir" => {
                i += 1;
                cache_dir = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            "--emit-ir" => emit_ir = true,
            "--emit-llvm" => emit_llvm = true,
            arg if arg.starts_with('-') => {
                eprintln!("unknown option `{arg}`");
                usage();
            }
            path => inputs.push(PathBuf::from(path)),
        }
        i += 1;
    }

    if inputs.is_empty() {
        eprintln!("error: at least one `.ml` source file is required");
        usage();
    }

    let mut compiled: Vec<(String, Module)> = Vec::with_capacity(inputs.len());
    for path in &inputs {
        match compile_file(path) {
            Ok(pair) => compiled.push(pair),
            Err(msg) => {
                eprint!("{msg}");
                process::exit(1);
            }
        }
    }

    let cfg = BuildConfig {
        optimize: opt_level.is_optimized(),
        opt_level: Some(opt_level),
        debug_info,
        lto,
        output_kind: OutputKind::Executable,
        cache_dir,
        ..BuildConfig::default()
    };

    if emit_ir {
        for (name, module) in &compiled {
            if compiled.len() > 1 {
                println!("; === module: {name} ===");
            }
            match emit_ir_text(module, cfg.should_optimize()) {
                Ok(ir) => print!("{ir}"),
                Err(e) => {
                    eprintln!("error emitting IR: {e}");
                    process::exit(1);
                }
            }
        }
        return;
    }

    if emit_llvm {
        for (name, module) in &compiled {
            if compiled.len() > 1 {
                println!("; === llvm module: {name} ===");
            }
            match emit_llvm_text_with_config(module, &cfg) {
                Ok(ll) => print!("{ll}"),
                Err(e) => {
                    eprintln!("error emitting LLVM IR: {e}");
                    process::exit(1);
                }
            }
        }
        return;
    }

    let mod_refs: Vec<(&str, &Module)> = compiled.iter().map(|(n, m)| (n.as_str(), m)).collect();

    if subcmd == "run" {
        let tmp_bin = std::env::temp_dir().join(format!("minilang_run_{}", process::id()));
        if let Err(e) = compile_modules_with_stats(&mod_refs, &tmp_bin, &cfg) {
            eprintln!("build failed: {e}");
            process::exit(1);
        }
        let status = Command::new(&tmp_bin).status().unwrap_or_else(|e| {
            eprintln!("failed to run binary: {e}");
            process::exit(1);
        });
        let _ = fs::remove_file(&tmp_bin);
        process::exit(status.code().unwrap_or(1));
    } else {
        let dest = out_path.unwrap_or_else(|| PathBuf::from("a.out"));
        match compile_modules_with_stats(&mod_refs, &dest, &cfg) {
            Ok(stats) => {
                eprintln!(
                    "built {} ({} compiled, {} cached)",
                    dest.display(),
                    stats.compiled,
                    stats.cached
                );
            }
            Err(e) => {
                eprintln!("build failed: {e}");
                process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_program_compiles_with_composite_dwarf_and_runs() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let geom = manifest_dir.join("programs/geometry.ml");
        let (name, module) = compile_file(&geom).expect("compile geometry.ml");

        // Verify composite DWARF struct debug metadata is emitted under `-g`
        let dbg_cfg = BuildConfig {
            opt_level: Some(OptLevel::None),
            optimize: false,
            debug_info: true,
            ..BuildConfig::default()
        };
        let ll = emit_llvm_text_with_config(&module, &dbg_cfg).expect("emit LLVM IR with -g");
        assert!(ll.contains("DW_TAG_structure_type"));
        assert!(ll.contains("name: \"Point\""));
        assert!(ll.contains("DW_TAG_member"));

        // Build & run at both -O0 and -O3
        for opt in [OptLevel::None, OptLevel::Speed] {
            let bin = std::env::temp_dir().join(format!(
                "minilang_geom_{}_{:?}",
                process::id(),
                opt
            ));
            let cfg = BuildConfig {
                opt_level: Some(opt),
                optimize: opt.is_optimized(),
                debug_info: opt == OptLevel::None,
                ..BuildConfig::default()
            };
            compile_modules_with_stats(&[(name.as_str(), &module)], &bin, &cfg)
                .expect("build geometry binary");
            let out = Command::new(&bin).output().expect("run geometry binary");
            let _ = fs::remove_file(&bin);
            let _ = fs::remove_dir_all(format!("{}.dSYM", bin.display()));
            assert!(out.status.success());
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert_eq!(stdout.trim(), "geometry demo\n45\n25.25\n10\n3.50");
        }
    }

    #[test]
    fn multi_file_build_with_linkonce_generics_and_cache() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let lib = compile_file(&manifest_dir.join("programs/math_lib.ml")).expect("compile math_lib");
        let main =
            compile_file(&manifest_dir.join("programs/multi_main.ml")).expect("compile multi_main");

        let cache = std::env::temp_dir().join(format!("minilang_cache_{}", process::id()));
        let bin = std::env::temp_dir().join(format!("minilang_multi_{}", process::id()));
        let _ = fs::remove_dir_all(&cache);

        let cfg = BuildConfig {
            opt_level: Some(OptLevel::Speed),
            optimize: true,
            lto: LtoMode::Thin,
            cache_dir: Some(cache.clone()),
            ..BuildConfig::default()
        };
        let mods = [(lib.0.as_str(), &lib.1), (main.0.as_str(), &main.1)];

        let st1 = compile_modules_with_stats(&mods, &bin, &cfg).expect("first build");
        assert_eq!(st1.compiled, 2);
        assert_eq!(st1.cached, 0);

        let st2 = compile_modules_with_stats(&mods, &bin, &cfg).expect("cached rebuild");
        assert_eq!(st2.compiled, 0);
        assert_eq!(st2.cached, 2);

        let out = Command::new(&bin).output().expect("run multi_demo");
        let _ = fs::remove_file(&bin);
        let _ = fs::remove_dir_all(&cache);
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "100");
    }
}
