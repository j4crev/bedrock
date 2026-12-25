use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process;

use bedrock_ir::{BRIR_SPEC, LOWERING_GUIDE};
use bedrock_sdk::backend::{
    clang_major_version, clang_version_string, find_clang, find_llvm_profdata,
};
use bedrock_sdk::{
    compile_modules_and_run_inherit_preverified, compile_modules_with_stats_preverified,
    detect_archiver, diagnostics_error_envelope_json, emit_ir_text_preverified,
    emit_llvm_text_with_config_preverified, emit_opt_pass_dump_preverified, has_lld_on_path,
    has_mold_on_path, json_quote, parse_and_verify_brir_sources, BuildConfig, Diagnostic,
    DriverError, LinkerKind, LtoMode, OptLevel, OutputKind, ParsedSourceModule, PgoMode, SourceMap,
    TargetSpec,
};

const BEDROCK_VERSION: &str = env!("CARGO_PKG_VERSION");

fn usage() -> &'static str {
    "bedrock — pure-AOT compiler construction kit for compiled native languages\n\n\
     USAGE:\n  \
       bedrock check <file.brir|->... [--diagnostics=json]\n  \
       bedrock opt <file.brir|-> [--dump-passes] [--diagnostics=json]\n  \
       bedrock emit-ir <file.brir|-> [--no-opt] [--dump-passes]\n  \
       bedrock emit-llvm <file.brir|-> [-O0|-O1|-O2|-O3|-Os|-Oz|--no-opt] [--target=<triple>]\n                    \
                         [--cpu=<cpu>] [--feature=<feat>...] [--lto=<none|thin|full>] [-g|--debug]\n  \
       bedrock build <file.brir|file.o|file.a|->... -o <output> [-c|--emit-obj|--static-lib|--shared]\n                \
                     [-O0|-O1|-O2|-O3|-Os|-Oz|--no-opt] [--target=<triple>] [--cpu=<cpu>]\n                \
                     [--feature=<feat>...] [-g|--debug] [--strip] [--lto=<none|thin|full>]\n                \
                     [--pgo-generate[=<dir>] | --pgo-use=<file.profdata>]\n                \
                     [--linker=<lld|mold|name>] [--cache-dir=<dir>]\n                \
                     [-L <dir>...] [-l <lib>...] [-Wl,<arg>...] [--diagnostics=json]\n  \
       bedrock run <file.brir|file.o|file.a|->... [-O0|-O1|-O2|-O3|-Os|-Oz|--no-opt] [--cpu=<cpu>]\n              \
                   [--feature=<feat>...] [-g|--debug] [--lto=<none|thin|full>]\n              \
                   [--pgo-generate[=<dir>] | --pgo-use=<file.profdata>]\n              \
                   [--linker=<lld|mold|name>] [--cache-dir=<dir>]\n              \
                   [-L <dir>...] [-l <lib>...] [-Wl,<arg>...] [-- <args...>]\n  \
       bedrock doctor [--diagnostics=json]\n  \
       bedrock spec [--lowering]\n  \
       bedrock guide\n  \
       bedrock --version | -V\n\n\
     Run `bedrock <subcommand> --help` for subcommand details.\n"
}

fn subcommand_usage(cmd: &str) -> Option<&'static str> {
    match cmd {
        "check" => Some(
            "USAGE:\n  bedrock check <file.brir|->... [--diagnostics=json]\n\n\
             Parses and verifies one or more `.brir` modules (including cross-module link checks),\n\
             reporting all syntax, resolution, type, dominance, region, and linkage errors in one pass.\n",
        ),
        "opt" => Some(
            "USAGE:\n  bedrock opt <file.brir|-> [--dump-passes] [--diagnostics=json]\n\n\
             Runs `bedrock-opt` high-to-low lowering and optimization passes and prints canonical `.brir`.\n\
             Pass `--dump-passes` to inspect IR after every pass.\n",
        ),
        "emit-ir" => Some(
            "USAGE:\n  bedrock emit-ir <file.brir|-> [--no-opt] [--dump-passes] [--diagnostics=json]\n\n\
             Verifies and prints canonical `.brir` text (optimized by default, or raw with `--no-opt`).\n",
        ),
        "emit-llvm" => Some(
            "USAGE:\n  bedrock emit-llvm <file.brir|-> [-O0|-O1|-O2|-O3|-Os|-Oz|--no-opt]\n                    \
             [--target=<triple>] [--cpu=<cpu>] [--feature=<feat>...] [--lto=<none|thin|full>]\n                    \
             [-g|--debug] [--diagnostics=json]\n\n\
             Lowers High IR and prints modern opaque-pointer LLVM `.ll` IR to stdout.\n",
        ),
        "build" => Some(
            "USAGE:\n  bedrock build <file.brir|file.o|file.a|->... [-o <output>]\n                \
             [-c|--emit-obj|--static-lib|--shared]\n                \
             [-O0|-O1|-O2|-O3|-Os|-Oz|--no-opt] [--target=<triple>] [--cpu=<cpu>]\n                \
             [--feature=<feat>...] [-g|--debug] [--strip] [--lto=<none|thin|full>]\n                \
             [--pgo-generate[=<dir>] | --pgo-use=<file.profdata>]\n                \
             [--linker=<lld|mold|name>] [--cache-dir=<dir>]\n                \
             [-L <dir>...] [-l <lib>...] [-Wl,<arg>...] [--diagnostics=json]\n\n\
             Compiles one or more `.brir` modules (and optional native objects/libraries) into an\n\
             executable, relocatable `.o` object, `.a` static library, or `.so`/`.dylib` shared library.\n",
        ),
        "run" => Some(
            "USAGE:\n  bedrock run <file.brir|file.o|file.a|->... [-O0|-O1|-O2|-O3|-Os|-Oz|--no-opt]\n              \
             [--cpu=<cpu>] [--feature=<feat>...] [-g|--debug] [--lto=<none|thin|full>]\n              \
             [--pgo-generate[=<dir>] | --pgo-use=<file.profdata>]\n              \
             [--linker=<lld|mold|name>] [--cache-dir=<dir>]\n              \
             [-L <dir>...] [-l <lib>...] [-Wl,<arg>...] [-- <args...>]\n\n\
             Compiles `.brir` module(s) to a temporary native executable and runs it immediately.\n\
             Use `--` to separate compiler inputs/flags from program arguments.\n",
        ),
        "doctor" => Some(
            "USAGE:\n  bedrock doctor [--diagnostics=json]\n\n\
             Checks host target and external native toolchain availability (`clang` 17+, `lld`/`mold`, `llvm-ar`/`ar`).\n",
        ),
        "spec" => Some(
            "USAGE:\n  bedrock spec [--lowering]\n\n\
             Prints the full canonical Bedrock IR (`.brir`) specification to stdout.\n\
             Pass `--lowering` to print the frontend lowering guide (`bedrock guide`).\n",
        ),
        "guide" => Some(
            "USAGE:\n  bedrock guide\n\n\
             Prints the Bedrock frontend lowering guide (`docs/lowering-guide.md`) to stdout.\n",
        ),
        "version" => Some("USAGE:\n  bedrock version | bedrock --version | bedrock -V\n"),
        _ => None,
    }
}

fn has_help_flag(args: &[String]) -> bool {
    args.iter()
        .skip(1)
        .take_while(|a| a.as_str() != "--")
        .any(|a| a == "-h" || a == "--help")
}

struct CliErrorInner {
    diags: Vec<Diagnostic>,
    sources: SourceMap,
}

struct CliError(Box<CliErrorInner>);

impl CliError {
    fn simple(code: &str, msg: impl Into<String>) -> Self {
        Self(Box::new(CliErrorInner {
            diags: vec![Diagnostic::error(msg).with_code(code)],
            sources: SourceMap::new(),
        }))
    }

    fn many(diags: Vec<Diagnostic>, sources: SourceMap) -> Self {
        Self(Box::new(CliErrorInner { diags, sources }))
    }

    fn from_driver(fallback_code: &str, err: DriverError) -> Self {
        Self::many(err.to_diagnostics(fallback_code), SourceMap::new())
    }
}

fn is_flag(arg: &str) -> bool {
    arg.starts_with('-') && arg != "-"
}

fn is_native_link_file(arg: &str) -> bool {
    let lower = arg.to_ascii_lowercase();
    lower.ends_with(".o")
        || lower.ends_with(".a")
        || lower.ends_with(".so")
        || lower.ends_with(".dylib")
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let json_mode = args
        .iter()
        .take_while(|a| a.as_str() != "--")
        .any(|a| a == "--diagnostics=json" || a == "--json");

    if let Err(err) = run_cli(&args, json_mode) {
        if json_mode {
            eprintln!(
                "{}",
                diagnostics_error_envelope_json(&err.0.diags, &err.0.sources)
            );
        } else {
            for diag in &err.0.diags {
                eprint!("{}", diag.render(&err.0.sources));
            }
        }
        process::exit(1);
    }
}

fn read_input_source(input: &str) -> Result<(String, String, String), CliError> {
    if input == "-" {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| CliError::simple("E_IO", format!("reading `<stdin>`: {e}")))?;
        Ok(("<stdin>".to_string(), "stdin".to_string(), buf))
    } else {
        let src = fs::read_to_string(input)
            .map_err(|e| CliError::simple("E_IO", format!("reading `{input}`: {e}")))?;
        let module_name = Path::new(input)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("bedrock_module")
            .to_string();
        Ok((input.to_string(), module_name, src))
    }
}

fn parse_and_verify_inputs_all(inputs: &[&str]) -> Result<Vec<ParsedSourceModule>, CliError> {
    if inputs.iter().filter(|&&s| s == "-").count() > 1 {
        return Err(CliError::simple(
            "E_CLI",
            "stdin input `-` may only be specified once",
        ));
    }
    let mut raw = Vec::with_capacity(inputs.len());
    for &inp in inputs {
        raw.push(read_input_source(inp)?);
    }
    parse_and_verify_brir_sources(&raw)
        .map(|(parsed, _)| parsed)
        .map_err(|fail| CliError::many(fail.diagnostics, fail.sources))
}

fn parse_and_verify_single(input: &str) -> Result<ParsedSourceModule, CliError> {
    Ok(parse_and_verify_inputs_all(&[input])?.pop().unwrap())
}

fn load_verified_modules(
    inputs: &[String],
) -> Result<(String, Vec<(String, bedrock_ir::Module)>), CliError> {
    let input_refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
    let parsed = parse_and_verify_inputs_all(&input_refs)?;
    let stem = parsed[0].module_name.clone();
    let owned = parsed
        .into_iter()
        .map(|p| (p.module_name, p.module))
        .collect();
    Ok((stem, owned))
}

fn parse_lto_mode(val: &str) -> Result<LtoMode, CliError> {
    match val {
        "none" | "off" | "false" => Ok(LtoMode::None),
        "thin" => Ok(LtoMode::Thin),
        "full" | "fat" => Ok(LtoMode::Full),
        other => Err(CliError::simple(
            "E_CLI",
            format!("invalid --lto mode `{other}` (expected `none`, `thin`, or `full`)"),
        )),
    }
}

fn parse_opt_level(val: &str) -> Result<OptLevel, CliError> {
    match val {
        "0" | "none" => Ok(OptLevel::None),
        "1" => Ok(OptLevel::O1),
        "2" => Ok(OptLevel::O2),
        "3" | "speed" => Ok(OptLevel::Speed),
        "s" | "size" => Ok(OptLevel::Size),
        "z" | "sizemin" => Ok(OptLevel::SizeMin),
        other => Err(CliError::simple(
            "E_CLI",
            format!(
                "invalid optimization level `{other}` (expected `0`, `1`, `2`, `3`, `s`, or `z`)"
            ),
        )),
    }
}

fn try_parse_opt_flag(arg: &str) -> Option<Result<OptLevel, CliError>> {
    if let Some(rest) = arg.strip_prefix("-O") {
        if !rest.is_empty() {
            return Some(parse_opt_level(rest));
        }
    }
    if let Some(rest) = arg.strip_prefix("--opt-level=") {
        return Some(parse_opt_level(rest));
    }
    None
}

fn run_doctor(args: &[String], json_mode: bool) -> Result<(), CliError> {
    for arg in args.iter().skip(1) {
        match arg.as_str() {
            "--diagnostics=json" | "--json" => {}
            flag => {
                return Err(CliError::simple("E_CLI", format!("unknown flag `{flag}`")));
            }
        }
    }

    let clang_path = find_clang();
    let clang_ver = clang_version_string();
    let clang_major = clang_major_version();
    let is_apple_clang = clang_ver
        .as_deref()
        .is_some_and(|v| v.contains("Apple clang"));
    let min_major = if is_apple_clang { 15 } else { 17 };

    let has_lld = has_lld_on_path();
    let has_mold = has_mold_on_path();
    let profdata = find_llvm_profdata();
    let archiver = detect_archiver();

    let host_arch = env::consts::ARCH;
    let host_os = env::consts::OS;
    let host_supported =
        matches!(host_os, "linux" | "macos") && matches!(host_arch, "x86_64" | "aarch64");
    let portable_cpu = TargetSpec::portable_host().cpu.unwrap_or_default();

    let mut issues: Vec<String> = Vec::new();
    if !host_supported {
        issues.push(format!(
            "host platform `{host_arch}-{host_os}` is outside officially supported Linux/macOS x86_64/aarch64 targets"
        ));
    }
    if clang_path.is_none() {
        issues.push(
            "required `clang` not found on PATH (install LLVM/clang 17+ or set BEDROCK_CLANG)"
                .to_string(),
        );
    } else if let Some(major) = clang_major {
        if major < min_major {
            issues.push(format!(
                "detected clang major version {major} is below recommended minimum {min_major} (opaque-pointer LLVM IR requires LLVM 17+)"
            ));
        }
    }
    if archiver.is_none() {
        issues.push(
            "neither `llvm-ar` nor `ar` found on PATH (`--static-lib` builds require an archiver)"
                .to_string(),
        );
    }

    let ok = issues.is_empty();
    if json_mode {
        let clang_json = match (&clang_path, &clang_ver) {
            (Some(p), Some(v)) => format!(
                "{{\"found\":true,\"path\":{},\"version\":{},\"major\":{}}}",
                json_quote(p),
                json_quote(v),
                clang_major
                    .map(|m| m.to_string())
                    .unwrap_or_else(|| "null".to_string()),
            ),
            (Some(p), None) => format!(
                "{{\"found\":true,\"path\":{},\"version\":null,\"major\":null}}",
                json_quote(p)
            ),
            (None, _) => {
                "{\"found\":false,\"path\":null,\"version\":null,\"major\":null}".to_string()
            }
        };
        let ar_json = archiver
            .as_deref()
            .map(json_quote)
            .unwrap_or_else(|| "null".to_string());
        let profdata_json = profdata
            .as_deref()
            .map(json_quote)
            .unwrap_or_else(|| "null".to_string());
        let issues_json: Vec<String> = issues.iter().map(|s| json_quote(s)).collect();
        println!(
            "{{\"ok\":{ok},\"version\":{},\"host\":{{\"arch\":{},\"os\":{},\"supported\":{host_supported},\"portable_cpu\":{}}},\"clang\":{clang_json},\"linkers\":{{\"lld\":{has_lld},\"mold\":{has_mold}}},\"archiver\":{ar_json},\"profdata\":{profdata_json},\"issues\":[{}]}}",
            json_quote(BEDROCK_VERSION),
            json_quote(host_arch),
            json_quote(host_os),
            json_quote(&portable_cpu),
            issues_json.join(","),
        );
    } else {
        println!("bedrock {BEDROCK_VERSION} doctor");
        println!(
            "  host:     {host_arch}-{host_os} (portable cpu: {portable_cpu}, supported: {})",
            if host_supported { "yes" } else { "no" }
        );
        match (&clang_path, &clang_ver) {
            (Some(p), Some(v)) => println!("  clang:    ok ({p}: {v})"),
            (Some(p), None) => println!("  clang:    ok ({p})"),
            (None, _) => println!("  clang:    MISSING (install clang 17+ or set BEDROCK_CLANG)"),
        }
        println!(
            "  linkers:  lld={}, mold={}",
            if has_lld { "yes" } else { "no" },
            if has_mold { "yes" } else { "no" }
        );
        println!(
            "  archiver: {}",
            archiver
                .as_deref()
                .unwrap_or("MISSING (install llvm-ar or binutils ar)")
        );
        println!(
            "  profdata: {}",
            profdata
                .as_deref()
                .unwrap_or("not found (optional; needed for PGO profile merging)")
        );
        if ok {
            println!("status: ok (ready to build native binaries)");
        } else {
            for issue in &issues {
                eprintln!("warning/error: {issue}");
            }
        }
    }

    if ok {
        Ok(())
    } else {
        process::exit(1);
    }
}

#[derive(Copy, Clone)]
struct BuildFlagOpts {
    allow_target: bool,
    allow_link_and_pgo: bool,
}

fn take_flag_val<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
    what: &str,
) -> Option<Result<&'a str, CliError>> {
    let arg = args[*i].as_str();
    if arg == flag {
        let Some(val) = args.get(*i + 1) else {
            return Some(Err(CliError::simple(
                "E_CLI",
                format!("missing {what} after {flag}"),
            )));
        };
        *i += 2;
        Some(Ok(val.as_str()))
    } else if let Some(rest) = arg.strip_prefix(flag).and_then(|s| s.strip_prefix('=')) {
        *i += 1;
        Some(Ok(rest))
    } else {
        None
    }
}

fn try_parse_build_flag(
    args: &[String],
    i: &mut usize,
    cfg: &mut BuildConfig,
    explicit_cpu: &mut Option<String>,
    explicit_features: &mut Vec<String>,
    opts: BuildFlagOpts,
) -> Result<bool, CliError> {
    let arg = args[*i].as_str();
    if arg == "--no-opt" {
        cfg.optimize = false;
        cfg.opt_level = Some(OptLevel::None);
        *i += 1;
        return Ok(true);
    }
    if let Some(res) = try_parse_opt_flag(arg) {
        let lvl = res?;
        cfg.opt_level = Some(lvl);
        cfg.optimize = lvl.is_optimized();
        *i += 1;
        return Ok(true);
    }
    if arg == "-O" || arg == "--opt-level" {
        let val = args
            .get(*i + 1)
            .ok_or_else(|| CliError::simple("E_CLI", format!("missing level after {arg}")))?;
        let lvl = parse_opt_level(val)?;
        cfg.opt_level = Some(lvl);
        cfg.optimize = lvl.is_optimized();
        *i += 2;
        return Ok(true);
    }
    if arg == "-g" || arg == "--debug" {
        cfg.debug_info = true;
        *i += 1;
        return Ok(true);
    }
    if arg == "--diagnostics=json" || arg == "--json" {
        *i += 1;
        return Ok(true);
    }
    if opts.allow_target {
        if let Some(res) = take_flag_val(args, i, "--target", "triple") {
            cfg.target = TargetSpec::cross(res?);
            return Ok(true);
        }
    }
    if let Some(res) = take_flag_val(args, i, "--cpu", "value") {
        *explicit_cpu = Some(res?.to_string());
        return Ok(true);
    }
    if let Some(res) = take_flag_val(args, i, "--feature", "value") {
        explicit_features.push(res?.to_string());
        return Ok(true);
    }
    if let Some(res) = take_flag_val(args, i, "--lto", "mode") {
        cfg.lto = parse_lto_mode(res?)?;
        return Ok(true);
    }
    if opts.allow_link_and_pgo {
        if arg == "--pgo-generate" {
            cfg.pgo = PgoMode::Generate(None);
            *i += 1;
            return Ok(true);
        }
        if let Some(val) = arg.strip_prefix("--pgo-generate=") {
            cfg.pgo = if val.is_empty() {
                PgoMode::Generate(None)
            } else {
                PgoMode::Generate(Some(PathBuf::from(val)))
            };
            *i += 1;
            return Ok(true);
        }
        if let Some(res) = take_flag_val(args, i, "--pgo-use", "profile path") {
            let val = res?;
            if val.is_empty() {
                return Err(CliError::simple(
                    "E_CLI",
                    "empty profile path in `--pgo-use`",
                ));
            }
            cfg.pgo = PgoMode::Use(PathBuf::from(val));
            return Ok(true);
        }
        if let Some(res) = take_flag_val(args, i, "--linker", "name") {
            cfg.linker = LinkerKind::parse(res?);
            return Ok(true);
        }
        if let Some(res) = take_flag_val(args, i, "--cache-dir", "path") {
            cfg.cache_dir = Some(PathBuf::from(res?));
            return Ok(true);
        }
        if arg == "-l" {
            let lib = args
                .get(*i + 1)
                .ok_or_else(|| CliError::simple("E_CLI", "missing library name after -l"))?;
            if lib.is_empty() {
                return Err(CliError::simple("E_CLI", "empty library name after -l"));
            }
            cfg.extra_link_args.push(format!("-l{lib}"));
            *i += 2;
            return Ok(true);
        }
        if arg == "-L" {
            let dir = args
                .get(*i + 1)
                .ok_or_else(|| CliError::simple("E_CLI", "missing search directory after -L"))?;
            if dir.is_empty() {
                return Err(CliError::simple("E_CLI", "empty search directory after -L"));
            }
            cfg.extra_link_args.push(format!("-L{dir}"));
            *i += 2;
            return Ok(true);
        }
        if (arg.starts_with("-l") && arg.len() > 2)
            || (arg.starts_with("-L") && arg.len() > 2)
            || arg.starts_with("-Wl,")
            || (!is_flag(arg) && is_native_link_file(arg))
        {
            cfg.extra_link_args.push(arg.to_string());
            *i += 1;
            return Ok(true);
        }
    }
    Ok(false)
}

fn run_emit_llvm(args: &[String]) -> Result<(), CliError> {
    let mut input: Option<&str> = None;
    let mut cfg = BuildConfig::default();
    let mut explicit_cpu: Option<String> = None;
    let mut explicit_features: Vec<String> = Vec::new();
    let flag_opts = BuildFlagOpts {
        allow_target: true,
        allow_link_and_pgo: false,
    };
    let mut i = 1;
    while i < args.len() {
        if try_parse_build_flag(
            args,
            &mut i,
            &mut cfg,
            &mut explicit_cpu,
            &mut explicit_features,
            flag_opts,
        )? {
            continue;
        }
        let arg = args[i].as_str();
        if is_flag(arg) {
            return Err(CliError::simple("E_CLI", format!("unknown flag `{arg}`")));
        }
        if input.is_some() {
            return Err(CliError::simple(
                "E_CLI",
                "usage: bedrock emit-llvm <file.brir|-> [--no-opt] [--target=<triple>] [--cpu=<cpu>] [--feature=<feat>] [--lto=<none|thin>] [-g|--debug]",
            ));
        }
        input = Some(arg);
        i += 1;
    }
    if let Some(cpu) = explicit_cpu {
        cfg.target.cpu = Some(cpu);
    }
    cfg.target.features.extend(explicit_features);
    let input = input.ok_or_else(|| {
        CliError::simple(
            "E_CLI",
            "usage: bedrock emit-llvm <file.brir|-> [--no-opt] [--target=<triple>] [--cpu=<cpu>] [--feature=<feat>] [--lto=<none|thin>] [-g|--debug]",
        )
    })?;
    let parsed = parse_and_verify_single(input)?;
    cfg.module_name = parsed.module_name;
    let text = emit_llvm_text_with_config_preverified(parsed.module, &cfg)
        .map_err(|e| CliError::from_driver("E_EMIT", e))?;
    print!("{text}");
    Ok(())
}

fn run_opt_cmd(cmd_name: &str, args: &[String]) -> Result<(), CliError> {
    let mut input: Option<&str> = None;
    let mut dump_passes = false;
    let mut no_opt = false;
    let usage_msg = if cmd_name == "emit-ir" {
        "usage: bedrock emit-ir <file.brir|-> [--no-opt] [--dump-passes] [--diagnostics=json]"
    } else {
        "usage: bedrock opt <file.brir|-> [--dump-passes] [--diagnostics=json]"
    };
    for arg in args.iter().skip(1) {
        match arg.as_str() {
            "--dump-passes" => dump_passes = true,
            "--no-opt" if cmd_name == "emit-ir" => no_opt = true,
            "--diagnostics=json" | "--json" => {}
            flag if is_flag(flag) => {
                return Err(CliError::simple("E_CLI", format!("unknown flag `{flag}`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::simple("E_CLI", usage_msg));
                }
                input = Some(path);
            }
        }
    }
    if no_opt && dump_passes {
        return Err(CliError::simple(
            "E_CLI",
            "`--no-opt` and `--dump-passes` cannot be combined",
        ));
    }
    let input = input.ok_or_else(|| CliError::simple("E_CLI", usage_msg))?;
    let parsed = parse_and_verify_single(input)?;
    let text = if no_opt {
        emit_ir_text_preverified(parsed.module, false)
            .map_err(|e| CliError::from_driver("E_EMIT", e))?
    } else if dump_passes {
        emit_opt_pass_dump_preverified(parsed.module)
            .map_err(|e| CliError::from_driver("E_OPT", e))?
    } else {
        emit_ir_text_preverified(parsed.module, true)
            .map_err(|e| CliError::from_driver("E_OPT", e))?
    };
    print!("{text}");
    Ok(())
}

fn run_cli(args: &[String], json_mode: bool) -> Result<(), CliError> {
    let Some(cmd) = args.first().map(String::as_str) else {
        if !json_mode {
            eprint!("{}", usage());
        }
        return Err(CliError::simple("E_CLI", "missing subcommand"));
    };

    if !matches!(cmd, "-h" | "--help" | "help") && has_help_flag(args) {
        let lookup = if matches!(cmd, "-V" | "--version") {
            "version"
        } else {
            cmd
        };
        if let Some(sub_usage) = subcommand_usage(lookup) {
            print!("{sub_usage}");
            return Ok(());
        }
    }

    match cmd {
        "-h" | "--help" | "help" => {
            if let Some(sub) = args.get(1).map(String::as_str) {
                if let Some(sub_usage) = subcommand_usage(sub) {
                    print!("{sub_usage}");
                    return Ok(());
                }
            }
            print!("{}", usage());
            Ok(())
        }
        "-V" | "--version" | "version" => {
            if json_mode {
                println!(
                    "{{\"ok\":true,\"version\":{}}}",
                    json_quote(BEDROCK_VERSION)
                );
            } else {
                println!("bedrock {BEDROCK_VERSION}");
            }
            Ok(())
        }
        "doctor" => run_doctor(args, json_mode),
        "spec" => {
            let mut lowering = false;
            for arg in args.iter().skip(1) {
                match arg.as_str() {
                    "--lowering" => lowering = true,
                    other => {
                        return Err(CliError::simple(
                            "E_CLI",
                            format!("unknown argument `{other}` for `bedrock spec` (expected optional `--lowering`)"),
                        ));
                    }
                }
            }
            if lowering {
                print!("{LOWERING_GUIDE}");
            } else {
                print!("{BRIR_SPEC}");
            }
            Ok(())
        }
        "guide" => {
            if args.len() > 1 {
                return Err(CliError::simple(
                    "E_CLI",
                    format!("unexpected argument `{}` for `bedrock guide`", args[1]),
                ));
            }
            print!("{LOWERING_GUIDE}");
            Ok(())
        }
        "check" => {
            let mut inputs: Vec<&str> = Vec::new();
            for arg in args.iter().skip(1) {
                match arg.as_str() {
                    "--diagnostics=json" | "--json" => {}
                    flag if is_flag(flag) => {
                        return Err(CliError::simple("E_CLI", format!("unknown flag `{flag}`")));
                    }
                    path => inputs.push(path),
                }
            }
            if inputs.is_empty() {
                return Err(CliError::simple(
                    "E_CLI",
                    "usage: bedrock check <file.brir|->... [--diagnostics=json]",
                ));
            }
            let parsed = parse_and_verify_inputs_all(&inputs)?;

            let total_fns: usize = parsed.iter().map(|p| p.module.functions.len()).sum();
            let total_exts: usize = parsed.iter().map(|p| p.module.externs.len()).sum();
            let total_soas: usize = parsed.iter().map(|p| p.module.soas.len()).sum();
            let total_data: usize = parsed.iter().map(|p| p.module.data.len()).sum();

            if json_mode {
                if parsed.len() == 1 {
                    println!(
                        "{{\"ok\":true,\"file\":{},\"functions\":{total_fns},\"externs\":{total_exts},\"soas\":{total_soas},\"data\":{total_data}}}",
                        json_quote(&parsed[0].display_name),
                    );
                } else {
                    let files_json: Vec<String> =
                        parsed.iter().map(|p| json_quote(&p.display_name)).collect();
                    println!(
                        "{{\"ok\":true,\"files\":[{}],\"functions\":{total_fns},\"externs\":{total_exts},\"soas\":{total_soas},\"data\":{total_data}}}",
                        files_json.join(","),
                    );
                }
            } else if parsed.len() == 1 {
                println!(
                    "ok: `{}` verified ({total_fns} functions, {total_exts} externs, {total_soas} soa, {total_data} data)",
                    parsed[0].display_name,
                );
            } else {
                println!(
                    "ok: {} modules verified ({total_fns} functions, {total_exts} externs, {total_soas} soa, {total_data} data)",
                    parsed.len(),
                );
            }
            Ok(())
        }
        "opt" => run_opt_cmd("opt", args),
        "emit-ir" => run_opt_cmd("emit-ir", args),
        "emit-llvm" => run_emit_llvm(args),
        "build" => {
            let mut inputs: Vec<String> = Vec::new();
            let mut output: Option<PathBuf> = None;
            let mut cfg = BuildConfig::default();
            let mut explicit_cpu: Option<String> = None;
            let mut explicit_features: Vec<String> = Vec::new();
            let mut output_kind_flag: Option<&str> = None;
            let mut set_output_kind = |flag: &'static str,
                                       kind: OutputKind,
                                       cfg: &mut BuildConfig|
             -> Result<(), CliError> {
                if let Some(prev) = output_kind_flag {
                    if prev != flag {
                        return Err(CliError::simple(
                            "E_CLI",
                            format!("conflicting output flags `{prev}` and `{flag}`"),
                        ));
                    }
                }
                output_kind_flag = Some(flag);
                cfg.output_kind = kind;
                Ok(())
            };
            let flag_opts = BuildFlagOpts {
                allow_target: true,
                allow_link_and_pgo: true,
            };
            let mut i = 1;
            while i < args.len() {
                let arg = args[i].as_str();
                match arg {
                    "-o" | "--output" => {
                        let val = args
                            .get(i + 1)
                            .ok_or_else(|| CliError::simple("E_CLI", "missing path after -o"))?;
                        output = Some(PathBuf::from(val));
                        i += 2;
                        continue;
                    }
                    "-c" | "--emit-obj" => {
                        set_output_kind("-c", OutputKind::Object, &mut cfg)?;
                        i += 1;
                        continue;
                    }
                    "--static-lib" => {
                        set_output_kind("--static-lib", OutputKind::StaticLib, &mut cfg)?;
                        i += 1;
                        continue;
                    }
                    "--shared" => {
                        set_output_kind("--shared", OutputKind::SharedLib, &mut cfg)?;
                        i += 1;
                        continue;
                    }
                    "--strip" => {
                        cfg.strip = true;
                        i += 1;
                        continue;
                    }
                    _ => {}
                }
                if try_parse_build_flag(
                    args,
                    &mut i,
                    &mut cfg,
                    &mut explicit_cpu,
                    &mut explicit_features,
                    flag_opts,
                )? {
                    continue;
                }
                if is_flag(arg) {
                    return Err(CliError::simple("E_CLI", format!("unknown flag `{arg}`")));
                }
                inputs.push(arg.to_string());
                i += 1;
            }
            if let Some(cpu) = explicit_cpu {
                cfg.target.cpu = Some(cpu);
            }
            cfg.target.features.extend(explicit_features);
            if inputs.is_empty() {
                return Err(CliError::simple(
                    "E_CLI",
                    "usage: bedrock build <file.brir|->... -o <output>",
                ));
            }

            let (stem, owned) = load_verified_modules(&inputs)?;
            cfg.module_name = stem.clone();

            let out_path = output.unwrap_or_else(|| match cfg.output_kind {
                OutputKind::Executable => PathBuf::from(&stem),
                OutputKind::Object => PathBuf::from(format!("{stem}.o")),
                OutputKind::StaticLib => PathBuf::from(format!("lib{stem}.a")),
                OutputKind::SharedLib => {
                    PathBuf::from(format!("lib{stem}.{}", cfg.target.shared_lib_ext()))
                }
            });

            let stats = compile_modules_with_stats_preverified(owned, &out_path, &cfg)
                .map_err(|e| CliError::from_driver("E_BUILD", e))?;
            let kind_str = match cfg.output_kind {
                OutputKind::Executable => "executable",
                OutputKind::Object => "object",
                OutputKind::StaticLib => "staticlib",
                OutputKind::SharedLib => "sharedlib",
            };
            if json_mode {
                println!(
                    "{{\"ok\":true,\"output\":{},\"kind\":\"{kind_str}\",\"compiled\":{},\"cached\":{}}}",
                    json_quote(&out_path.display().to_string()),
                    stats.compiled,
                    stats.cached
                );
            } else {
                println!("built {} ({kind_str})", out_path.display());
            }
            Ok(())
        }
        "run" => {
            let has_explicit_sep = args.iter().skip(1).any(|a| a == "--");
            let mut inputs: Vec<String> = Vec::new();
            let mut cfg = BuildConfig::default();
            let mut explicit_cpu: Option<String> = None;
            let mut explicit_features: Vec<String> = Vec::new();
            let mut prog_args = Vec::new();
            let flag_opts = BuildFlagOpts {
                allow_target: false,
                allow_link_and_pgo: true,
            };
            let mut i = 1;
            while i < args.len() {
                let arg = args[i].as_str();
                if arg == "--" {
                    prog_args.extend_from_slice(&args[i + 1..]);
                    break;
                }
                if try_parse_build_flag(
                    args,
                    &mut i,
                    &mut cfg,
                    &mut explicit_cpu,
                    &mut explicit_features,
                    flag_opts,
                )? {
                    continue;
                }
                if !is_flag(arg)
                    && (inputs.is_empty()
                        || has_explicit_sep
                        || arg == "-"
                        || arg.ends_with(".brir"))
                {
                    inputs.push(arg.to_string());
                    i += 1;
                } else if !inputs.is_empty() {
                    prog_args.extend_from_slice(&args[i..]);
                    break;
                } else {
                    return Err(CliError::simple("E_CLI", format!("unknown flag `{arg}`")));
                }
            }
            if let Some(cpu) = explicit_cpu {
                cfg.target.cpu = Some(cpu);
            }
            cfg.target.features.extend(explicit_features);

            if inputs.is_empty() {
                return Err(CliError::simple(
                    "E_CLI",
                    "usage: bedrock run <file.brir|->... [-O0|-O1|-O2|-O3|-Os|--no-opt] [--cpu=<cpu>] [-g|--debug] [--cache-dir=<dir>] [-L <dir>...] [-l <lib>...] [-Wl,<arg>...] [-- <args...>]",
                ));
            }

            let (stem, owned) = load_verified_modules(&inputs)?;
            cfg.module_name = stem;
            let status = compile_modules_and_run_inherit_preverified(owned, &cfg, &prog_args)
                .map_err(|e| CliError::from_driver("E_RUN", e))?;
            if !status.success() {
                process::exit(status.code().unwrap_or(1));
            }
            Ok(())
        }
        other => {
            if !json_mode {
                eprint!("{}", usage());
            }
            Err(CliError::simple(
                "E_CLI",
                format!("unknown subcommand `{other}`"),
            ))
        }
    }
}
