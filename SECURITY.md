# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through [GitHub Security Advisories](https://github.com/j4crev/bedrock/security/advisories/new). Include:
- Affected component (`bedrock-ir`, `bedrock-opt`, `bedrock-backend`, `bedrock-sdk`, `bedrock-capi`, `bedrock-cli`, or `install.sh`)
- Minimal `.brir`, Rust, or C reproduction case
- Platform and `clang --version` output

## Security Scope

**In scope:**
- Command, flag, or LLVM IR injection via `TargetSpec`, linker/symbol names, or untrusted `.brir` inputs passed to `clang` or `ar`
- Path traversal or symlink attacks in temporary directories or `--cache-dir` object caching
- Memory safety bugs or uncaught panics crossing `libbedrock`'s `extern "C"` FFI boundary
- Soundness escapes in `bedrock-ir`'s scoped `region` verifier or `bedrock-opt` passes
- Supply-chain / checksum verification bugs in `install.sh`

**Out of scope:**
- Memory safety of compiled user programs that intentionally perform raw pointer arithmetic, invalid `load`/`store`s, or unsafe `extern fn` C calls (Bedrock is a low-level compiler backend)
- Denial of service from compiling arbitrarily large or adversarial `.brir` inputs unless accompanied by memory corruption or arbitrary command execution
