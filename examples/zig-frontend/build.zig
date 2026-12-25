const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Shared compiler library module (lexer, parser, .brir emitter)
    const compiler_mod = b.createModule(.{
        .root_source_file = b.path("src/compiler.zig"),
        .target = target,
        .optimize = optimize,
    });

    // 1. CLI-backed compiler (`zlangc`): pipes generated .brir to `bedrock check`/`build`/`run`
    const cli_exe = b.addExecutable(.{
        .name = "zlangc",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "compiler", .module = compiler_mod },
            },
        }),
    });
    b.installArtifact(cli_exe);

    const run_cmd = b.addRunArtifact(cli_exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run zlangc (CLI-backed compiler)");
    run_step.dependOn(&run_cmd.step);

    // 2. Unit tests for lexer, parser, and .brir emitter
    const unit_tests = b.addTest(.{
        .root_module = compiler_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run Zig frontend unit tests");
    test_step.dependOn(&run_unit_tests.step);

    // 3. Optional in-process `libbedrock` compiler (`zlangc-embed`):
    //    `zig build embed -Dbedrock_header=... -Dbedrock_lib=...`
    //    Defaults to the in-repo header & release static library.
    const bedrock_header = b.option(
        []const u8,
        "bedrock_header",
        "Path to bedrock.h (default: ../../crates/bedrock-capi/include/bedrock.h)",
    ) orelse "../../crates/bedrock-capi/include/bedrock.h";

    const bedrock_lib = b.option(
        []const u8,
        "bedrock_lib",
        "Path to libbedrock.a (default: ../../target/release/libbedrock.a)",
    ) orelse "../../target/release/libbedrock.a";

    const translate_c = b.addTranslateC(.{
        .root_source_file = b.path(bedrock_header),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const embed_mod = b.createModule(.{
        .root_source_file = b.path("src/embed_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "compiler", .module = compiler_mod },
            .{ .name = "bedrock_c", .module = translate_c.createModule() },
        },
    });
    embed_mod.addObjectFile(b.path(bedrock_lib));
    embed_mod.linkSystemLibrary("pthread", .{});
    embed_mod.linkSystemLibrary("m", .{});
    if (target.result.os.tag == .linux) {
        embed_mod.linkSystemLibrary("dl", .{});
        embed_mod.linkSystemLibrary("gcc_s", .{});
    }

    const embed_exe = b.addExecutable(.{
        .name = "zlangc-embed",
        .root_module = embed_mod,
    });
    const install_embed = b.addInstallArtifact(embed_exe, .{});

    const embed_step = b.step("embed", "Build zlangc-embed linked in-process against libbedrock.a");
    embed_step.dependOn(&install_embed.step);
}
