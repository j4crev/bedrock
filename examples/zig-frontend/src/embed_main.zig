//! In-process `libbedrock` Zig driver (`zlangc-embed`): compiles `.zl` -> `.brir` and calls
//! `bedrock_check()` + `bedrock_build()` directly via translated `bedrock.h` with zero
//! `bedrock` CLI subprocess.

const std = @import("std");
const Io = std.Io;
const compiler = @import("compiler");
const c = @import("bedrock_c");

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    if (args.len < 2) {
        std.debug.print("usage: zlangc-embed <file.zl> [-o <output>]\n", .{});
        std.process.exit(2);
    }

    const input_path = args[1];
    var out_path: []const u8 = "a.out";
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "-o") and i + 1 < args.len) {
            out_path = args[i + 1];
            i += 1;
        } else {
            std.debug.print("error: unexpected flag `{s}`\n", .{args[i]});
            std.process.exit(2);
        }
    }

    const source = Io.Dir.cwd().readFileAlloc(io, input_path, arena, .limited(4 * 1024 * 1024)) catch |err| {
        std.debug.print("error: could not read `{s}`: {s}\n", .{ input_path, @errorName(err) });
        std.process.exit(1);
    };

    var diag: ?compiler.Diagnostic = null;
    const brir = compiler.compileToBrir(arena, input_path, source, &diag) catch |err| {
        if (diag) |d| {
            std.debug.print("{s}:{d}:{d}: error: {s}\n", .{ input_path, d.line, d.col, d.message });
        } else {
            std.debug.print("error: compilation failed: {s}\n", .{@errorName(err)});
        }
        std.process.exit(1);
    };

    const name_z = try arena.dupeSentinel(u8, input_path, 0);
    const out_z = try arena.dupeSentinel(u8, out_path, 0);

    const mod: c.BedrockModuleInput = .{
        .name = name_z.ptr,
        .source = brir.ptr,
        .source_len = brir.len,
    };

    var diag_json: [*c]u8 = null;
    if (c.bedrock_check(&mod, 1, &diag_json) != c.BEDROCK_OK) {
        defer c.bedrock_string_free(diag_json);
        if (diag_json != null) {
            std.debug.print("{s}\n", .{std.mem.span(diag_json)});
        } else {
            std.debug.print("error: bedrock_check failed\n", .{});
        }
        std.process.exit(1);
    }

    const opts = c.bedrock_build_options_default();
    var stats: c.BedrockBuildStats = .{ .compiled = 0, .cached = 0 };
    if (c.bedrock_build(&mod, 1, out_z.ptr, &opts, &stats, &diag_json) != c.BEDROCK_OK) {
        defer c.bedrock_string_free(diag_json);
        if (diag_json != null) {
            std.debug.print("{s}\n", .{std.mem.span(diag_json)});
        } else {
            std.debug.print("error: bedrock_build failed\n", .{});
        }
        std.process.exit(1);
    }

    std.debug.print("built {s} via libbedrock {s} (compiled={d}, cached={d})\n", .{
        out_path,
        std.mem.span(c.bedrock_version()),
        stats.compiled,
        stats.cached,
    });
}
