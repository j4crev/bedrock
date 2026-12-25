//! CLI-backed Zig driver (`zlangc`): compiles `.zl` -> `.brir` and pipes directly into
//! `bedrock check - --diagnostics=json`, `bedrock build -`, or `bedrock run -`.

const std = @import("std");
const Io = std.Io;
const compiler = @import("compiler");

fn usage() void {
    std.debug.print(
        \\zlangc — minimal Zig frontend targeting Bedrock
        \\
        \\USAGE:
        \\  zlangc emit  <file.zl>                Print generated .brir IR to stdout
        \\  zlangc check <file.zl>                Verify generated IR via `bedrock check - --diagnostics=json`
        \\  zlangc build <file.zl> -o <output>    Build a native executable via `bedrock build -`
        \\  zlangc run   <file.zl>                Compile and execute immediately via `bedrock run -`
        \\
    , .{});
}

fn runBedrockWithStdin(
    io: Io,
    argv: []const []const u8,
    brir: []const u8,
) !std.process.Child.Term {
    var child = try std.process.spawn(io, .{
        .argv = argv,
        .stdin = .pipe,
        .stdout = .inherit,
        .stderr = .inherit,
    });
    errdefer child.kill(io);

    if (child.stdin) |stdin_file| {
        try stdin_file.writeStreamingAll(io, brir);
        stdin_file.close(io);
        child.stdin = null;
    }
    return child.wait(io);
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    if (args.len < 3) {
        usage();
        std.process.exit(2);
    }

    const cmd = args[1];
    const input_path = args[2];
    const bedrock_bin = init.minimal.environ.getPosix("BEDROCK_BIN") orelse "bedrock";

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

    if (std.mem.eql(u8, cmd, "emit")) {
        var stdout_buf: [4096]u8 = undefined;
        var stdout_writer: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
        try stdout_writer.interface.writeAll(brir);
        try stdout_writer.interface.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "check")) {
        const term = try runBedrockWithStdin(io, &.{ bedrock_bin, "check", "-", "--diagnostics=json" }, brir);
        if (!term.success()) std.process.exit(1);
        return;
    }

    if (std.mem.eql(u8, cmd, "run")) {
        const term = try runBedrockWithStdin(io, &.{ bedrock_bin, "run", "-" }, brir);
        if (!term.success()) std.process.exit(1);
        return;
    }

    if (std.mem.eql(u8, cmd, "build")) {
        var out_path: []const u8 = "a.out";
        var i: usize = 3;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "-o") and i + 1 < args.len) {
                out_path = args[i + 1];
                i += 1;
            } else {
                std.debug.print("error: unexpected flag `{s}`\n", .{args[i]});
                std.process.exit(2);
            }
        }
        const term = try runBedrockWithStdin(io, &.{ bedrock_bin, "build", "-", "-o", out_path }, brir);
        if (!term.success()) std.process.exit(1);
        return;
    }

    usage();
    std.process.exit(2);
}
