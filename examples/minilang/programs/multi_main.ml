// Main module importing `scale_and_clamp` from `math_lib.ml` AND instantiating `clamp<i64>`
// independently — Bedrock deduplicates the identical `linkonce fn @clamp__i64` across modules!

extern fn scale_and_clamp(x: i64, factor: i64) -> i64;

fn clamp<T>(x: T, lo: T, hi: T) -> T {
    if x < lo {
        return lo;
    }
    if x > hi {
        return hi;
    }
    return x;
}

fn main() -> i64 {
    let a = scale_and_clamp(25, 4); // clamped to 80
    let b = clamp<i64>(50, 0, 20);  // clamped to 20
    print_i64(a + b);               // 100
    return 0;
}
