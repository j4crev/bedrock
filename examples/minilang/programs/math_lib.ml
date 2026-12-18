// Library module exporting `scale_and_clamp` and instantiating `clamp<i64>` with `linkonce` linkage.

fn clamp<T>(x: T, lo: T, hi: T) -> T {
    if x < lo {
        return lo;
    }
    if x > hi {
        return hi;
    }
    return x;
}

export fn scale_and_clamp(x: i64, factor: i64) -> i64 {
    return clamp<i64>(x * factor, 0, 80);
}
