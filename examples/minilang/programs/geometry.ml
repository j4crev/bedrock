// Showcase program: structs, field mutation, tagged enums, pattern matching,
// monomorphized generics (`clamp<T>`), loops, checked division, and C FFI printing.

struct Point {
    x: i64,
    y: i64,
}

enum Shape {
    Dot,
    Rect(f64, f64),
    Circle(f64),
}

fn clamp<T>(x: T, lo: T, hi: T) -> T {
    if x < lo {
        return lo;
    }
    if x > hi {
        return hi;
    }
    return x;
}

fn manhattan(p: Point) -> i64 {
    return p.x + p.y;
}

fn area(s: Shape) -> f64 {
    let result: f64 = 0.0;
    match s {
        Shape::Dot => {
            result = 0.0;
        }
        Shape::Rect(w, h) => {
            result = w * h;
        }
        Shape::Circle(r) => {
            result = 3.125 * r * r;
        }
    }
    return result;
}

fn main() -> i64 {
    println("geometry demo");

    // Struct allocation + field mutation (registered with composite DWARF type `@Point`)
    let pt = Point { x: 0, y: 0 };
    let i = 1;
    while i <= 5 {
        pt.x = pt.x + i;
        pt.y = pt.y + i * 2;
        i = i + 1;
    }
    // pt.x = 15, pt.y = 30 -> manhattan = 45
    print_i64(manhattan(pt));

    // Tagged enum construction + pattern matching
    let rect = Shape::Rect(3.5, 4.0);
    let circ = Shape::Circle(2.0);
    let dot = Shape::Dot;
    // 14.0 + 12.5 - 1.25 = 25.25 (after subtracting 1.25 via checked float/int ops)
    let total_area = area(rect) + area(circ) + area(dot) - 1.25;
    print_f64(total_area);

    // Monomorphized generic `clamp<T>` instantiated for both `i64` and `f64`
    let c_int = clamp<i64>(200 / 2, 0, 10);
    let c_flt = clamp<f64>(9.75, 0.0, 3.5);
    print_i64(c_int);
    print_f64(c_flt);

    return 0;
}
