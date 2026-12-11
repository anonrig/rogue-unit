//! Compiles the simdutf C++ competitor.

fn main() {
    println!("cargo::rerun-if-changed=cpp");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .define("NDEBUG", None)
        .warnings(false)
        .file("cpp/shim.cpp")
        .compile("simdutf_shim");
}
