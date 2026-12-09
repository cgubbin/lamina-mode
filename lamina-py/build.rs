use std::{env, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=native/fp_env.cpp");
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    let python = env::var("PYO3_PYTHON").unwrap_or_else(|_| "python3".to_owned());
    let output = Command::new(python)
        .args([
            "-c",
            "import sysconfig; print(sysconfig.get_path('include'))",
        ])
        .output()
        .expect("Python headers must be available when building the native boundary");
    assert!(output.status.success(), "could not locate Python headers");
    let include = String::from_utf8(output.stdout).expect("Python include path must be UTF-8");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("native/fp_env.cpp")
        .include(include.trim())
        .cpp_link_stdlib(None);
    if !build.get_compiler().is_like_msvc() {
        build
            .flag("-std=c++17")
            .flag("-fno-fast-math")
            .flag("-frounding-math")
            .flag("-fno-exceptions")
            .flag("-fno-rtti");
    }
    build.compile("lamina_fp_boundary");
}
