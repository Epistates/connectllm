fn main() {
    let root = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let shipped = root.join("README.md");
    let readme = if shipped.is_file() {
        shipped
    } else {
        root.join("../../README.md")
    };
    println!("cargo:rerun-if-changed={}", readme.display());
    println!("cargo:rustc-env=CONNECTLLM_README={}", readme.display());
}
