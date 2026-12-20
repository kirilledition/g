// Stage the original documents for Maturin without writing to the Python source tree.
use std::{env, fs, path::PathBuf};

fn main() {
    let output_directory = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo must provide OUT_DIR"));
    for (source, filename) in [
        ("CITATION.cff", "CITATION.cff"),
        ("vendor/openxla/LICENSE", "OpenXLA-LICENSE.txt"),
        ("vendor/openxla/README-provenance.md", "OpenXLA-README.md"),
        ("crates/compute-cuda/native/README-kernel-provenance.md", "firth-components.md"),
        ("crates/genotype-cuda/native/README-kernel-provenance.md", "packed8.md"),
    ] {
        println!("cargo:rerun-if-changed={source}");
        fs::copy(source, output_directory.join(filename))
            .unwrap_or_else(|error| panic!("Failed to stage {source}: {error}"));
    }
}
