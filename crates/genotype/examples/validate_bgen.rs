//! Validate every sample's stored probabilities before scheduling association.
//!
//! Build with `cargo build --locked --release -p g-genotype --example validate_bgen`.
//! Run `env -u HOME -u XDG_CACHE_HOME validate_bgen <input.bgen>`. Compatibility describes the
//! probability encoding only. It does not establish the execution device.

use std::env;
use std::path::Path;
use std::process::ExitCode;

use g_genotype::{BgenReaderCore, Packed8Compatibility};

fn scan(path: &Path) -> Result<String, &'static str> {
    let reader = BgenReaderCore::open(path).map_err(|_| "Cannot open or index BGEN.")?;
    let sample_count = reader.sample_count();
    let variant_count = reader.variant_count();
    if sample_count == 0 || variant_count == 0 {
        return Err("BGEN must contain samples and variants.");
    }
    let compatibility = reader.packed8_compatibility_with_cache().map_err(|_| "BGEN probability validation failed.")?;
    let encoding = match compatibility {
        Packed8Compatibility::Compatible => "packed8",
        Packed8Compatibility::RequiresDosage => "dosage",
    };
    Ok(format!(
        "{{\"sample_count\":{sample_count},\"variant_count\":{variant_count},\"probability_encoding\":\"{encoding}\"}}"
    ))
}

fn run() -> Result<String, &'static str> {
    let mut arguments = env::args_os().skip(1);
    let (Some(path), None) = (arguments.next(), arguments.next()) else {
        return Err("Usage: validate_bgen <input.bgen>");
    };

    // The reader bypasses persistent validation markers only when both cache
    // roots are unset or empty. Require this even for a newly created input.
    for variable in ["XDG_CACHE_HOME", "HOME"] {
        if env::var_os(variable).is_some_and(|value| !value.is_empty()) {
            return Err("Unset HOME and XDG_CACHE_HOME to require an uncached BGEN scan.");
        }
    }
    scan(Path::new(&path))
}

fn main() -> ExitCode {
    match run() {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;

    use super::*;

    fn scan_fixture(bytes: &[u8]) -> Result<String, &'static str> {
        let path = env::temp_dir().join(format!("g-validator-{}.bgen", std::process::id()));
        let mut file = fs::File::create_new(&path).expect("create fixture");
        file.write_all(bytes).expect("write fixture");
        drop(file);
        let result = scan(&path);
        fs::remove_file(path).expect("remove fixture");
        result
    }

    #[test]
    fn requires_nonempty_input_and_checks_beyond_the_first_variant() {
        // Uncompressed Layout 2, one sample, initially no variants.
        let mut bytes = [20_u32, 20, 0, 1, u32::from_le_bytes(*b"bgen"), 8]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(scan_fixture(&bytes), Err("BGEN must contain samples and variants."));

        bytes[8..12].copy_from_slice(&2_u32.to_le_bytes());
        for second_probability in [0, 1] {
            bytes.extend_from_slice(b"\x00\x00\x06\x00secret\x02\x0022");
            bytes.extend_from_slice(&1_u32.to_le_bytes());
            bytes.extend_from_slice(&2_u16.to_le_bytes());
            bytes.extend_from_slice(b"\x01\x00\x00\x00A\x01\x00\x00\x00G");
            bytes.extend_from_slice(&13_u32.to_le_bytes());
            bytes.extend_from_slice(&1_u32.to_le_bytes());
            bytes.extend_from_slice(&[2, 0, 2, 2, 2, 0, 8, 255, second_probability]);
        }
        assert_eq!(scan_fixture(&bytes), Err("BGEN probability validation failed."));
    }
}
