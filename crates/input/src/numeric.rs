//! Trait-specific numeric input shared by sample tables and lazy LOCO rows.

use std::num::ParseFloatError;

/// Parse quantitative tokens directly in binary64. Binary tests retain their
/// original binary32 rounding and overflow checks even in shared f64 storage.
pub(crate) fn parse_trait_number(value: &str, is_binary_trait: bool) -> Result<f64, ParseFloatError> {
    if is_binary_trait { value.parse::<f32>().map(f64::from) } else { value.parse::<f64>() }
}
