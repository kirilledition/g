#[cfg(not(target_pointer_width = "64"))]
compile_error!("g requires a 64-bit target.");

mod api;
mod error;
mod regenie;
mod sample;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;

pub use api::*;

/// Keep the historical finite float32 range without rounding stored table inputs.
#[allow(clippy::cast_possible_truncation)]
fn fits_finite_float32(value: f64) -> bool {
    (value as f32).is_finite()
}
