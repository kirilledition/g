//! Checked NumPy conversion and immutable native-backed array ownership.

use std::sync::Arc;

use numpy::ndarray::{Array, ArrayView, ArrayView1, ArrayView2, ArrayView3, IntoDimension, Ix1, Ix2};
use numpy::{
    Element, IntoPyArray, PyArray, PyArray1, PyArray2, PyArray3, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods, dtype,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use g_engine as native_engine;
use g_genotype as native_genotype;
use g_output as native_output;

use super::{BackendKind, BatchStatistics, PyJaxBackendError};

/// Retain the quantitative input allocation and restore the binary kernels' original input type.
pub(super) fn numeric_input(
    py: Python<'_>,
    kind: BackendKind,
    shape: impl IntoDimension,
    values: Vec<f64>,
) -> Result<Bound<'_, PyUntypedArray>, PyJaxBackendError> {
    let dimensions = shape.into_dimension();
    let array = match kind {
        BackendKind::Linear => {
            Array::from_shape_vec(dimensions, values).map(|array| array.into_pyarray(py).as_untyped().clone())
        }
        BackendKind::BinaryScore | BackendKind::BinaryFirth => {
            #[expect(clippy::cast_possible_truncation, reason = "Binary association uses float32 input arrays.")]
            let binary_values = values.into_iter().map(|value| value as f32).collect();
            Array::from_shape_vec(dimensions, binary_values).map(|array| array.into_pyarray(py).as_untyped().clone())
        }
    };
    array.map_err(|error| PyJaxBackendError::InvalidInput(format!("Invalid backend input shape: {error}")))
}

#[pyclass(frozen)]
struct Packed8ArrayOwner {
    values: native_genotype::PooledPacked8Buffer,
}

#[pyclass(frozen)]
struct CompressedPacked8BatchOwner {
    batch: native_genotype::CompressedPacked8Batch,
}

#[pyclass(frozen)]
struct HardcallOwner {
    matrix: native_genotype::HardcallMatrix,
}

pub(super) fn hardcall_view(
    py: Python<'_>,
    matrix: native_genotype::HardcallMatrix,
    start: usize,
    count: usize,
    samples: usize,
) -> Result<Bound<'_, PyArray2<u32>>, PyJaxBackendError> {
    let owner = Bound::new(py, HardcallOwner { matrix }).map_err(PyJaxBackendError::Python)?;
    let words = start
        .checked_add(count)
        .and_then(|stop| owner.get().matrix.rows(start..stop, samples))
        .ok_or_else(|| PyJaxBackendError::InvalidInput("Invalid hardcall range or sample count.".to_string()))?;
    let view = ArrayView2::from_shape((count, words.len() / count), words)
        .map_err(|error| PyJaxBackendError::InvalidInput(format!("Invalid hardcall shape: {error}")))?;
    // SAFETY: the frozen Python owner pins the immutable source matrix through
    // the last view, even if the process cache evicts it during a transfer.
    let array = unsafe { PyArray2::borrow_from_array(&view, owner.clone().into_any()) };
    array.readwrite().make_nonwriteable();
    Ok(array)
}

pub(super) struct CompressedBatchArrays<'py> {
    pub(super) slab: Bound<'py, PyArray1<u8>>,
    pub(super) metadata: Bound<'py, PyArray2<u32>>,
}

#[pyclass(frozen)]
struct SampleSelectionArrayOwner {
    file_indices: Arc<[u32]>,
}

pub(super) fn into_python_sample_selection(
    py: Python<'_>,
    file_indices: Arc<[u32]>,
) -> PyResult<Bound<'_, PyArray1<u32>>> {
    let owner = Bound::new(py, SampleSelectionArrayOwner { file_indices })?;
    let selection_view = ArrayView1::from(&owner.get().file_indices[..]);
    let selected_sample_indices = unsafe {
        // The frozen private owner retains immutable Arc storage as the
        // ndarray base until Python finishes its one group-level upload.
        PyArray1::borrow_from_array(&selection_view, owner.clone().into_any())
    };
    selected_sample_indices.readwrite().make_nonwriteable();
    Ok(selected_sample_indices)
}

pub(super) fn compressed_batch_arrays(
    py: Python<'_>,
    batch: native_genotype::CompressedPacked8Batch,
    logical_variant_count: usize,
) -> Result<CompressedBatchArrays<'_>, PyJaxBackendError> {
    let owner = Bound::new(py, CompressedPacked8BatchOwner { batch }).map_err(PyJaxBackendError::Python)?;
    let slab_view = ArrayView1::from(owner.get().batch.raw_deflate_slab());
    let slab = unsafe {
        // Both immutable arrays retain the frozen owner, preventing pooled
        // storage reuse before asynchronous device transfer consumes it.
        PyArray1::borrow_from_array(&slab_view, owner.clone().into_any())
    };
    slab.readwrite().make_nonwriteable();
    let metadata = metadata_view(&owner, logical_variant_count)?;
    Ok(CompressedBatchArrays { slab, metadata })
}

#[cfg(target_os = "linux")]
pub(super) fn compressed_metadata(
    py: Python<'_>,
    batch: native_genotype::CompressedPacked8Batch,
    logical_variant_count: usize,
) -> Result<Bound<'_, PyArray2<u32>>, PyJaxBackendError> {
    let owner = Bound::new(py, CompressedPacked8BatchOwner { batch }).map_err(PyJaxBackendError::Python)?;
    metadata_view(&owner, logical_variant_count)
}

fn metadata_view<'py>(
    owner: &Bound<'py, CompressedPacked8BatchOwner>,
    logical_variant_count: usize,
) -> Result<Bound<'py, PyArray2<u32>>, PyJaxBackendError> {
    let batch = &owner.get().batch;
    let metadata_view = match batch.scheduled_member_metadata() {
        Some(schedule) => ArrayView2::from_shape((logical_variant_count, 4), schedule.as_flattened()),
        None => ArrayView2::from_shape((logical_variant_count, 3), batch.member_metadata()),
    }
    .map_err(|error| PyJaxBackendError::InvalidInput(format!("invalid compressed packed8 metadata shape: {error}")))?;
    let metadata = unsafe {
        // The same owner retains the metadata allocation until its final view
        // is released. Neither view permits Python-side mutation.
        PyArray2::borrow_from_array(&metadata_view, owner.clone().into_any())
    };
    metadata.readwrite().make_nonwriteable();
    Ok(metadata)
}

pub(super) fn into_python_genotype_batch(
    py: Python<'_>,
    genotypes: native_genotype::OwnedGenotypeBuffer,
    variant_count: usize,
    sample_count: usize,
    kind: BackendKind,
) -> Result<Py<PyAny>, PyJaxBackendError> {
    match genotypes {
        native_genotype::OwnedGenotypeBuffer::Dosage(values) => {
            Ok(numeric_input(py, kind, (variant_count, sample_count), values)?.into_any().unbind())
        }
        native_genotype::OwnedGenotypeBuffer::BinaryDosage(values) => {
            if matches!(kind, BackendKind::Linear) {
                return Err(PyJaxBackendError::InvalidInput(
                    "Linear association requires binary64 dosages.".to_string(),
                ));
            }
            let array = Array::from_shape_vec((variant_count, sample_count), values)
                .map_err(|error| PyJaxBackendError::InvalidInput(format!("Invalid backend input shape: {error}")))?;
            Ok(array.into_pyarray(py).into_any().unbind())
        }
        native_genotype::OwnedGenotypeBuffer::Packed8(values) => {
            let owner = Bound::new(py, Packed8ArrayOwner { values }).map_err(PyJaxBackendError::Python)?;
            let array_view = ArrayView3::from_shape((variant_count, sample_count, 2), &owner.get().values[..])
                .map_err(|error| PyJaxBackendError::InvalidInput(format!("Invalid packed8 genotype shape: {error}")))?;
            let values = unsafe {
                // The frozen private owner never mutates or reallocates its buffer. The ndarray
                // receives an owned reference to that owner as its base, so the pooled allocation
                // cannot be returned until the final ndarray reference is dropped.
                PyArray3::borrow_from_array(&array_view, owner.clone().into_any())
            };
            values.readwrite().make_nonwriteable();
            Ok(values.into_any().unbind())
        }
    }
}

pub(super) fn parse_host_materialized_batch(
    py: Python<'_>,
    payload: &Bound<'_, PyAny>,
    output_statistics: BatchStatistics,
    logical_variant_count: usize,
    kind: BackendKind,
) -> PyResult<native_engine::MaterializedAssociationBatch> {
    let association_payload = payload.getattr("association")?;
    let association = parse_host_association_batch(py, &association_payload, logical_variant_count, kind)?;
    let raw_statistics_payload = payload.getattr("raw_packed8_statistics")?;
    let genotype_statistics = match (output_statistics, raw_statistics_payload.is_none()) {
        (BatchStatistics::Decoded(statistics), true) => {
            native_engine::MaterializedGenotypeStatistics::Ready(statistics)
        }
        (BatchStatistics::Cached(columns), true) => native_engine::MaterializedGenotypeStatistics::Cached(columns),
        (BatchStatistics::Decoded(_) | BatchStatistics::Cached(_), false) => {
            return Err(PyValueError::new_err(
                "Association output with native columns unexpectedly included packed8 raw statistics.",
            ));
        }
        (BatchStatistics::Packed8(_), true) => {
            return Err(PyValueError::new_err(
                "Compressed packed8 association output omitted its raw genotype statistics.",
            ));
        }
        (BatchStatistics::Packed8(output_columns), false) => {
            native_engine::MaterializedGenotypeStatistics::Packed8Raw {
                statistics: parse_packed8_raw_statistics(py, &raw_statistics_payload, logical_variant_count)?,
                output_columns,
            }
        }
    };
    Ok(native_engine::MaterializedAssociationBatch { association, genotype_statistics })
}

fn parse_packed8_raw_statistics(
    py: Python<'_>,
    payload: &Bound<'_, PyAny>,
    logical_variant_count: usize,
) -> PyResult<native_genotype::Packed8RawStatistics> {
    let dosage_sums =
        parse_host_vector::<u64>(py, &payload.getattr("dosage_sums")?, "dosage_sums", logical_variant_count)?;
    let dosage_square_sums = parse_host_vector::<u64>(
        py,
        &payload.getattr("dosage_square_sums")?,
        "dosage_square_sums",
        logical_variant_count,
    )?;
    let statuses = parse_host_vector::<u32>(py, &payload.getattr("statuses")?, "statuses", logical_variant_count)?;
    let selected_sample_count = payload.getattr("selected_sample_count")?.extract::<usize>()?;
    Ok(native_genotype::Packed8RawStatistics { dosage_sums, dosage_square_sums, statuses, selected_sample_count })
}

fn parse_host_vector<ElementType: Element + Copy>(
    py: Python<'_>,
    payload: &Bound<'_, PyAny>,
    label: &str,
    expected_value_count: usize,
) -> PyResult<Vec<ElementType>> {
    let values = payload.cast::<PyUntypedArray>()?;
    if !values.dtype().is_equiv_to(&dtype::<ElementType>(py)) {
        return Err(PyValueError::new_err(format!("{label} must use {} dtype.", dtype::<ElementType>(py))));
    }
    let values = values.cast::<PyArray<ElementType, Ix1>>()?.readonly();
    if values.shape() != [expected_value_count] {
        return Err(PyValueError::new_err(format!(
            "{label} shape {:?} does not match logical variant count {expected_value_count}.",
            values.shape()
        )));
    }
    Ok(copy_array_values(&values.as_array()))
}

fn parse_host_association_batch(
    py: Python<'_>,
    payload: &Bound<'_, PyAny>,
    logical_variant_count: usize,
    kind: BackendKind,
) -> PyResult<native_output::Regenie2StatisticBatch> {
    // Use the requested mode, never the returned dtype, to select the writer's precision.
    match kind {
        BackendKind::Linear => {
            let columns = parse_statistic_columns::<f64>(py, payload, logical_variant_count)?;
            if columns.correction_code.is_some() {
                return Err(PyValueError::new_err("Linear association must not include binary correction codes."));
            }
            Ok(native_output::Regenie2StatisticBatch::Linear(columns))
        }
        BackendKind::BinaryScore => parse_statistic_columns::<f32>(py, payload, logical_variant_count)
            .map(native_output::Regenie2StatisticBatch::Binary),
        BackendKind::BinaryFirth => {
            let columns = parse_statistic_columns::<f64>(py, payload, logical_variant_count)?;
            if columns.correction_code.is_none() {
                return Err(PyValueError::new_err("Binary Firth association requires correction codes."));
            }
            Ok(native_output::Regenie2StatisticBatch::BinaryFirth(columns))
        }
    }
}

fn parse_statistic_columns<Value: Element + Copy>(
    py: Python<'_>,
    payload: &Bound<'_, PyAny>,
    logical_variant_count: usize,
) -> PyResult<native_output::StatisticColumns<Value>> {
    let beta_object = payload.getattr("beta")?;
    let standard_error_object = payload.getattr("standard_error")?;
    let chi_squared_object = payload.getattr("chi_squared")?;
    let log10_p_value_object = payload.getattr("log10_p_value")?;
    let beta = beta_object.cast::<PyUntypedArray>()?;
    let standard_error = standard_error_object.cast::<PyUntypedArray>()?;
    let chi_squared = chi_squared_object.cast::<PyUntypedArray>()?;
    let log10_p_value = log10_p_value_object.cast::<PyUntypedArray>()?;
    let observed_dtype = beta.dtype();
    for (label, values) in
        [("standard_error", standard_error), ("chi_squared", chi_squared), ("log10_p_value", log10_p_value)]
    {
        if !values.dtype().is_equiv_to(&observed_dtype) {
            return Err(PyValueError::new_err(format!("{label} dtype must match beta dtype.")));
        }
    }
    if !observed_dtype.is_equiv_to(&dtype::<Value>(py)) {
        return Err(PyValueError::new_err(format!(
            "Host association statistics must use {} dtype.",
            dtype::<Value>(py)
        )));
    }
    let beta = beta.cast::<PyArray<Value, Ix2>>()?.readonly();
    let standard_error = standard_error.cast::<PyArray<Value, Ix2>>()?.readonly();
    let chi_squared = chi_squared.cast::<PyArray<Value, Ix2>>()?.readonly();
    let log10_p_value = log10_p_value.cast::<PyArray<Value, Ix2>>()?.readonly();
    let expected_shape = beta.shape();
    for (label, observed_shape) in [
        ("standard_error", standard_error.shape()),
        ("chi_squared", chi_squared.shape()),
        ("log10_p_value", log10_p_value.shape()),
    ] {
        if observed_shape != expected_shape {
            return Err(PyValueError::new_err(format!(
                "{label} shape {observed_shape:?} does not match beta shape {expected_shape:?}."
            )));
        }
    }
    let (trait_count, materialized_variant_count) = (expected_shape[0], expected_shape[1]);
    if logical_variant_count != materialized_variant_count {
        return Err(PyValueError::new_err(format!(
            "materialized variant count {materialized_variant_count} does not match logical variant count {logical_variant_count}."
        )));
    }
    let correction_code_object = payload.getattr("correction_code")?;
    let correction_code = if correction_code_object.is_none() {
        None
    } else {
        Some(parse_correction_codes(
            py,
            correction_code_object.cast::<PyUntypedArray>()?,
            trait_count,
            logical_variant_count,
        )?)
    };
    Ok(native_output::StatisticColumns {
        trait_count,
        variant_count: logical_variant_count,
        beta: copy_array_values(&beta.as_array()),
        standard_error: copy_array_values(&standard_error.as_array()),
        chi_squared: copy_array_values(&chi_squared.as_array()),
        log10_p_value: copy_array_values(&log10_p_value.as_array()),
        correction_code,
    })
}

fn copy_array_values<ElementType: Element + Copy, Dimension: numpy::ndarray::Dimension>(
    values: &ArrayView<'_, ElementType, Dimension>,
) -> Vec<ElementType> {
    // JAX may return a read-only NumPy view of device-owned CPU storage. The
    // asynchronous writer needs an independent allocation, not merely a live
    // Python reference or a NumPy writeability flag. Arrow subsequently takes
    // ownership of this Vec without another statistic-value copy.
    match values.as_slice() {
        Some(contiguous_values) => contiguous_values.to_vec(),
        None => values.iter().copied().collect(),
    }
}

fn parse_correction_codes(
    py: Python<'_>,
    values: &Bound<'_, PyUntypedArray>,
    trait_count: usize,
    logical_variant_count: usize,
) -> PyResult<Vec<u8>> {
    if !values.dtype().is_equiv_to(&dtype::<u8>(py)) {
        return Err(PyValueError::new_err("correction_code must use uint8 dtype."));
    }
    let values = values.cast::<PyArray<u8, Ix2>>()?.readonly();
    if values.shape() != [trait_count, logical_variant_count] {
        return Err(PyValueError::new_err(format!(
            "correction_code shape {:?} does not match statistic shape ({trait_count}, {logical_variant_count}).",
            values.shape()
        )));
    }
    Ok(copy_array_values(&values.as_array()))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use numpy::ndarray::{Array2, ShapeBuilder, s};
    use numpy::{PyArray1, PyArray2, PyArrayMethods};
    use pyo3::prelude::*;

    use super::{BackendKind, copy_array_values, native_output, numeric_input, parse_host_association_batch};

    fn with_numpy(test: impl FnOnce(Python<'_>) -> PyResult<()>) -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            // A cargo test embeds the base interpreter even when uv installed
            // the project's NumPy in its virtual environment.
            if py.import("importlib.util")?.call_method1("find_spec", ("numpy",))?.is_none() {
                let environment = std::env::var_os("UV_PROJECT_ENVIRONMENT")
                    .map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".venv"), PathBuf::from);
                let version = py.version_info();
                let packages = if cfg!(windows) {
                    environment.join("Lib/site-packages")
                } else {
                    environment.join(format!("lib/python{}.{}/site-packages", version.major, version.minor))
                };
                py.import("sys")?.getattr("path")?.call_method1("append", (packages.as_os_str(),))?;
            }
            py.import("numpy")?;
            test(py)
        })
    }

    fn association<'py>(py: Python<'py>, values: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let payload = py.import("types")?.getattr("SimpleNamespace")?.call0()?;
        for column in ["beta", "standard_error", "chi_squared", "log10_p_value"] {
            payload.setattr(column, values)?;
        }
        payload.setattr("correction_code", py.None())?;
        Ok(payload)
    }

    #[test]
    fn numeric_inputs_and_results_preserve_mode_specific_precision_and_ownership() -> PyResult<()> {
        with_numpy(|py| {
            let exact = 1.0_f64.next_up();
            let matrix = numeric_input(py, BackendKind::Linear, (3, 2), vec![exact, 4.0, 2.0, 5.0, 3.0, 6.0])
                .expect("valid input shape");
            let transposed = matrix.getattr("T")?;
            let payload = association(py, &transposed)?;
            let batch = parse_host_association_batch(py, &payload, 3, BackendKind::Linear)?;
            matrix.call_method1("fill", (0,))?;
            let native_output::Regenie2StatisticBatch::Linear(columns) = batch else {
                panic!("quantitative output must be float64");
            };
            for column in [columns.beta, columns.standard_error, columns.chi_squared, columns.log10_p_value] {
                assert_eq!(column, [exact, 2.0, 3.0, 4.0, 5.0, 6.0]);
            }
            let mean = numeric_input(py, BackendKind::Linear, 1, vec![exact]).expect("one mean");
            assert_eq!(mean.cast::<PyArray1<f64>>()?.readonly().as_slice()?, &[exact]);
            assert!(numeric_input(py, BackendKind::Linear, 2, vec![exact]).is_err());
            for kind in [BackendKind::BinaryScore, BackendKind::BinaryFirth] {
                let binary_input = numeric_input(py, kind, (1, 1), vec![exact]).expect("binary input");
                assert_eq!(binary_input.cast::<PyArray2<f32>>()?.readonly().as_slice()?, &[1.0_f32]);
            }
            let scores = PyArray2::<f32>::from_vec2(py, &[vec![1.0]])?;
            let binary = association(py, scores.as_any())?;
            binary.setattr("correction_code", PyArray2::<u8>::from_vec2(py, &[vec![1]])?)?;
            let result = parse_host_association_batch(py, &binary, 1, BackendKind::BinaryScore)?;
            let native_output::Regenie2StatisticBatch::Binary(columns) = result else {
                panic!("binary score-only output must be float32");
            };
            assert_eq!(columns.beta, [1.0_f32]);
            assert_eq!(columns.correction_code, Some(vec![1]));
            Ok(())
        })
    }

    #[test]
    fn firth_preserves_float64_statistics_and_owns_correction_codes() -> PyResult<()> {
        with_numpy(|py| {
            let exact = 1.0_f64.next_up();
            let values = PyArray2::<f64>::from_vec2(py, &[vec![1.0, exact]])?;
            let codes = PyArray2::<u8>::from_vec2(py, &[vec![0, 2]])?;
            let payload = association(py, values.as_any())?;
            payload.setattr("correction_code", &codes)?;
            let result = parse_host_association_batch(py, &payload, 2, BackendKind::BinaryFirth)?;
            values.call_method1("fill", (0,))?;
            codes.call_method1("fill", (0,))?;
            let native_output::Regenie2StatisticBatch::BinaryFirth(columns) = result else {
                panic!("binary Firth output must be float64 with correction codes");
            };
            for column in [columns.beta, columns.standard_error, columns.chi_squared, columns.log10_p_value] {
                assert_eq!(column, [1.0, exact]);
            }
            assert_eq!(columns.correction_code, Some(vec![0, 2]));
            Ok(())
        })
    }

    #[test]
    fn host_statistics_reject_precision_and_shape_mismatches() -> PyResult<()> {
        with_numpy(|py| {
            let quantitative = numeric_input(py, BackendKind::Linear, (1, 2), vec![1.0, 2.0]).expect("QT input");
            let binary = numeric_input(py, BackendKind::BinaryScore, (1, 2), vec![1.0, 2.0]).expect("BT input");
            let payload = association(py, binary.as_any())?;
            let parse_wide = |kind| parse_host_association_batch(py, &payload, 2, kind);
            for kind in [BackendKind::Linear, BackendKind::BinaryFirth] {
                assert!(parse_wide(kind).unwrap_err().to_string().contains("float64"));
            }
            payload.setattr("beta", &quantitative)?;
            for kind in [BackendKind::Linear, BackendKind::BinaryFirth] {
                assert!(parse_wide(kind).unwrap_err().to_string().contains("standard_error dtype"));
            }
            let payload = association(py, quantitative.as_any())?;
            let parse = |kind, count| parse_host_association_batch(py, &payload, count, kind);
            assert!(parse(BackendKind::BinaryScore, 2).unwrap_err().to_string().contains("float32"));
            assert!(parse(BackendKind::BinaryFirth, 2).unwrap_err().to_string().contains("correction codes"));
            assert!(parse(BackendKind::Linear, 1).unwrap_err().to_string().contains("logical variant count"));
            payload.setattr("chi_squared", quantitative.getattr("T")?)?;
            assert!(parse(BackendKind::Linear, 2).unwrap_err().to_string().contains("chi_squared shape"));
            payload.setattr("chi_squared", &quantitative)?;
            payload.setattr("correction_code", &binary)?;
            assert!(parse(BackendKind::BinaryFirth, 2).unwrap_err().to_string().contains("uint8"));
            payload.setattr("correction_code", PyArray2::<u8>::from_vec2(py, &[vec![1, 1]])?)?;
            assert!(parse(BackendKind::Linear, 2).unwrap_err().to_string().contains("correction codes"));
            Ok(())
        })
    }

    #[test]
    fn contiguous_statistics_keep_trait_major_order() {
        let statistics = Array2::from_shape_vec((2, 3), vec![0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0])
            .expect("statistic dimensions match storage");
        assert_eq!(copy_array_values(&statistics.view()), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn fortran_contiguous_statistics_keep_trait_major_order() {
        let statistics = Array2::from_shape_vec((2, 3).f(), vec![0.0_f32, 3.0, 1.0, 4.0, 2.0, 5.0])
            .expect("column-major statistic dimensions match storage");
        assert!(statistics.as_slice_memory_order().is_some());
        assert!(statistics.as_slice().is_none());
        assert_eq!(copy_array_values(&statistics.view()), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn strided_statistics_keep_trait_major_order() {
        let statistics =
            Array2::from_shape_vec((2, 6), vec![0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
                .expect("statistic dimensions match storage");
        assert_eq!(copy_array_values(&statistics.slice(s![.., ..;2])), vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
    }

    #[test]
    fn materialized_statistics_own_storage_after_source_mutation() {
        let mut statistics = Array2::from_shape_vec((2, 3), vec![0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0])
            .expect("statistic dimensions match storage");
        let owned_statistics = copy_array_values(&statistics.view());
        statistics.fill(99.0);
        drop(statistics);
        assert_eq!(owned_statistics, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn strided_correction_codes_keep_trait_major_order() {
        let codes = Array2::from_shape_vec((2, 4), vec![0_u8, 1, 2, 3, 4, 5, 6, 7])
            .expect("correction dimensions match storage");
        assert_eq!(copy_array_values(&codes.slice(s![.., ..;2])), vec![0, 2, 4, 6]);
    }
}
