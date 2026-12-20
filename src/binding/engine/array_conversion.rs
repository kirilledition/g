//! Checked NumPy conversion and immutable native-backed array ownership.

use std::sync::Arc;

use numpy::ndarray::{Array2, ArrayView, ArrayView1, ArrayView2, ArrayView3, Ix1, Ix2};
use numpy::{
    Element, IntoPyArray, PyArray, PyArray1, PyArray2, PyArray3, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray2,
    PyUntypedArray, PyUntypedArrayMethods, dtype,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use g_engine as native_engine;
use g_genotype as native_genotype;
use g_output as native_output;

use super::{BackendKind, PyJaxBackendError};

#[pyclass(frozen)]
struct Packed8ArrayOwner {
    values: native_genotype::PooledPacked8Buffer,
}

#[pyclass(frozen)]
struct CompressedPacked8BatchOwner {
    batch: native_genotype::CompressedPacked8Batch,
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
    let metadata_view = ArrayView2::from_shape((logical_variant_count, 3), owner.get().batch.member_metadata())
        .map_err(|error| {
            PyJaxBackendError::InvalidInput(format!("invalid compressed packed8 metadata shape: {error}"))
        })?;
    let metadata = unsafe {
        // The same owner retains the metadata allocation until its final view
        // is released. Neither view permits Python-side mutation.
        PyArray2::borrow_from_array(&metadata_view, owner.clone().into_any())
    };
    metadata.readwrite().make_nonwriteable();
    Ok(CompressedBatchArrays { slab, metadata })
}

fn into_python_dosages<Value: Element>(
    py: Python<'_>,
    values: Vec<Value>,
    variant_count: usize,
    sample_count: usize,
) -> Py<PyAny> {
    Array2::from_shape_vec((variant_count, sample_count), values)
        .expect("engine-validated dosage matrix shape")
        .into_pyarray(py)
        .into_any()
        .unbind()
}

pub(super) fn into_python_genotype_batch(
    py: Python<'_>,
    genotypes: native_genotype::OwnedGenotypeBuffer,
    variant_count: usize,
    sample_count: usize,
) -> PyResult<Py<PyAny>> {
    match genotypes {
        native_genotype::OwnedGenotypeBuffer::Dosage(values)
        | native_genotype::OwnedGenotypeBuffer::OrientedDosage(values) => {
            Ok(into_python_dosages(py, values, variant_count, sample_count))
        }
        native_genotype::OwnedGenotypeBuffer::OrientedDosage64(values) => {
            Ok(into_python_dosages(py, values, variant_count, sample_count))
        }
        native_genotype::OwnedGenotypeBuffer::Packed8(values) => {
            let owner = Bound::new(py, Packed8ArrayOwner { values })?;
            let array_view = ArrayView3::from_shape((variant_count, sample_count, 2), &owner.get().values[..])
                .map_err(|error| PyValueError::new_err(format!("Invalid packed8 genotype shape: {error}")))?;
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
    kind: BackendKind,
    output_statistics: Option<g_genotype_contracts::ChunkOutputStatistics>,
    logical_variant_count: usize,
) -> PyResult<native_engine::MaterializedAssociationBatch> {
    let association_payload = payload.getattr("association")?;
    let association = parse_host_association_batch(py, &association_payload, kind, logical_variant_count)?;
    let raw_statistics_payload = payload.getattr("raw_packed8_statistics")?;
    let genotype_statistics = match (output_statistics, raw_statistics_payload.is_none()) {
        (Some(statistics), true) => native_engine::MaterializedGenotypeStatistics::Ready(statistics),
        (Some(_), false) => {
            return Err(PyValueError::new_err(
                "Host-decoded association output unexpectedly included packed8 raw statistics.",
            ));
        }
        (None, true) => {
            return Err(PyValueError::new_err(
                "Compressed packed8 association output omitted its raw genotype statistics.",
            ));
        }
        (None, false) => native_engine::MaterializedGenotypeStatistics::Packed8Raw(parse_packed8_raw_statistics(
            py,
            &raw_statistics_payload,
            logical_variant_count,
        )?),
    };
    // This scalar was already transferred and checked with the result by materialize_batch.
    let firth_candidate_count = payload.getattr("firth_candidate_count")?.extract::<Option<usize>>()?.unwrap_or(0);
    Ok(native_engine::MaterializedAssociationBatch { association, genotype_statistics, firth_candidate_count })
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

fn read_statistic_matrix<'py, ElementType: Element>(
    payload: &Bound<'py, PyAny>,
    label: &str,
    beta_shape: Option<&[usize]>,
) -> PyResult<PyReadonlyArray2<'py, ElementType>> {
    let object = payload.getattr(label)?;
    let values = object.cast::<PyUntypedArray>()?;
    let expected_dtype = dtype::<ElementType>(payload.py());
    if !values.dtype().is_equiv_to(&expected_dtype) {
        return Err(PyValueError::new_err(format!("{label} must use {expected_dtype} dtype.")));
    }
    if let Some(expected_shape) = beta_shape
        && values.shape() != expected_shape
    {
        return Err(PyValueError::new_err(format!(
            "{label} shape {:?} does not match beta shape {expected_shape:?}.",
            values.shape()
        )));
    }
    Ok(values.cast::<PyArray2<ElementType>>()?.readonly())
}

fn parse_host_association_batch(
    py: Python<'_>,
    payload: &Bound<'_, PyAny>,
    kind: BackendKind,
    logical_variant_count: usize,
) -> PyResult<native_output::Regenie2StatisticBatch> {
    let beta = read_statistic_matrix::<f32>(payload, "beta", None)?;
    let (trait_count, materialized_variant_count) = (beta.shape()[0], beta.shape()[1]);
    if logical_variant_count != materialized_variant_count {
        return Err(PyValueError::new_err(format!(
            "materialized variant count {materialized_variant_count} does not match logical variant count {logical_variant_count}."
        )));
    }
    let standard_error = read_statistic_matrix::<f32>(payload, "standard_error", Some(beta.shape()))?;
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
    let test_statistics = match kind {
        BackendKind::Linear => {
            let chi_squared = read_statistic_matrix::<f64>(payload, "chi_squared", Some(beta.shape()))?;
            let log10_p_value = read_statistic_matrix::<f64>(payload, "log10_p_value", Some(beta.shape()))?;
            native_output::Regenie2TestStatistics::Linear {
                chi_squared: copy_array_values(&chi_squared.as_array()),
                log10_p_value: copy_array_values(&log10_p_value.as_array()),
            }
        }
        BackendKind::BinaryScore | BackendKind::BinaryFirth => {
            let chi_squared = read_statistic_matrix::<f32>(payload, "chi_squared", Some(beta.shape()))?;
            let log10_p_value = read_statistic_matrix::<f32>(payload, "log10_p_value", Some(beta.shape()))?;
            native_output::Regenie2TestStatistics::Binary {
                chi_squared: copy_array_values(&chi_squared.as_array()),
                log10_p_value: copy_array_values(&log10_p_value.as_array()),
            }
        }
    };
    Ok(native_output::Regenie2StatisticBatch {
        trait_count,
        variant_count: logical_variant_count,
        beta: copy_array_values(&beta.as_array()),
        standard_error: copy_array_values(&standard_error.as_array()),
        test_statistics,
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
    use numpy::ndarray::{Array2, ShapeBuilder, s};

    use super::copy_array_values;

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

    #[test]
    fn strided_linear_test_statistics_retain_full_precision_in_trait_major_order() {
        let expected = [1.0_f64, 1.0_f64.next_up(), 2.0_f64, 2.0_f64.next_up()];
        let statistics = Array2::from_shape_vec((2, 4), expected.into_iter().flat_map(|value| [value, 0.0]).collect())
            .expect("linear statistic dimensions match storage");
        let copied = copy_array_values(&statistics.slice(s![.., ..;2]));
        assert_eq!(copied.into_iter().map(f64::to_bits).collect::<Vec<_>>(), expected.map(f64::to_bits));
    }
}
