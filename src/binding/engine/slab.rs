//! Ownership bridge from the Rust upload worker to a consumed `DLPack` slab.

use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;

use super::{BatchStatistics, JaxBatch, PyJaxBackendError, array_conversion};

pub(super) fn single_device_pool(py: Python<'_>) -> PyResult<Option<g_genotype_cuda::UploadPool>> {
    let devices = PyModule::import(py, "jax")?.call_method0("local_devices")?;
    if devices.len()? != 1 {
        return Ok(None);
    }
    let device = devices.get_item(0)?;
    if device.getattr("platform")?.extract::<String>()? != "gpu" {
        return Ok(None);
    }
    let ordinal = device.getattr("local_hardware_id")?.extract::<i32>()?;
    Ok(Some(g_genotype_cuda::UploadPool::new(ordinal)))
}

impl From<g_genotype_cuda::UploadError> for PyJaxBackendError {
    fn from(error: g_genotype_cuda::UploadError) -> Self {
        Self::Python(PyRuntimeError::new_err(error.to_string()))
    }
}

pub(crate) struct Upload {
    pub(super) pending: g_genotype_cuda::PendingUpload,
    pub(super) group: Arc<Py<PyAny>>,
    pub(super) input: g_genotype::GenotypeBatch,
}

impl Upload {
    pub(super) fn finish(self, backend: &Py<PyAny>) -> Result<JaxBatch, PyJaxBackendError> {
        // Neither the host copy nor this stream wait needs Python. Only a
        // successfully synchronized buffer may cross the DLPack boundary.
        let slab = self.pending.finish()?;
        let g_genotype::GenotypeBatchPayload::CompressedPacked8(batch) = self.input.payload else {
            return Err(PyJaxBackendError::InvalidInput("Expected a compressed upload.".to_string()));
        };
        Python::attach(|py| {
            let metadata = array_conversion::compressed_metadata(py, batch, self.input.logical_variant_count)?;
            let export = SlabExport { device: slab.device_ordinal(), slab: Mutex::new(Some(slab)) };
            let payload = backend
                .bind(py)
                .call_method1(
                    "finish_native_upload",
                    (self.group.bind(py), export, metadata, self.input.compute_variant_count),
                )
                .map_err(PyJaxBackendError::Python)?;
            Ok(JaxBatch { payload: payload.unbind(), statistics: BatchStatistics::Packed8(None) })
        })
    }
}

// JAX 0.11 consumes the unversioned DLManagedTensor capsule. Keep the
// one-dimensional shape and the slot lease alive in the same allocation.
const CUDA: i32 = 2;
const UNSIGNED_INTEGER: u8 = 1;

#[repr(C)]
struct Tensor {
    data: *mut c_void,
    device_type: i32,
    device_id: i32,
    dimensions: i32,
    code: u8,
    bits: u8,
    lanes: u16,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct ManagedTensor {
    tensor: Tensor,
    context: *mut c_void,
    deleter: unsafe extern "C" fn(*mut Self),
}

const _: () = assert!(size_of::<Tensor>() == 48 && size_of::<ManagedTensor>() == 64);

#[repr(C)]
struct Lease {
    managed: ManagedTensor,
    length: i64,
    _owner: g_genotype_cuda::UploadedSlab,
}

unsafe extern "C" fn release(tensor: *mut ManagedTensor) {
    // SAFETY: managed is the first field of the repr(C) Lease. Exactly one
    // of the unused capsule and the DLPack consumer owns its Box at a time.
    unsafe { drop(Box::from_raw(tensor.cast::<Lease>())) };
}

unsafe extern "C" fn release_unconsumed(capsule: *mut pyo3::ffi::PyObject) {
    // SAFETY: CPython supplies the live capsule to its destructor. A DLPack
    // consumer renames it to used_dltensor on taking ownership.
    unsafe {
        if pyo3::ffi::PyCapsule_IsValid(capsule, c"dltensor".as_ptr()) != 0 {
            release(pyo3::ffi::PyCapsule_GetPointer(capsule, c"dltensor".as_ptr()).cast());
        }
    }
}

#[pyclass(frozen)]
struct SlabExport {
    device: i32,
    slab: Mutex<Option<g_genotype_cuda::UploadedSlab>>,
}

#[pymethods]
impl SlabExport {
    fn __dlpack_device__(&self) -> (i32, i32) {
        (CUDA, self.device)
    }

    #[pyo3(signature = (*, stream=None))]
    fn __dlpack__<'py>(&self, py: Python<'py>, stream: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyCapsule>> {
        // finish synchronized the copy before publication on any consumer stream.
        let _ = stream;
        let slab = self
            .slab
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Slab already exported."))?;
        let tensor = Tensor {
            data: slab.device_ptr().as_ptr(),
            device_type: CUDA,
            device_id: self.device,
            dimensions: 1,
            code: UNSIGNED_INTEGER,
            bits: 8,
            lanes: 1,
            shape: ptr::null_mut(),
            strides: ptr::null_mut(),
            byte_offset: 0,
        };
        let lease = Box::new(Lease {
            managed: ManagedTensor { tensor, context: ptr::null_mut(), deleter: release },
            length: i64::try_from(slab.byte_count())
                .map_err(|_| PyRuntimeError::new_err("Slab exceeds DLPack extent."))?,
            _owner: slab,
        });
        let pointer = Box::into_raw(lease);
        // SAFETY: the allocation is stable. Ownership passes only on successful
        // capsule construction, otherwise no consumer can see the pointer.
        unsafe {
            (*pointer).managed.tensor.shape = &raw mut (*pointer).length;
            let capsule = pyo3::ffi::PyCapsule_New(pointer.cast(), c"dltensor".as_ptr(), Some(release_unconsumed));
            if capsule.is_null() {
                drop(Box::from_raw(pointer));
                return Err(PyErr::fetch(py));
            }
            Ok(Bound::from_owned_ptr(py, capsule).cast_into_unchecked())
        }
    }
}
