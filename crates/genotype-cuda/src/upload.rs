//! Bounded CUDA staging for ordinary compressed Firth batches.

use std::ffi::c_void;
use std::fmt;
use std::mem::{self, ManuallyDrop};
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex};

const SLOT_COUNT: usize = 4;
const CUDA_OUT_OF_MEMORY: i32 = 2;
const CUDA_NOT_PERMITTED: i32 = 800;
const CUDA_NOT_SUPPORTED: i32 = 801;

unsafe extern "C" {
    fn g_packed8_upload_create(device_ordinal: i32, capacity: usize, slot: *mut *mut c_void) -> i32;
    fn g_packed8_upload_start(slot: *mut c_void, data: *const u8, size: usize) -> i32;
    fn g_packed8_upload_finish(slot: *mut c_void, device_data: *mut *mut c_void) -> i32;
    fn g_packed8_upload_destroy(slot: *mut c_void);
}

/// A failed CUDA submission, synchronization or slot allocation.
#[derive(Debug)]
pub struct UploadError {
    operation: &'static str,
    status: i32,
}

impl fmt::Display for UploadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.status == 0 {
            write!(formatter, "packed8 upload {} returned a null pointer", self.operation)
        } else {
            write!(formatter, "packed8 upload {} failed with CUDA driver status {}", self.operation, self.status)
        }
    }
}

impl std::error::Error for UploadError {}

#[derive(Default)]
struct Slot {
    handle: Option<NonNull<c_void>>,
    capacity: usize,
}

// SAFETY: The handle is exclusively owned. Each driver operation establishes
// its own context on the calling thread and restores the previous context.
unsafe impl Send for Slot {}

impl Drop for Slot {
    fn drop(&mut self) {
        if let Some(handle) = self.handle {
            // SAFETY: This is the sole owner. Destruction also drains an
            // unfinished transfer when submission or validation was cancelled.
            unsafe { g_packed8_upload_destroy(handle.as_ptr()) };
        }
    }
}

// A checked-out descriptor is absent from the list, including while allocating.
// Closing the pool removes the list without invalidating live descriptors.
type FreeSlots = Arc<Mutex<Option<Vec<Slot>>>>;

/// Per-backend pool of pinned and device storage for compressed slabs.
pub struct UploadPool {
    device_ordinal: i32,
    free: FreeSlots,
}

impl UploadPool {
    /// Create a bounded pool without allocating any CUDA memory.
    #[must_use]
    pub fn new(device_ordinal: i32) -> Self {
        let slots = (0..SLOT_COUNT).map(|_| Slot::default()).collect();
        Self { device_ordinal, free: Arc::new(Mutex::new(Some(slots))) }
    }

    fn reserve(&self, byte_count: usize) -> Option<PendingUpload> {
        let mut slot = {
            let mut guard = self.free.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let slots = guard.as_mut().filter(|slots| !slots.is_empty())?;
            let index = slots.iter().position(|slot| slot.capacity >= byte_count).unwrap_or(slots.len() - 1);
            slots.swap_remove(index)
        };
        // No driver operation may hold the lock needed by a JAX release callback.
        if slot.capacity < byte_count {
            slot = Slot::default();
        }
        Some(PendingUpload {
            free: Arc::clone(&self.free),
            device_ordinal: self.device_ordinal,
            byte_count,
            slot,
            confirmed: false,
        })
    }

    /// Stage a slab and begin its copy. A full pool or unavailable staging
    /// memory allows the caller to use the ordinary JAX transfer instead.
    ///
    /// # Errors
    ///
    /// Returns a driver failure on an unexpected creation error or failed copy.
    pub fn start(&self, slab: &[u8]) -> Result<Option<PendingUpload>, UploadError> {
        if slab.is_empty() {
            return Ok(None);
        }
        let Some(mut pending) = self.reserve(slab.len()) else {
            return Ok(None);
        };
        let handle = if let Some(handle) = pending.slot.handle {
            handle
        } else {
            let mut pointer = ptr::null_mut();
            // SAFETY: The output is writable. The driver owns partial allocations
            // on failure and transfers one exclusive handle on success.
            let status = unsafe { g_packed8_upload_create(self.device_ordinal, slab.len(), &raw mut pointer) };
            match status {
                CUDA_OUT_OF_MEMORY | CUDA_NOT_PERMITTED | CUDA_NOT_SUPPORTED => return Ok(None),
                0 => {}
                _ => return Err(UploadError { operation: "allocation", status }),
            }
            let handle = NonNull::new(pointer).ok_or(UploadError { operation: "allocation", status })?;
            pending.slot = Slot { handle: Some(handle), capacity: slab.len() };
            handle
        };
        // SAFETY: The source has exactly this many bytes. The driver copies it
        // into the slot's own pinned storage before returning to Rust.
        let status = unsafe { g_packed8_upload_start(handle.as_ptr(), slab.as_ptr(), slab.len()) };
        if status != 0 {
            return Err(UploadError { operation: "submission", status });
        }
        Ok(Some(pending))
    }
}

impl Drop for UploadPool {
    fn drop(&mut self) {
        let slots = self.free.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        drop(slots);
    }
}

/// Exclusive in-flight upload. Cancellation retires its native storage.
pub struct PendingUpload {
    free: FreeSlots,
    device_ordinal: i32,
    byte_count: usize,
    slot: Slot,
    confirmed: bool,
}

impl PendingUpload {
    /// Confirm completion before making the device pointer available.
    ///
    /// # Errors
    ///
    /// Returns a driver failure if the stream did not complete successfully.
    pub fn finish(mut self) -> Result<UploadedSlab, UploadError> {
        let handle = self.slot.handle.ok_or(UploadError { operation: "submission", status: 0 })?;
        let mut address = ptr::null_mut();
        // SAFETY: The handle belongs to this live upload and the out pointer is
        // writable. The driver publishes data only after synchronization.
        let status = unsafe { g_packed8_upload_finish(handle.as_ptr(), &raw mut address) };
        if status != 0 {
            return Err(UploadError { operation: "synchronization", status });
        }
        let device_ptr = NonNull::new(address).ok_or(UploadError { operation: "synchronization", status })?;
        self.confirmed = true;
        Ok(UploadedSlab { device_ptr, upload: self })
    }
}

impl Drop for PendingUpload {
    fn drop(&mut self) {
        if !self.confirmed {
            // Never recycle a failed or cancelled native transfer.
            self.slot = Slot::default();
        }
        let mut guard = self.free.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(slots) = guard.as_mut() {
            slots.push(mem::take(&mut self.slot));
        } else if self.confirmed {
            // A DLPack deleter can run on a CUDA callback thread after backend
            // teardown. Never enter the driver there, even if thread creation
            // fails. In that exceptional case leave the allocation to process exit.
            let slot = ManuallyDrop::new(mem::take(&mut self.slot));
            let _ = std::thread::Builder::new().spawn(move || drop(ManuallyDrop::into_inner(slot)));
        }
    }
}

/// Confirmed immutable device data. Keep this lease until the final consumer
/// has stopped accessing the data, including all asynchronous reads.
pub struct UploadedSlab {
    device_ptr: NonNull<c_void>,
    upload: PendingUpload,
}

// SAFETY: The pointer stays bound to the same device allocation and the
// exclusively owned lease moves with it until the consumer releases it.
unsafe impl Send for UploadedSlab {}

impl UploadedSlab {
    /// Return the CUDA address, valid for the lifetime of this lease.
    #[must_use]
    pub fn device_ptr(&self) -> NonNull<c_void> {
        self.device_ptr
    }

    /// Return the logical slab length, excluding spare slot capacity.
    #[must_use]
    pub fn byte_count(&self) -> usize {
        self.upload.byte_count
    }

    /// Return the CUDA-visible device ordinal of this allocation.
    #[must_use]
    pub fn device_ordinal(&self) -> i32 {
        self.upload.device_ordinal
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outstanding_uploads_are_bounded_and_cancellation_discards_storage() {
        let pool = UploadPool::new(0);
        assert!(pool.start(&[]).expect("empty input bypasses staging").is_none());
        let mut uploads: Vec<_> = (0..SLOT_COUNT).map(|_| pool.reserve(80).expect("free slot")).collect();
        assert!(pool.start(&[1]).expect("full pool bypasses staging").is_none());
        let mut cancelled = uploads.pop().expect("one reservation");
        // Simulate allocation capacity without requiring a CUDA device.
        cancelled.slot.capacity = 80;
        drop(cancelled);
        let replacement = pool.reserve(40).expect("cancelled permit returned");
        assert_eq!(replacement.slot.capacity, 0);
        assert!(pool.reserve(1).is_none());
    }

    #[test]
    fn release_reuses_confirmed_capacity_only_until_pool_shutdown() {
        let pool = UploadPool::new(3);
        let mut pending = pool.reserve(80).expect("free slot");
        pending.slot.capacity = 80;
        pending.confirmed = true;
        std::thread::spawn(move || drop(pending)).join().expect("release on another thread");
        let mut smaller = pool.reserve(56).expect("reuse available");
        assert_eq!(smaller.slot.capacity, 80);
        assert_eq!(smaller.byte_count, 56);
        smaller.confirmed = true;
        drop(smaller);
        let larger = pool.reserve(96).expect("larger slot");
        assert_eq!(larger.slot.capacity, 0);
        let mut late = pool.reserve(32).expect("another slot");
        late.confirmed = true;
        let free = Arc::clone(&pool.free);
        drop(pool);
        drop(larger);
        std::thread::spawn(move || drop(late)).join().expect("late consumer releases the slab");
        assert!(free.lock().expect("pool state").is_none());
    }
}
