//! PyO3 adapter for the Rust-owned native CLI lifecycle.

use std::sync::Arc;

use g_runner as native_runner;
use pyo3::exceptions::{PyException, PyKeyboardInterrupt, PyRuntimeError, PyRuntimeWarning};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::binding::engine::{PyJaxBackend, PyJaxBackendError, create_jax_backend};
use crate::binding::{jax_runtime, logging};

pyo3::create_exception!(g, NativeSigtermRequested, PyException);
pyo3::create_exception!(g, NativeInterruptFlushed, PyException);

#[pyclass]
pub(crate) struct NativeCliRunResult {
    inner: native_runner::CliRunResult,
}

#[derive(Default)]
struct PythonRunHost {
    // Per-backend flags only. Keeping the backends themselves would pin device state.
    pending_validations: Vec<Py<PyAny>>,
}

// A named adapter keeps the callback generic over the attached Python
// lifetime; the method item alone is not higher-ranked enough for `attach`.
fn check_python_signals(python: Python<'_>) -> PyResult<()> {
    python.check_signals()
}

pub(crate) fn python_interruption_signal_name(py: Python<'_>, error: &PyErr) -> Option<&'static str> {
    if error.is_instance_of::<NativeSigtermRequested>(py) {
        Some("SIGTERM")
    } else if error.is_instance_of::<PyKeyboardInterrupt>(py) {
        Some("SIGINT")
    } else {
        None
    }
}

impl native_runner::NativeRunHost for PythonRunHost {
    type Backend = PyJaxBackend;
    type Error = PyErr;

    fn resident_scan(&self) -> PyResult<Option<g_engine::ResidentScan>> {
        if self.pending_validations.is_empty() {
            return Ok(None);
        }
        Python::attach(|py| {
            let scan = PyModule::import(py, "g.backend.packed8_cache")?.call_method0("resident_scan")?;
            if scan.is_none() {
                return Ok(None);
            }
            Ok(Some(g_engine::ResidentScan {
                generation: scan.getattr("generation")?.extract()?,
                selection_start: scan.getattr("selection_start")?.extract()?,
                sample_count: scan.getattr("sample_count")?.extract()?,
                chunk_size: scan.getattr("chunk_size")?.extract()?,
                chunk_stops: scan.getattr("chunk_stops")?.extract()?,
            }))
        })
    }

    fn install_python_logging(&mut self) -> PyResult<()> {
        Python::attach(logging::install_python_logging)
    }

    fn apply_jax_config_updates(&mut self, updates: &[native_runner::JaxRuntimeConfigUpdate<'_>]) -> PyResult<()> {
        Python::attach(|py| jax_runtime::apply_jax_config_updates(py, updates))
    }

    fn observe_jax_devices(&mut self) -> PyResult<Vec<native_runner::JaxDevice>> {
        Python::attach(jax_runtime::observe_jax_devices)
    }

    fn create_backend(
        &mut self,
        device: g_plan::Device,
        plan: native_runner::JaxAssociationBackendPlan<'_>,
    ) -> PyResult<Arc<Self::Backend>> {
        Python::attach(|py| {
            let backend = create_jax_backend(py, device, plan)?;
            if let Some(validation) = backend.packed8_validation(py)? {
                self.pending_validations.push(validation);
            }
            Ok(Arc::new(backend))
        })
    }

    fn check_interruption(&mut self) -> PyResult<()> {
        Python::attach(check_python_signals)
    }

    fn sigterm_interruption_error(&mut self) -> Self::Error {
        NativeSigtermRequested::new_err("SIGTERM requested graceful shutdown.")
    }

    fn flushed_interruption_error(&mut self, error: Self::Error) -> Self::Error {
        Python::attach(|py| {
            if error.is_instance_of::<PyKeyboardInterrupt>(py) {
                NativeInterruptFlushed::new_err("SIGINT interrupted the run after resumable output was flushed.")
            } else {
                error
            }
        })
    }

    fn interruption_signal_name(error: &Self::Error) -> Option<&str> {
        Python::attach(|py| python_interruption_signal_name(py, error))
    }

    fn backend_interruption_error(error: &PyJaxBackendError) -> Option<Self::Error> {
        match error {
            PyJaxBackendError::Python(error) if Self::interruption_signal_name(error).is_some() => {
                Some(Python::attach(|py| error.clone_ref(py)))
            }
            _ => None,
        }
    }

    fn interruption_kind(&mut self, error: &Self::Error) -> Option<native_runner::NativeRunInterruption> {
        Python::attach(|py| {
            if error.is_instance_of::<NativeInterruptFlushed>(py) {
                Some(native_runner::NativeRunInterruption::FlushedSigint)
            } else if error.is_instance_of::<NativeSigtermRequested>(py) {
                Some(native_runner::NativeRunInterruption::Sigterm)
            } else if error.is_instance_of::<PyKeyboardInterrupt>(py) {
                Some(native_runner::NativeRunInterruption::Sigint)
            } else {
                None
            }
        })
    }

    fn run_error(&mut self, message: String) -> Self::Error {
        PyRuntimeError::new_err(message)
    }

    fn failed_event(&mut self, error: &Self::Error) -> native_runner::NativeRunFailure {
        Python::attach(|py| {
            let error = error.value(py);
            let error_type = error
                .get_type()
                .name()
                .map_or_else(|_| "PythonError".to_owned(), |name| name.to_string_lossy().into_owned());
            // The runner renders the original exception type when the message is empty.
            let error_message =
                error.str().map_or_else(|_| String::new(), |message| message.to_string_lossy().into_owned());
            native_runner::NativeRunFailure { error_type, error_message }
        })
    }

    fn current_thread_name(&mut self) -> PyResult<String> {
        Python::attach(|py| {
            PyModule::import(py, "threading")?.call_method0("current_thread")?.getattr("name")?.extract::<String>()
        })
    }

    fn detach<ResultValue, Operation>(operation: Operation) -> ResultValue
    where
        ResultValue: Send,
        Operation: FnOnce() -> ResultValue + Send,
    {
        Python::attach(|py| py.detach(operation))
    }
}

impl PythonRunHost {
    fn finish_cli(self, py: Python<'_>, inner: native_runner::CliRunResult) -> NativeCliRunResult {
        // Only successful runs checked every logical row. Unconfirmed cache
        // entries are checked locally on reuse, including after a failed update.
        if inner.exit_code == 0 {
            for validation in self.pending_validations {
                if validation.bind(py).setattr("complete", true).is_err() {
                    // A warnings-as-errors policy must also preserve the durable result.
                    let _ = PyErr::warn(
                        py,
                        &py.get_type::<PyRuntimeWarning>(),
                        c"Run completed, but a packed8 cache validation flag could not be updated.",
                        1,
                    );
                }
            }
        }
        NativeCliRunResult { inner }
    }
}

#[pymethods]
impl NativeCliRunResult {
    #[getter]
    fn exit_code(&self) -> i32 {
        self.inner.exit_code
    }

    #[getter]
    fn stdout_chunks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.stdout_chunks)
    }

    #[getter]
    fn stderr_chunks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.stderr_chunks)
    }
}

/// Execute the native CLI through the Python host adapter.
#[pyfunction]
// PyO3 extracts a Python list into an owned vector at this boundary; the
// runner borrows that storage for the duration of the native call.
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn run(py: Python<'_>, arguments: Vec<String>) -> PyResult<NativeCliRunResult> {
    let mut host = PythonRunHost::default();
    let inner = native_runner::run_cli(&arguments, &mut host)?;
    Ok(host.finish_cli(py, inner))
}

pub(crate) fn register_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeCliRunResult>()?;
    module.add_function(wrap_pyfunction!(run, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use g_runner::NativeRunHost;

    use super::*;

    #[test]
    fn cache_update_failure_keeps_artifacts_and_continues_other_validations() {
        Python::initialize();
        Python::attach(|py| {
            let flag = PyModule::new(py, "validation").expect("writable flag");
            let host = PythonRunHost { pending_validations: vec![py.None(), flag.clone().into_any().unbind()] };
            let result = native_runner::CliRunResult {
                exit_code: 0,
                stdout_chunks: vec![
                    "Success. Run saved to /result\n".into(),
                    "Parquet dataset saved to /result/parts\n".into(),
                ],
                stderr_chunks: vec!["earlier warning\n".into()],
            };
            let expected = result.stdout_chunks.clone();
            let completed = host.finish_cli(py, result);
            assert_eq!(completed.exit_code(), 0);
            assert_eq!(completed.inner.stdout_chunks, expected);
            assert_eq!(completed.inner.stderr_chunks, ["earlier warning\n"]);
            assert!(flag.getattr("complete").expect("updated flag").is_truthy().expect("boolean flag"));
        });
    }

    #[test]
    fn failed_and_interrupted_runs_leave_validation_unconfirmed() {
        Python::initialize();
        Python::attach(|py| {
            for exit_code in [1, 130, 143] {
                let flag = PyModule::new(py, "validation").expect("writable flag");
                let host = PythonRunHost { pending_validations: vec![flag.clone().into_any().unbind()] };
                let result = native_runner::CliRunResult { exit_code, ..native_runner::CliRunResult::default() };
                assert_eq!(host.finish_cli(py, result).exit_code(), exit_code);
                assert!(!flag.hasattr("complete").expect("flag lookup"));
            }
        });
    }

    #[test]
    fn unprintable_python_failure_preserves_the_original_type() {
        Python::initialize();
        Python::attach(|py| {
            let exception = py
                .eval(c"type('UnprintableFailure', (RuntimeError,), {'__str__': lambda self: 1 / 0})()", None, None)
                .expect("exception with failing __str__");
            let failure = PythonRunHost::default().failed_event(&PyErr::from_value(exception));
            assert_eq!(failure.error_type, "UnprintableFailure");
            assert!(failure.error_message.is_empty());
        });
    }

    #[test]
    fn flushing_preserves_ordinary_signal_handler_exceptions() {
        Python::initialize();
        Python::attach(|py| {
            let mut host = PythonRunHost::default();
            let error = PyRuntimeError::new_err("signal handler failed");
            let original = error.value(py).as_ptr();
            let failure = host.flushed_interruption_error(error);
            assert_eq!(failure.value(py).as_ptr(), original);
            assert_eq!(host.interruption_kind(&failure), None);
            let interrupt = host.flushed_interruption_error(PyKeyboardInterrupt::new_err("stop"));
            assert_eq!(host.interruption_kind(&interrupt), Some(native_runner::NativeRunInterruption::FlushedSigint));
            let terminate = host.flushed_interruption_error(NativeSigtermRequested::new_err("terminate"));
            assert_eq!(host.interruption_kind(&terminate), Some(native_runner::NativeRunInterruption::Sigterm));
        });
    }

    #[test]
    fn backend_interruptions_preserve_original_python_exception() {
        Python::initialize();
        Python::attach(|py| {
            for error in [PyKeyboardInterrupt::new_err("stop"), NativeSigtermRequested::new_err("terminate")] {
                let original_exception = error.value(py).as_ptr();
                let backend_error = PyJaxBackendError::Python(error);
                let recovered = PythonRunHost::backend_interruption_error(&backend_error)
                    .expect("typed backend interruption should be preserved");
                assert_eq!(recovered.value(py).as_ptr(), original_exception);
            }
        });
    }

    #[test]
    fn interruption_names_in_failure_messages_do_not_classify_as_signals() {
        Python::initialize();
        for backend_error in [
            PyJaxBackendError::Python(PyRuntimeError::new_err("KeyboardInterrupt: SIGINT")),
            PyJaxBackendError::InvalidInput("SIGTERM".to_string()),
        ] {
            assert!(PythonRunHost::backend_interruption_error(&backend_error).is_none());
        }
    }
}
