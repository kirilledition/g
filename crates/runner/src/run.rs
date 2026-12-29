//! CLI dispatch and native run lifecycle coordination.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use g_engine::{AssociationBackend, RunHooks};
use g_interface::{CliDispatch, CompiledCliRun};
use g_runtime::{
    NativeRunSession, NativeRunSessionPolicy, ProcessRuntimeState, StageTimingRecorder, TelemetryRunSession,
};
use serde::Serialize;

use crate::backend_plan::JaxAssociationBackendPlan;
use crate::cli_output::{CliRunResult, render_completed_lines, render_failed_lines, render_interrupted_lines};
use crate::jax_runtime::{
    JaxDevice, JaxRuntimeConfigUpdate, JaxRuntimeSetupSession, JaxRuntimeState, build_jax_runtime_policy,
    emit_jax_runtime_setup_diagnostics, nvidia_driver_files_are_visible, plan_jax_gpu_validation,
    plan_jax_runtime_config_updates,
};
use crate::native_session_policy::project_native_run_session_policy;

static GLOBAL_PROCESS_RUNTIME_STATE: OnceLock<Mutex<RunnerProcessRuntimeState>> = OnceLock::new();

const CLI_RUNTIME_FAILURE_EXIT_CODE: i32 = 1;
const RUN_FAILED_EVENT_NAME: &str = "run_failed";

#[derive(Serialize)]
struct RunFailedTelemetryFields<'fields> {
    failure_kind: &'static str,
    error_type: &'fields str,
    error_message: &'fields str,
}

#[derive(Serialize)]
struct NativeRuntimeKnobsDiagnosticFields {
    threads: Option<i64>,
}

#[derive(Serialize)]
struct TerminalLineDiagnosticFields<'line> {
    line: &'line str,
}

/// Process interruption classified at the Python boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeRunInterruption {
    /// The native SIGTERM watcher requested a resumable shutdown.
    Sigterm,
    /// Python delivered SIGINT before output was flushed.
    Sigint,
    /// Python delivered SIGINT after resumable output was flushed.
    FlushedSigint,
}

/// Python-host error details rendered by the Rust terminal lifecycle.
#[derive(Debug, Eq, PartialEq)]
pub struct NativeRunFailure {
    pub error_type: String,
    pub error_message: String,
}

#[derive(Default)]
struct RunnerProcessRuntimeState {
    native: ProcessRuntimeState,
    jax: JaxRuntimeState,
}

/// Operations the Python host must perform while Rust owns the run lifecycle.
pub trait NativeRunHost: Send {
    /// Concrete association backend retaining opaque Python state.
    type Backend: AssociationBackend + 'static;
    /// Python-boundary error type.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Return a hint for sizing the writer pool of an already resident scan.
    ///
    /// # Errors
    ///
    /// Returns an error when the host cannot read its active cache.
    fn resident_scan(&self) -> Result<Option<g_engine::ResidentScan>, Self::Error> {
        Ok(None)
    }

    /// Install the Python logging bridge after Rust initialized logging sinks.
    ///
    /// # Errors
    ///
    /// Returns the host error when the bridge cannot be installed.
    fn install_python_logging(&mut self) -> Result<(), Self::Error>;

    /// Apply validated JAX configuration updates through the Python runtime.
    ///
    /// # Errors
    ///
    /// Returns the host error when JAX rejects an update.
    fn apply_jax_config_updates(&mut self, updates: &[JaxRuntimeConfigUpdate<'_>]) -> Result<(), Self::Error>;

    /// Return Python-owned JAX device observations for GPU validation.
    ///
    /// # Errors
    ///
    /// Returns the host error when JAX device discovery fails.
    fn observe_jax_devices(&mut self) -> Result<Vec<JaxDevice>, Self::Error>;

    /// Construct the opaque JAX association backend from canonical device and
    /// mode-specific policy.
    ///
    /// # Errors
    ///
    /// Returns the host error when backend construction fails.
    fn create_backend(
        &mut self,
        device: g_plan::Device,
        plan: JaxAssociationBackendPlan<'_>,
    ) -> Result<Arc<Self::Backend>, Self::Error>;

    /// Check Python signals.
    ///
    /// # Errors
    ///
    /// Returns the host interruption error when a signal is pending.
    fn check_interruption(&mut self) -> Result<(), Self::Error>;

    /// Construct the Python-host interruption used for a native SIGTERM request.
    fn sigterm_interruption_error(&mut self) -> Self::Error;

    /// Mark an interrupted run whose resumable output was successfully flushed.
    fn flushed_interruption_error(&mut self, error: Self::Error) -> Self::Error;

    /// Name the signal associated with an engine interruption, when known.
    fn interruption_signal_name(error: &Self::Error) -> Option<&str>;

    /// Recover a host interruption retained by a failed backend callback.
    fn backend_interruption_error(error: &<Self::Backend as AssociationBackend>::Error) -> Option<Self::Error>;

    /// Classify a terminal Python-boundary error as a resumable interruption.
    fn interruption_kind(&mut self, error: &Self::Error) -> Option<NativeRunInterruption>;

    /// Convert a Python-free run failure into the host error type.
    fn run_error(&mut self, message: String) -> Self::Error;

    /// Convert a host error into the terminal telemetry payload.
    fn failed_event(&mut self, error: &Self::Error) -> NativeRunFailure;

    /// Read the current Python thread name for telemetry labels.
    ///
    /// # Errors
    ///
    /// Returns the host error when the thread name cannot be observed.
    fn current_thread_name(&mut self) -> Result<String, Self::Error>;

    /// Release the Python interpreter while executing CPU-bound Rust work.
    fn detach<T, Operation>(operation: Operation) -> T
    where
        T: Send,
        Operation: FnOnce() -> T + Send;
}

struct HostRunHooks<'host, Host> {
    host: &'host mut Host,
    resident_scan: Option<g_engine::ResidentScan>,
}

impl<Host> RunHooks for HostRunHooks<'_, Host>
where
    Host: NativeRunHost,
{
    type BackendError = <Host::Backend as AssociationBackend>::Error;
    type Error = Host::Error;

    fn resident_scan(&self) -> Option<&g_engine::ResidentScan> {
        self.resident_scan.as_ref()
    }

    fn check_interruption(&mut self) -> Result<(), Self::Error> {
        check_interruption(self.host)
    }

    fn interruption_signal_name(error: &Self::Error) -> Option<&str> {
        Host::interruption_signal_name(error)
    }

    fn backend_interruption_error(error: &Self::BackendError) -> Option<Self::Error> {
        Host::backend_interruption_error(error)
    }
}

/// Dispatch a CLI invocation and run it through the Python host adapter.
///
/// # Errors
///
/// Returns only failures that prevent reading the Python thread name. Normal
/// run failures are rendered into the returned terminal result.
pub fn run_cli<Host>(arguments: &[String], host: &mut Host) -> Result<CliRunResult, Host::Error>
where
    Host: NativeRunHost,
    Host::Backend: AssociationBackend + 'static,
{
    match g_interface::dispatch_cli(arguments) {
        CliDispatch::Exit { exit_code, stdout, stderr } => {
            Ok(CliRunResult::from_frontend_output(exit_code, &stdout, &stderr))
        }
        CliDispatch::Runs(compiled_runs) => run_compiled_runs(compiled_runs, host),
    }
}

#[derive(Debug, Eq, PartialEq)]
struct FinishedRun {
    output: CliRunResult,
    late_signal: Option<NativeRunInterruption>,
}

impl FinishedRun {
    fn into_batch_output(mut self, run_number: usize, run_count: usize) -> CliRunResult {
        if self.output.exit_code != 0 {
            self.output.stderr_chunks.push(format!("Run {run_number} stopped.\n"));
        } else if run_number < run_count
            && let Some(signal) = self.late_signal
        {
            self.output.exit_code = signal.exit_code();
            self.output.stderr_chunks.push(format!("Batch stopped before run {}.\n", run_number + 1));
        }
        self.output
    }
}

fn run_compiled_runs<Host>(mut compiled_runs: Vec<CompiledCliRun>, host: &mut Host) -> Result<CliRunResult, Host::Error>
where
    Host: NativeRunHost,
    Host::Backend: AssociationBackend + 'static,
{
    if compiled_runs.len() == 1 {
        let compiled_run = compiled_runs.pop().expect("one compiled run was checked");
        return run_compiled_cli(compiled_run, host).map(|finished| finished.output);
    }
    if let Err(error) = preflight_compiled_runs(&compiled_runs, host) {
        return Ok(failed_terminal_result(host, None, &error, None));
    }
    let mut output = CliRunResult::default();
    let run_count = compiled_runs.len();
    for (run_index, compiled_run) in compiled_runs.into_iter().enumerate() {
        let finished = run_compiled_cli(compiled_run, host).unwrap_or_else(|error| FinishedRun {
            output: terminal_result_from_error(host, None, "", &error),
            late_signal: None,
        });
        output.append(finished.into_batch_output(run_index + 1, run_count));
        if output.exit_code != 0 {
            break;
        }
    }
    Ok(output)
}

fn preflight_compiled_runs<Host>(compiled_runs: &[CompiledCliRun], host: &mut Host) -> Result<(), Host::Error>
where
    Host: NativeRunHost,
{
    if compiled_runs.is_empty() {
        return Err(host.run_error("Execution requires at least one compiled run.".to_string()));
    }
    let native_session_policies = compiled_runs
        .iter()
        .map(|compiled_run| project_native_run_session_policy(&compiled_run.run_plan))
        .collect::<Vec<_>>();
    let mut native_policies = compiled_runs.iter().zip(&native_session_policies);
    let Some((first_compiled_run, first_native_session_policy)) = native_policies.next() else {
        return Err(host.run_error("Execution requires at least one native runtime policy.".to_string()));
    };
    let first_rayon_thread_count = first_compiled_run.run_plan.compute.cpu_thread_count.map(i64::from);
    for (run_index, (compiled_run, native_session_policy)) in native_policies.enumerate() {
        first_native_session_policy
            .require_compatible_process_logging_policy(native_session_policy)
            .map_err(|error| host.run_error(format!("Run 1 and run {}: {error}", run_index + 2)))?;
        let rayon_thread_count = compiled_run.run_plan.compute.cpu_thread_count.map(i64::from);
        if first_rayon_thread_count != rayon_thread_count {
            let first_thread_description = first_rayon_thread_count
                .map_or_else(|| "automatic".to_string(), |thread_count| thread_count.to_string());
            let requested_thread_description =
                rayon_thread_count.map_or_else(|| "automatic".to_string(), |thread_count| thread_count.to_string());
            return Err(host.run_error(format!(
                "Run 1 requested Rayon threads={first_thread_description}, but run {} requested Rayon \
                 threads={requested_thread_description}. Rayon thread policy is process-global.",
                run_index + 2,
            )));
        }
    }

    let mut jax_policies = Vec::with_capacity(compiled_runs.len());
    for (run_index, compiled_run) in compiled_runs.iter().enumerate() {
        let jax_policy = build_jax_runtime_policy(&compiled_run.run_plan)
            .map_err(|error| host.run_error(format!("Run {}: {error}", run_index + 1)))?;
        jax_policies.push(jax_policy);
    }
    JaxRuntimeState::require_mutually_compatible(&jax_policies).map_err(|error| host.run_error(error.to_string()))?;

    let runtime_state = global_process_runtime_state();
    let state = lock_runtime_state(runtime_state).map_err(|message| host.run_error(message))?;
    for (run_index, ((compiled_run, native_session_policy), jax_policy)) in
        compiled_runs.iter().zip(&native_session_policies).zip(&jax_policies).enumerate()
    {
        let rayon_thread_count = compiled_run.run_plan.compute.cpu_thread_count.map(i64::from);
        state
            .native
            .require_compatible_runtime_policy(native_session_policy, rayon_thread_count)
            .map_err(|error| host.run_error(format!("Run {}: {error}", run_index + 1)))?;
        state
            .jax
            .require_compatible(jax_policy)
            .map_err(|error| host.run_error(format!("Run {}: {error}", run_index + 1)))?;
    }
    Ok(())
}

fn run_compiled_cli<Host>(compiled_run: CompiledCliRun, host: &mut Host) -> Result<FinishedRun, Host::Error>
where
    Host: NativeRunHost,
    Host::Backend: AssociationBackend + 'static,
{
    let CompiledCliRun { run_plan, effective_config_toml, writer_threads_explicit } = compiled_run;
    let native_session_policy = project_native_run_session_policy(&run_plan);
    let mut native_session = match open_compatible_native_run_session(host, native_session_policy) {
        Ok(session) => session,
        Err(error) => {
            return Ok(FinishedRun { output: failed_terminal_result(host, None, &error, None), late_signal: None });
        }
    };
    let thread_name = host.current_thread_name()?;
    let execution_result = (|| {
        host.install_python_logging()?;
        configure_native_process_runtime(host, &run_plan, native_session.policy())?;

        let telemetry_session = native_session.telemetry_session().clone();
        let mut stage_timing_recorder = native_session.stage_timing_recorder();
        let prepared_backend = if run_plan.output.resume {
            None
        } else {
            Some(initialize_backend(
                host,
                &run_plan,
                &telemetry_session,
                &thread_name,
                stage_timing_recorder.as_deref_mut(),
            )?)
        };
        let resident_scan = if !writer_threads_explicit
            && !run_plan.output.resume
            && run_plan.compute.device == g_plan::Device::Gpu
            && run_plan.phenotype_runs.len() == 1
            && run_plan.correction.method == g_plan::BinaryFallbackMethod::ScoreOnly
        {
            host.resident_scan()?
        } else {
            None
        };
        let thread_name_for_run = thread_name.as_str();
        let execution_result = Host::detach(|| {
            let mut hooks = HostRunHooks { host, resident_scan };
            g_engine::execute_coordinated_run(
                run_plan,
                effective_config_toml,
                |prepared_plan, hooks: &mut HostRunHooks<'_, Host>, recorder| match prepared_backend {
                    Some(backend) => Ok(backend),
                    None => {
                        initialize_backend(hooks.host, prepared_plan, &telemetry_session, thread_name_for_run, recorder)
                    }
                },
                &mut hooks,
                &telemetry_session,
                thread_name_for_run,
                stage_timing_recorder,
            )
        });
        match execution_result {
            Ok(artifacts) => Ok(completed_terminal_result(&artifacts)),
            Err(g_engine::EngineRunError::StageTiming { message, artifacts }) => {
                let mut output = completed_terminal_result(&artifacts);
                output.append(runtime_close_failure_result(output.exit_code, "OutputStageTimingError", &message));
                Ok(output)
            }
            Err(g_engine::EngineRunError::Interrupted(error)) => Err(host.flushed_interruption_error(error)),
            Err(g_engine::EngineRunError::Failure { message }) => Err(host.run_error(message)),
        }
    })();
    // Resolve the writer's outcome before closing any diagnostic resources.
    let mut output = match execution_result {
        Ok(output) => output,
        Err(error) => terminal_result_from_error(host, Some(native_session.telemetry_session()), &thread_name, &error),
    };
    if let Err(error) = native_session.finish_timing() {
        output.append(runtime_close_failure_result(output.exit_code, "TimingFileError", &error.to_string()));
    }
    if let Err(error) = native_session.telemetry_session().finish(&thread_name) {
        output.append(runtime_close_failure_result(output.exit_code, "TelemetryRunError", &error.to_string()));
    }
    if let Err(error) = native_session.finish_logging() {
        output.append(runtime_close_failure_result(output.exit_code, "LoggingSinkError", &error.to_string()));
    }
    Ok(observe_final_signal(host, output))
}

fn observe_final_signal<Host: NativeRunHost>(host: &mut Host, mut output: CliRunResult) -> FinishedRun {
    // Consume pending Python signals while the run still owns the SIGTERM scope.
    // A signal here cannot retroactively interrupt an already completed writer.
    let mut late_signal = None;
    if let Err(error) = check_interruption(host)
        && output.exit_code == 0
    {
        if let Some(signal) = host.interruption_kind(&error) {
            output.stderr_chunks.push(format!("Warning: {} arrived after output completion.\n", signal.name()));
            late_signal = Some(signal);
        } else {
            output.append(failed_terminal_result(host, None, &error, None));
        }
    }
    FinishedRun { output, late_signal }
}

fn check_interruption<Host>(host: &mut Host) -> Result<(), Host::Error>
where
    Host: NativeRunHost,
{
    host.check_interruption()?;
    if g_runtime::sigterm_shutdown_requested() {
        return Err(host.sigterm_interruption_error());
    }
    Ok(())
}

fn open_compatible_native_run_session<Host>(
    host: &mut Host,
    policy: NativeRunSessionPolicy,
) -> Result<NativeRunSession, Host::Error>
where
    Host: NativeRunHost,
{
    let runtime_state = global_process_runtime_state();
    let mut state = lock_runtime_state(runtime_state).map_err(|message| host.run_error(message))?;
    NativeRunSession::new(&mut state.native, policy).map_err(|error| host.run_error(error.to_string()))
}

fn initialize_backend<Host>(
    host: &mut Host,
    run_plan: &g_plan::RunPlan,
    telemetry_session: &TelemetryRunSession,
    thread_name: &str,
    mut recorder: Option<&mut StageTimingRecorder>,
) -> Result<Arc<Host::Backend>, Host::Error>
where
    Host: NativeRunHost,
{
    let runtime_start_time = Instant::now();
    configure_process_runtime(host, run_plan, telemetry_session, thread_name)?;
    if let Some(recorder) = recorder.as_deref_mut() {
        recorder.add_stage_duration("jax_runtime_configuration", runtime_start_time.elapsed().as_secs_f64());
    }
    let backend_start_time = Instant::now();
    let backend = host.create_backend(run_plan.compute.device, JaxAssociationBackendPlan::from_run_plan(run_plan))?;
    if let Some(recorder) = recorder {
        recorder.add_stage_duration("jax_backend_initialization", backend_start_time.elapsed().as_secs_f64());
    }
    Ok(backend)
}

fn configure_native_process_runtime<Host>(
    host: &mut Host,
    run_plan: &g_plan::RunPlan,
    logging_policy: &NativeRunSessionPolicy,
) -> Result<(), Host::Error>
where
    Host: NativeRunHost,
{
    let rayon_thread_count = run_plan.compute.cpu_thread_count.map(i64::from);
    let jax_policy = build_jax_runtime_policy(run_plan).map_err(|error| host.run_error(error.to_string()))?;
    let runtime_state = global_process_runtime_state();
    {
        let state = lock_runtime_state(runtime_state).map_err(|message| host.run_error(message))?;
        state
            .native
            .require_compatible_runtime_policy(logging_policy, rayon_thread_count)
            .map_err(|error| host.run_error(error.to_string()))?;
        state.jax.require_compatible(&jax_policy).map_err(|error| host.run_error(error.to_string()))?;
    }
    let _ = g_runtime::emit_diagnostic_event(
        "debug",
        "native_runtime_knobs_configured",
        "Configuring native runtime knobs.",
        &NativeRuntimeKnobsDiagnosticFields { threads: rayon_thread_count },
    );
    if let Some(thread_count) = rayon_thread_count {
        let mut state = lock_runtime_state(runtime_state).map_err(|message| host.run_error(message))?;
        state.native.configure_rayon_thread_pool(thread_count).map_err(|error| host.run_error(error.to_string()))?;
    }
    Ok(())
}

fn configure_process_runtime<Host>(
    host: &mut Host,
    run_plan: &g_plan::RunPlan,
    telemetry_session: &TelemetryRunSession,
    thread_name: &str,
) -> Result<(), Host::Error>
where
    Host: NativeRunHost,
{
    let jax_policy = build_jax_runtime_policy(run_plan).map_err(|error| host.run_error(error.to_string()))?;
    let runtime_state = global_process_runtime_state();
    let setup_preparation_required = {
        let state = lock_runtime_state(runtime_state).map_err(|message| host.run_error(message))?;
        state.jax.setup_preparation_required(&jax_policy).map_err(|error| host.run_error(error.to_string()))?
    };
    if setup_preparation_required {
        jax_policy.create_cache_directory_if_configured().map_err(|error| host.run_error(error.to_string()))?;
    }
    let mut setup_session = {
        let mut state = lock_runtime_state(runtime_state).map_err(|message| host.run_error(message))?;
        state.jax.reserve_setup(&jax_policy).map_err(|error| host.run_error(error.to_string()))?
    };
    configure_jax_runtime(host, &mut setup_session)?;
    let gpu_validation_status = setup_session.gpu_validation_status;
    let mut state = lock_runtime_state(runtime_state).map_err(|message| host.run_error(message))?;
    if setup_session.should_configure {
        state
            .jax
            .complete_setup(jax_policy.clone(), gpu_validation_status)
            .map_err(|error| host.run_error(error.to_string()))?;
        drop(state);
        if let Err(message) = emit_jax_runtime_setup_diagnostics(&setup_session, telemetry_session, thread_name) {
            let _ = record_terminal_lines(
                &[message],
                "warn",
                "jax_setup_diagnostic_failed",
                "JAX setup completed with a diagnostic error.",
            );
        }
    } else {
        state.jax.require_compatible(&jax_policy).map_err(|error| host.run_error(error.to_string()))?;
    }
    Ok(())
}

fn configure_jax_runtime<Host>(
    host: &mut Host,
    setup_session: &mut JaxRuntimeSetupSession<'_>,
) -> Result<(), Host::Error>
where
    Host: NativeRunHost,
{
    if !setup_session.should_configure {
        return Ok(());
    }
    let config_updates = plan_jax_runtime_config_updates(setup_session);
    host.apply_jax_config_updates(&config_updates)?;
    if setup_session.gpu_validation_status == crate::jax_runtime::JaxGpuValidationStatus::Pending {
        validate_jax_gpu_runtime(host, setup_session, nvidia_driver_files_are_visible())?;
    }
    Ok(())
}

fn validate_jax_gpu_runtime<Host>(
    host: &mut Host,
    setup_session: &mut JaxRuntimeSetupSession<'_>,
    nvidia_driver_visible: bool,
) -> Result<(), Host::Error>
where
    Host: NativeRunHost,
{
    let validation_plan = if nvidia_driver_visible {
        match host.observe_jax_devices() {
            Ok(devices) => plan_jax_gpu_validation(true, false, &devices),
            Err(error) => {
                if host.interruption_kind(&error).is_some() {
                    return Err(error);
                }
                plan_jax_gpu_validation(true, true, &[])
            }
        }
    } else {
        plan_jax_gpu_validation(false, false, &[])
    };
    if validation_plan.status == crate::jax_runtime::JaxGpuValidationStatus::Failed {
        return Err(host.run_error(validation_plan.message.into_owned()));
    }
    setup_session.complete_gpu_validation(validation_plan.status, validation_plan.message);
    Ok(())
}

fn global_process_runtime_state() -> &'static Mutex<RunnerProcessRuntimeState> {
    GLOBAL_PROCESS_RUNTIME_STATE.get_or_init(|| Mutex::new(RunnerProcessRuntimeState::default()))
}

fn lock_runtime_state(
    runtime_state: &Mutex<RunnerProcessRuntimeState>,
) -> Result<MutexGuard<'_, RunnerProcessRuntimeState>, String> {
    runtime_state.lock().map_err(|_| "Runtime state mutex was poisoned.".to_string())
}

fn completed_terminal_result(artifacts: &[g_engine::PhenotypeRunArtifact]) -> CliRunResult {
    let stdout_lines = render_completed_lines(artifacts);
    let _ = record_terminal_lines(&stdout_lines, "info", "native_cli_completed_line", "Native CLI completion detail.");
    CliRunResult::from_lines(0, stdout_lines, Vec::new())
}

fn terminal_result_from_error<Host>(
    host: &mut Host,
    telemetry_session: Option<&TelemetryRunSession>,
    thread_name: &str,
    error: &Host::Error,
) -> CliRunResult
where
    Host: NativeRunHost,
{
    if let Some(interruption) = host.interruption_kind(error) {
        return interrupted_terminal_result(interruption);
    }
    failed_terminal_result(host, telemetry_session, error, Some(thread_name))
}

impl NativeRunInterruption {
    const fn name(self) -> &'static str {
        match self {
            Self::Sigterm => "SIGTERM",
            Self::Sigint | Self::FlushedSigint => "SIGINT",
        }
    }

    const fn exit_code(self) -> i32 {
        match self {
            Self::Sigterm => 143,
            Self::Sigint | Self::FlushedSigint => 130,
        }
    }
}

fn interrupted_terminal_result(interruption: NativeRunInterruption) -> CliRunResult {
    let stderr_lines = render_interrupted_lines(interruption.name(), interruption != NativeRunInterruption::Sigint);
    let _ =
        record_terminal_lines(&stderr_lines, "warn", "native_cli_interrupted_line", "Native CLI interruption detail.");
    CliRunResult::from_lines(interruption.exit_code(), Vec::new(), stderr_lines)
}

fn failed_terminal_result<Host>(
    host: &mut Host,
    telemetry_session: Option<&TelemetryRunSession>,
    error: &Host::Error,
    thread_name: Option<&str>,
) -> CliRunResult
where
    Host: NativeRunHost,
{
    let failure = host.failed_event(error);
    if let Some(telemetry_session) = telemetry_session
        && let Some(thread_name) = thread_name
    {
        let _ = telemetry_session.emit_current_event(
            thread_name,
            RUN_FAILED_EVENT_NAME,
            "error",
            &RunFailedTelemetryFields {
                failure_kind: "exception",
                error_type: &failure.error_type,
                error_message: &failure.error_message,
            },
        );
    }
    let stderr_lines = render_failed_lines(&failure.error_type, &failure.error_message);
    let _ = record_terminal_lines(&stderr_lines, "error", "native_cli_failed_line", "Native CLI failure detail.");
    CliRunResult::from_lines(CLI_RUNTIME_FAILURE_EXIT_CODE, Vec::new(), stderr_lines)
}

fn runtime_close_failure_result(current_exit_code: i32, error_type: &str, error_message: &str) -> CliRunResult {
    if current_exit_code == 0 {
        let stderr_lines = render_failed_lines(error_type, error_message);
        let _ = record_terminal_lines(&stderr_lines, "error", "native_cli_failed_line", "Native CLI failure detail.");
        CliRunResult::from_lines(CLI_RUNTIME_FAILURE_EXIT_CODE, Vec::new(), stderr_lines)
    } else {
        CliRunResult { exit_code: current_exit_code, ..CliRunResult::default() }
    }
}

fn record_terminal_lines(lines: &[String], level: &str, event_name: &str, message: &str) -> Result<(), String> {
    for line in lines {
        g_runtime::emit_diagnostic_event(level, event_name, message, &TerminalLineDiagnosticFields { line })
            .map_err(|error| format!("Failed to serialize terminal diagnostic event: {error}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use g_engine::RunHooks;
    use g_interface::CompiledCliRun;

    use super::{
        HostRunHooks, RunnerProcessRuntimeState, check_interruption, completed_terminal_result, configure_jax_runtime,
        failed_terminal_result, interrupted_terminal_result, lock_runtime_state, observe_final_signal,
        preflight_compiled_runs, run_cli, run_compiled_cli, run_compiled_runs, runtime_close_failure_result,
        terminal_result_from_error, validate_jax_gpu_runtime,
    };
    use crate::jax_runtime::{JaxRuntimeSetupSession, build_jax_runtime_policy};
    use crate::test_support::{
        BackendPlanKind, TemporaryRunFixture, TestErrorKind, TestHostError, TestNativeRunHost,
        execute_isolated_test_body,
    };
    use crate::{CliRunResult, NativeRunInterruption};

    fn compiled_run(run_plan: g_plan::RunPlan) -> CompiledCliRun {
        CompiledCliRun {
            run_plan,
            writer_threads_explicit: false,
            effective_config_toml: "[test]\nfixture = true\n".to_string(),
        }
    }

    #[test]
    fn frontend_exit_bypasses_native_host() {
        let mut host = TestNativeRunHost::default();
        let output = run_cli(&["--help".to_string()], &mut host).expect("help dispatch should succeed");
        assert_eq!(output.exit_code, 0);
        assert!(output.stdout_chunks.concat().contains("Usage: g"));
        assert_eq!(output.stderr_chunks, Vec::<String>::new());
        assert_eq!(host.calls, Vec::<&str>::new());

        let missing_command_output = run_cli(&[], &mut host).expect("missing command dispatch should succeed");
        assert_eq!(missing_command_output.exit_code, 2);
        assert!(missing_command_output.stdout_chunks.concat().contains("Usage: g"));
        assert_eq!(host.calls, Vec::<&str>::new());
    }

    #[test]
    fn preflight_rejects_empty_run_collection() {
        let mut host = TestNativeRunHost::default();
        let error = preflight_compiled_runs(&[], &mut host).expect_err("empty batch should fail");
        assert_eq!(error.message, "Execution requires at least one compiled run.");
    }

    #[test]
    fn preflight_rejects_process_global_thread_and_logging_conflicts() {
        let first_plan = crate::test_support::run_plan(Path::new("first-run"), g_plan::AssociationMode::Regenie2Linear);
        let mut second_plan =
            crate::test_support::run_plan(Path::new("second-run"), g_plan::AssociationMode::Regenie2Linear);
        second_plan.compute.cpu_thread_count = Some(4);
        let mut host = TestNativeRunHost::default();
        let thread_error = preflight_compiled_runs(&[compiled_run(first_plan), compiled_run(second_plan)], &mut host)
            .expect_err("thread conflict should fail");
        assert!(thread_error.message.contains("Run 1 requested Rayon threads=automatic"));
        assert!(thread_error.message.contains("run 2 requested Rayon threads=4"));

        let first_plan = crate::test_support::run_plan(Path::new("first-run"), g_plan::AssociationMode::Regenie2Linear);
        let mut second_plan =
            crate::test_support::run_plan(Path::new("second-run"), g_plan::AssociationMode::Regenie2Linear);
        second_plan.telemetry = g_plan::TelemetryMode::Profile;
        let logging_error = preflight_compiled_runs(&[compiled_run(first_plan), compiled_run(second_plan)], &mut host)
            .expect_err("logging conflict should fail");
        assert!(logging_error.message.contains("Process-global logging policies differ"));
    }

    #[test]
    fn preflight_rejects_process_global_jax_conflicts() {
        let mut first_plan =
            crate::test_support::run_plan(Path::new("first-run"), g_plan::AssociationMode::Regenie2Linear);
        first_plan.compute.jax_cache_directory = Some("first-cache".to_string());
        let mut second_plan =
            crate::test_support::run_plan(Path::new("second-run"), g_plan::AssociationMode::Regenie2Linear);
        second_plan.compute.jax_cache_directory = Some("second-cache".to_string());
        let mut host = TestNativeRunHost::default();
        let cache_error = preflight_compiled_runs(&[compiled_run(first_plan), compiled_run(second_plan)], &mut host)
            .expect_err("cache conflict should fail");
        assert!(cache_error.message.contains("incompatible process-global JAX settings"));
        assert!(cache_error.message.contains("Run 1 and run 2"));

        let first_plan = crate::test_support::run_plan(Path::new("first-run"), g_plan::AssociationMode::Regenie2Linear);
        let mut second_plan =
            crate::test_support::run_plan(Path::new("second-run"), g_plan::AssociationMode::Regenie2Linear);
        second_plan.compute.device = g_plan::Device::Gpu;
        let device_error = preflight_compiled_runs(&[compiled_run(first_plan), compiled_run(second_plan)], &mut host)
            .expect_err("device conflict should fail");
        assert!(device_error.message.contains("device=cpu"));
        assert!(device_error.message.contains("device=gpu"));
    }

    #[test]
    fn compiled_run_collection_reports_preflight_failure_as_terminal_output() {
        let mut host = TestNativeRunHost::default();
        let output = run_compiled_runs(Vec::new(), &mut host).expect("preflight failure should become CLI output");
        assert_eq!(output.exit_code, 1);
        assert_eq!(output.stderr_chunks, ["Error: Execution requires at least one compiled run.\n"]);
    }

    #[test]
    fn host_hooks_forward_interruption_and_signal_classification() {
        let interruption = TestHostError::sigint("stop");
        let mut host = TestNativeRunHost {
            interruption_results: [Err(interruption.clone())].into(),
            ..TestNativeRunHost::default()
        };
        let mut hooks = HostRunHooks { host: &mut host, resident_scan: None };
        assert_eq!(hooks.check_interruption(), Err(interruption.clone()));
        assert_eq!(
            <HostRunHooks<'_, TestNativeRunHost> as RunHooks>::interruption_signal_name(&interruption),
            Some("SIGINT")
        );
        assert_eq!(host.calls, ["check_interruption"]);
    }

    #[test]
    fn direct_interruption_check_preserves_host_error() {
        let interruption = TestHostError::sigint("pending signal");
        let mut host = TestNativeRunHost {
            interruption_results: [Err(interruption.clone())].into(),
            ..TestNativeRunHost::default()
        };
        assert_eq!(check_interruption(&mut host), Err(interruption));
    }

    #[test]
    fn terminal_results_distinguish_success_failure_and_interruptions() {
        let mut host = TestNativeRunHost::default();
        let completion = completed_terminal_result(&[g_engine::PhenotypeRunArtifact {
            output_run_directory: "run".to_string(),
            parquet_dataset_directory: "run/parquet".to_string(),
        }]);
        assert_eq!(completion.exit_code, 0);
        assert_eq!(
            completion.stdout_chunks,
            ["Success. Run saved to run\n", "Parquet dataset saved to run/parquet\n",]
        );

        let failure = TestHostError::failure("backend failed");
        assert_eq!(
            failed_terminal_result(&mut host, None, &failure, None),
            CliRunResult {
                exit_code: 1,
                stdout_chunks: Vec::new(),
                stderr_chunks: vec!["Error: backend failed\n".to_string()],
            }
        );
        assert_eq!(terminal_result_from_error(&mut host, None, "thread", &failure).exit_code, 1);

        for (interruption, expected_exit_code, expected_resume_text) in [
            (NativeRunInterruption::Sigint, 130, false),
            (NativeRunInterruption::FlushedSigint, 130, true),
            (NativeRunInterruption::Sigterm, 143, true),
        ] {
            let output = interrupted_terminal_result(interruption);
            assert_eq!(output.exit_code, expected_exit_code);
            assert_eq!(
                output.stderr_chunks.concat().contains("saved committed output for resume"),
                expected_resume_text
            );
        }

        let sigint_error = TestHostError::sigint("interrupted");
        assert_eq!(terminal_result_from_error(&mut host, None, "thread", &sigint_error).exit_code, 130);
    }

    #[test]
    fn runtime_close_failure_never_overwrites_an_existing_failure() {
        let close_failure = runtime_close_failure_result(0, "TelemetryRunError", "flush failed");
        assert_eq!(close_failure.exit_code, 1);
        assert_eq!(close_failure.stderr_chunks, ["Error: flush failed\n"]);
        assert_eq!(
            runtime_close_failure_result(130, "TelemetryRunError", "flush failed"),
            CliRunResult { exit_code: 130, ..CliRunResult::default() }
        );
    }

    fn completed_output() -> CliRunResult {
        completed_terminal_result(&[g_engine::PhenotypeRunArtifact {
            output_run_directory: "saved-run".to_string(),
            parquet_dataset_directory: "saved-run/parts".to_string(),
        }])
    }

    #[test]
    fn late_signal_preserves_saved_paths_and_stops_before_the_next_batch_entry() {
        for (kind, signal, code) in [(TestErrorKind::Sigint, "SIGINT", 130), (TestErrorKind::Sigterm, "SIGTERM", 143)] {
            for run_count in [1, 2] {
                let mut host = TestNativeRunHost {
                    interruption_results: [Err(TestHostError { kind, message: signal.to_string() })].into(),
                    ..TestNativeRunHost::default()
                };
                let output = observe_final_signal(&mut host, completed_output()).into_batch_output(1, run_count);
                assert_eq!(output.exit_code, if run_count == 1 { 0 } else { code });
                assert_eq!(output.stdout_chunks, completed_output().stdout_chunks);
                let stderr = output.stderr_chunks.concat();
                assert!(stderr.contains(signal));
                assert!(!stderr.contains("for resume"));
                assert_eq!(stderr.contains("Batch stopped before run 2."), run_count == 2);
            }
        }
    }

    #[test]
    fn timing_failure_and_late_signal_preserve_paths_and_the_first_error() {
        let mut output = completed_output();
        output.append(runtime_close_failure_result(output.exit_code, "TimingFileError", "timing failed"));
        output.append(runtime_close_failure_result(output.exit_code, "TelemetryRunError", "telemetry failed"));
        let mut host = TestNativeRunHost {
            interruption_results: [Err(TestHostError::sigint("late signal"))].into(),
            ..TestNativeRunHost::default()
        };
        let finished = observe_final_signal(&mut host, output);
        assert_eq!(finished.output.exit_code, 1);
        assert_eq!(finished.output.stdout_chunks, completed_output().stdout_chunks);
        assert_eq!(finished.output.stderr_chunks, ["Error: timing failed\n"]);
        assert!(finished.late_signal.is_none());
        assert!(host.interruption_results.is_empty());
    }

    #[test]
    fn final_signal_check_preserves_flushed_interruption_and_classifies_non_signal_errors() {
        let mut host = TestNativeRunHost {
            interruption_results: [
                Err(TestHostError::sigint("late signal")),
                Err(TestHostError::failure("handler failed")),
            ]
            .into(),
            ..TestNativeRunHost::default()
        };
        let interrupted = interrupted_terminal_result(NativeRunInterruption::Sigterm);
        let finished = observe_final_signal(&mut host, interrupted);
        assert_eq!(finished.output, interrupted_terminal_result(NativeRunInterruption::Sigterm));
        let failed = observe_final_signal(&mut host, completed_output());
        assert_eq!(failed.output.exit_code, 1);
        assert_eq!(failed.output.stdout_chunks, completed_output().stdout_chunks);
        assert_eq!(failed.output.stderr_chunks, ["Error: handler failed\n"]);
    }

    #[test]
    fn jax_configuration_skips_reconfiguration_and_applies_cpu_policy_once() {
        let mut run_plan =
            crate::test_support::run_plan(Path::new("jax-configuration"), g_plan::AssociationMode::Regenie2Linear);
        run_plan.compute.jax_cache_directory = Some("runner-cache".to_string());
        let policy = build_jax_runtime_policy(&run_plan).expect("test JAX policy should build");
        let mut host = TestNativeRunHost::default();
        let mut skipped_session = JaxRuntimeSetupSession::new(false, &policy);
        configure_jax_runtime(&mut host, &mut skipped_session).expect("configured runtime should be reused");
        assert_eq!(host.calls, Vec::<&str>::new());

        let mut setup_session = JaxRuntimeSetupSession::new(true, &policy);
        configure_jax_runtime(&mut host, &mut setup_session).expect("CPU runtime should configure");
        assert_eq!(host.calls, ["apply_jax_config_updates"]);
        assert_eq!(host.config_update_names.len(), 7);
    }

    #[test]
    fn jax_gpu_validation_preserves_discovery_interruptions() {
        let mut run_plan =
            crate::test_support::run_plan(Path::new("jax-interruption"), g_plan::AssociationMode::Regenie2Linear);
        run_plan.compute.device = g_plan::Device::Gpu;
        let policy = build_jax_runtime_policy(&run_plan).expect("test JAX policy should build");
        for (error_kind, expected_exit_code) in
            [(TestErrorKind::Sigint, 130), (TestErrorKind::Sigterm, 143), (TestErrorKind::FlushedSigint, 130)]
        {
            let expected_error = TestHostError { kind: error_kind, message: "discovery interrupted".to_string() };
            let mut host = TestNativeRunHost {
                observed_devices_error: Some(expected_error.clone()),
                ..TestNativeRunHost::default()
            };
            let mut setup_session = JaxRuntimeSetupSession::new(true, &policy);
            let error = validate_jax_gpu_runtime(&mut host, &mut setup_session, true)
                .expect_err("device discovery should preserve interruptions");

            assert_eq!(error, expected_error);
            assert_eq!(host.calls, ["observe_jax_devices"]);
            assert_eq!(setup_session.gpu_validation_status, crate::jax_runtime::JaxGpuValidationStatus::Pending);
            let output = terminal_result_from_error(&mut host, None, "test-thread", &error);
            assert_eq!(output.exit_code, expected_exit_code);
            assert!(!output.stderr_chunks.concat().contains("CUDA-enabled JAX backend"));
        }
    }

    #[test]
    fn jax_gpu_validation_preserves_backend_failure_diagnostic() {
        let mut run_plan =
            crate::test_support::run_plan(Path::new("jax-failure"), g_plan::AssociationMode::Regenie2Linear);
        run_plan.compute.device = g_plan::Device::Gpu;
        let policy = build_jax_runtime_policy(&run_plan).expect("test JAX policy should build");
        let mut host = TestNativeRunHost {
            observed_devices_error: Some(TestHostError::failure("CUDA initialization failed")),
            ..TestNativeRunHost::default()
        };
        let mut setup_session = JaxRuntimeSetupSession::new(true, &policy);
        let error = validate_jax_gpu_runtime(&mut host, &mut setup_session, true)
            .expect_err("device discovery failure should explain GPU setup requirements");

        assert_eq!(error.kind, TestErrorKind::Failure);
        assert!(error.message.contains("no CUDA-enabled JAX backend could be initialized"));
        assert_eq!(host.calls, ["observe_jax_devices"]);
        assert_eq!(setup_session.gpu_validation_status, crate::jax_runtime::JaxGpuValidationStatus::Pending);
        assert_eq!(terminal_result_from_error(&mut host, None, "test-thread", &error).exit_code, 1);
    }

    #[test]
    fn jax_gpu_validation_skips_device_discovery_without_driver() {
        let mut run_plan =
            crate::test_support::run_plan(Path::new("jax-missing-driver"), g_plan::AssociationMode::Regenie2Linear);
        run_plan.compute.device = g_plan::Device::Gpu;
        let policy = build_jax_runtime_policy(&run_plan).expect("test JAX policy should build");
        let mut host = TestNativeRunHost::default();
        let mut setup_session = JaxRuntimeSetupSession::new(true, &policy);
        let error = validate_jax_gpu_runtime(&mut host, &mut setup_session, false)
            .expect_err("missing NVIDIA driver should fail before JAX device discovery");

        assert_eq!(error.kind, TestErrorKind::Failure);
        assert!(error.message.contains("cannot see the NVIDIA driver"));
        assert_eq!(host.calls, Vec::<&str>::new());
    }

    #[test]
    fn invalid_bgen_lifecycle_configures_fake_backend_and_translates_engine_failure() {
        if !execute_isolated_test_body(
            "run::tests::invalid_bgen_lifecycle_configures_fake_backend_and_translates_engine_failure",
            "G_RUNNER_INVALID_BGEN_LIFECYCLE_TEST_CHILD",
        ) {
            return;
        }
        let fixture = TemporaryRunFixture::new();
        let mut run_plan = fixture.run_plan(g_plan::AssociationMode::Regenie2Linear);
        run_plan.compute.jax_cache_directory = Some(fixture.root_path().join("jax-cache").display().to_string());
        let mut host = TestNativeRunHost::default();
        let output = run_compiled_cli(compiled_run(run_plan), &mut host)
            .expect("engine failure should become terminal output")
            .output;

        assert_eq!(output.exit_code, 1);
        let error_text = output.stderr_chunks.concat();
        assert!(error_text.contains("Unexpected end of file while reading BGEN bytes"));
        assert_eq!(host.backend_plan_kinds, [BackendPlanKind::Linear]);
        assert_eq!(host.config_update_names.len(), 7);
        assert!(host.calls.starts_with(&[
            "current_thread_name",
            "install_python_logging",
            "apply_jax_config_updates",
            "create_backend",
        ]));
        assert_eq!(host.calls.last(), Some(&"check_interruption"));
        assert!(!host.calls.contains(&"observe_jax_devices"));
    }

    #[test]
    fn late_interrupt_cannot_replace_an_invalid_bgen_error() {
        if !execute_isolated_test_body(
            "run::tests::late_interrupt_cannot_replace_an_invalid_bgen_error",
            "G_RUNNER_LATE_INTERRUPT_TEST_CHILD",
        ) {
            return;
        }
        let fixture = TemporaryRunFixture::new();
        let mut run_plan = fixture.run_plan(g_plan::AssociationMode::Regenie2Linear);
        run_plan.compute.jax_cache_directory = Some(fixture.root_path().join("jax-cache").display().to_string());
        let mut host = TestNativeRunHost {
            interruption_results: [Err(TestHostError::sigint("late signal"))].into(),
            ..TestNativeRunHost::default()
        };
        let output = run_compiled_runs(vec![compiled_run(run_plan)], &mut host).expect("terminal output");
        assert!(host.interruption_results.is_empty());
        assert_eq!(output.exit_code, 1);
        assert!(output.stderr_chunks.concat().contains("Unexpected end of file while reading BGEN bytes"));
        assert!(!output.stderr_chunks.concat().contains("Interrupted"));
    }

    #[test]
    fn thread_name_failure_escapes_before_runtime_or_backend_setup() {
        if !execute_isolated_test_body(
            "run::tests::thread_name_failure_escapes_before_runtime_or_backend_setup",
            "G_RUNNER_THREAD_NAME_FAILURE_TEST_CHILD",
        ) {
            return;
        }
        let fixture = TemporaryRunFixture::new();
        let expected_error = TestHostError::failure("thread unavailable");
        let mut host =
            TestNativeRunHost { current_thread_error: Some(expected_error.clone()), ..TestNativeRunHost::default() };
        let result =
            run_compiled_cli(compiled_run(fixture.run_plan(g_plan::AssociationMode::Regenie2Linear)), &mut host);
        assert_eq!(result, Err(expected_error));
        assert_eq!(host.calls, ["current_thread_name"]);
    }

    #[test]
    fn poisoned_runtime_mutex_is_reported_without_panicking() {
        let runtime_state = Arc::new(Mutex::new(RunnerProcessRuntimeState::default()));
        let poisoned_state = Arc::clone(&runtime_state);
        let _ = std::thread::spawn(move || {
            let _guard = poisoned_state.lock().expect("test mutex should initially lock");
            panic!("poison runner test mutex");
        })
        .join();
        let error = match lock_runtime_state(&runtime_state) {
            Ok(_guard) => panic!("poisoned mutex should fail"),
            Err(error) => error,
        };
        assert_eq!(error, "Runtime state mutex was poisoned.");
    }

    #[test]
    fn host_error_classification_covers_all_error_kinds() {
        let mut host = TestNativeRunHost::default();
        let sigterm_error = TestHostError { kind: TestErrorKind::Sigterm, message: "term".to_string() };
        let flushed_error = TestHostError { kind: TestErrorKind::FlushedSigint, message: "flushed".to_string() };
        assert_eq!(terminal_result_from_error(&mut host, None, "thread", &sigterm_error).exit_code, 143);
        assert_eq!(terminal_result_from_error(&mut host, None, "thread", &flushed_error).exit_code, 130);
    }
}
