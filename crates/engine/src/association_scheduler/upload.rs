//! Validate an in-flight upload while the producer prepares the next input.

use std::sync::Arc;
use std::thread;

use crossbeam_channel::{Receiver, Sender};

use super::{AssociationBackend, SchedulerControl, SchedulerError, SchedulerResult, panic_message};

pub(super) const STAGE: &str = "upload";

struct Request<Input> {
    input: Input,
    ready: Sender<Input>,
}

pub(super) struct Worker<Input> {
    requests: Sender<Request<Input>>,
    handle: thread::JoinHandle<()>,
}

impl<Input: Send + 'static> Worker<Input> {
    pub(super) fn start<Backend: AssociationBackend<TransferredInput = Input> + 'static>(
        backend: Arc<Backend>,
        control: Arc<SchedulerControl<Backend::Error>>,
    ) -> SchedulerResult<Self, Backend::Error> {
        let (requests, pending) = crossbeam_channel::bounded::<Request<Input>>(1);
        let handle = thread::Builder::new()
            .name("g-association-upload".to_string())
            .spawn(move || {
                while let Ok(Request { input, ready }) = pending.recv() {
                    if control.is_aborted() {
                        break;
                    }
                    // Publish the cause before disconnecting the waiting consumer.
                    let result =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| backend.wait_for_upload(input)));
                    let error = match result {
                        Ok(Ok(input)) => {
                            if ready.send(input).is_err() {
                                break;
                            }
                            continue;
                        }
                        Ok(Err(source)) => SchedulerError::Backend { stage: STAGE, source },
                        Err(payload) => {
                            SchedulerError::WorkerPanicked { worker: STAGE, message: panic_message(payload.as_ref()) }
                        }
                    };
                    control.record_error(error);
                    break;
                }
            })
            .map_err(|source| SchedulerError::WorkerSpawn { worker: STAGE, message: source.to_string() })?;
        Ok(Self { requests, handle })
    }

    pub(super) fn submit(&self, input: Input) -> Result<Receiver<Input>, ()> {
        // A dedicated, single-use slot lets the worker exit even if the
        // consumer aborts before receiving the corresponding compute command.
        let (ready, completion) = crossbeam_channel::bounded(1);
        self.requests.send(Request { input, ready }).map_err(|_| ())?;
        Ok(completion)
    }

    pub(super) fn join<Error>(self, control: &SchedulerControl<Error>) {
        drop(self.requests);
        if let Err(payload) = self.handle.join() {
            control.record_error(SchedulerError::WorkerPanicked {
                worker: STAGE,
                message: panic_message(payload.as_ref()),
            });
        }
    }
}
