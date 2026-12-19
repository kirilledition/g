//! Describe the completed work of this invocation, independently of its resume manifest.

use crate::backend::{AssociationBackend, FirthComponents, GenotypeDeliveryCapability};
use crate::delivery_execution::AssociationDeliveryReport;

const SUMMARY_EVENT: &str = "association_execution_summary";

#[derive(serde::Serialize)]
pub(super) struct ExecutionSummary {
    requested_device: &'static str,
    jax_platform: String,
    genotype_format: &'static str,
    decoder: &'static str,
    decoder_fallback_reason: Option<&'static str>,
    processed_chunk_count: usize,
    host_decode_count: usize,
    nvcomp_decode_count: usize,
    shared_source_decode_count: usize,
    firth_components: &'static str,
    firth_fallback_reason: Option<&'static str>,
    firth_candidate_count: usize,
}

impl ExecutionSummary {
    pub(super) fn new(
        device: g_plan::Device,
        format: g_plan::GpuGenotypeFormat,
        backend: Option<&impl AssociationBackend>,
    ) -> Self {
        let mut summary = Self::from_selection(
            device,
            format,
            backend.map_or("none", |backend| backend.platform().unwrap_or("unknown")),
            backend.map_or(FirthComponents::NotApplicable, AssociationBackend::firth_components),
        );
        if device == g_plan::Device::Gpu
            && format == g_plan::GpuGenotypeFormat::Packed8
            && backend
                .is_some_and(|backend| backend.genotype_delivery_capability() == GenotypeDeliveryCapability::HostOnly)
        {
            summary.decoder_fallback_reason = Some("backend_host_only");
        }
        summary
    }

    fn from_selection(
        device: g_plan::Device,
        format: g_plan::GpuGenotypeFormat,
        platform: &str,
        components: FirthComponents,
    ) -> Self {
        let (firth_components, firth_fallback_reason) = match components {
            FirthComponents::NotApplicable => ("not_applicable", None),
            FirthComponents::Jax => ("jax", None),
            FirthComponents::Cuda => ("cuda", None),
            FirthComponents::JaxFallback { reason } => ("jax", Some(reason)),
        };
        Self {
            requested_device: device.as_str(),
            jax_platform: platform.to_owned(),
            genotype_format: format.as_str(),
            decoder: "none",
            decoder_fallback_reason: None,
            processed_chunk_count: 0,
            host_decode_count: 0,
            nvcomp_decode_count: 0,
            shared_source_decode_count: 0,
            firth_components,
            firth_fallback_reason,
            firth_candidate_count: 0,
        }
    }

    pub(super) fn record_completed_deliveries(&mut self, reports: &[AssociationDeliveryReport]) {
        for report in reports {
            self.processed_chunk_count += report.processed_chunk_count;
            self.host_decode_count += report.host_decode_count;
            self.nvcomp_decode_count += report.nvcomp_decode_count;
            self.shared_source_decode_count += report.shared_source_decode_count;
            self.firth_candidate_count += report.firth_candidate_count;
        }
        let decoded_on_device = self.nvcomp_decode_count > 0 || self.shared_source_decode_count > 0;
        self.decoder = match (self.host_decode_count > 0, decoded_on_device) {
            (false, false) => "none",
            (true, false) => "host",
            (false, true) => "nvcomp",
            (true, true) => "mixed",
        };
        if self.host_decode_count == 0 || self.requested_device != g_plan::Device::Gpu.as_str() {
            self.decoder_fallback_reason = None;
        } else if self.genotype_format == g_plan::GpuGenotypeFormat::Dosage.as_str() {
            self.decoder_fallback_reason = Some("dosage_required");
        } else if self.decoder_fallback_reason.is_none() {
            // A packed8-capable backend receives host values only when there is no raw-DEFLATE layout.
            self.decoder_fallback_reason = Some("non_zlib_compression");
        }
    }

    pub(super) fn emit<BackendError, HookError>(
        &self,
        telemetry_session: &g_runtime::TelemetryRunSession,
        thread_name: &str,
    ) -> Result<(), super::CoordinatedRunDetailError<BackendError, HookError>> {
        if telemetry_session.is_enabled() {
            telemetry_session.emit_current_event(thread_name, SUMMARY_EVENT, "info", self)?;
        } else {
            g_runtime::emit_diagnostic_event("info", SUMMARY_EVENT, "Completed association execution.", self)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{AssociationDeliveryReport, ExecutionSummary, FirthComponents};
    use g_plan::{Device, GpuGenotypeFormat};

    #[test]
    fn resume_without_work_reports_no_execution() {
        let mut summary = ExecutionSummary::from_selection(
            Device::Gpu,
            GpuGenotypeFormat::Packed8,
            "none",
            FirthComponents::NotApplicable,
        );
        summary.record_completed_deliveries(&[AssociationDeliveryReport::default()]);
        assert_eq!(summary.jax_platform, "none");
        assert_eq!(summary.decoder, "none");
        assert_eq!(summary.processed_chunk_count, 0);
        assert_eq!(summary.firth_components, "not_applicable");
        assert_eq!(summary.firth_fallback_reason, None);
    }

    #[test]
    fn shared_decode_is_distinct_from_group_consumption_and_direct_decode() {
        let mut summary = ExecutionSummary::from_selection(
            Device::Gpu,
            GpuGenotypeFormat::Packed8,
            "cuda",
            FirthComponents::NotApplicable,
        );
        summary.record_completed_deliveries(&[
            AssociationDeliveryReport {
                processed_chunk_count: 2,
                shared_source_decode_count: 1,
                nvcomp_decode_count: 1,
                ..AssociationDeliveryReport::default()
            },
            AssociationDeliveryReport { processed_chunk_count: 1, ..AssociationDeliveryReport::default() },
        ]);
        assert_eq!(summary.decoder, "nvcomp");
        assert_eq!(summary.processed_chunk_count, 3);
        assert_eq!(summary.shared_source_decode_count, 1);
        assert_eq!(summary.nvcomp_decode_count, 1);
        assert_eq!(summary.decoder_fallback_reason, None);
    }

    #[test]
    fn packed8_without_raw_deflate_layout_reports_host_delivery() {
        let mut summary =
            ExecutionSummary::from_selection(Device::Gpu, GpuGenotypeFormat::Packed8, "cuda", FirthComponents::Jax);
        summary.record_completed_deliveries(&[AssociationDeliveryReport {
            processed_chunk_count: 2,
            host_decode_count: 2,
            ..AssociationDeliveryReport::default()
        }]);
        assert_eq!(summary.decoder, "host");
        assert_eq!(summary.decoder_fallback_reason, Some("non_zlib_compression"));
        assert_eq!(summary.firth_fallback_reason, None);
    }

    #[test]
    fn host_delivery_and_firth_fallback_are_independent_of_platform() {
        let mut summary = ExecutionSummary::from_selection(
            Device::Gpu,
            GpuGenotypeFormat::Dosage,
            "cuda",
            FirthComponents::JaxFallback { reason: "cuda_driver_too_old" },
        );
        summary.record_completed_deliveries(&[AssociationDeliveryReport {
            processed_chunk_count: 3,
            host_decode_count: 3,
            firth_candidate_count: 25,
            ..AssociationDeliveryReport::default()
        }]);
        assert_eq!(summary.jax_platform, "cuda");
        assert_eq!(summary.decoder, "host");
        assert_eq!(summary.decoder_fallback_reason, Some("dosage_required"));
        assert_eq!(summary.firth_components, "jax");
        assert_eq!(summary.firth_fallback_reason, Some("cuda_driver_too_old"));
        assert_eq!(summary.firth_candidate_count, 25);
    }
}
