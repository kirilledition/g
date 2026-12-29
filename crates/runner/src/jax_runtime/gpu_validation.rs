use std::borrow::Cow;
use std::path::Path;

use super::{
    JAX_GPU_DEVICE_PLATFORM_NAME, JaxDevice, JaxGpuValidationPlan, JaxGpuValidationStatus, NVIDIA_CONTROL_DEVICE_PATH,
    NVIDIA_DRIVER_DIRECTORY_PATH, NVIDIA_UVM_DEVICE_PATH,
};

#[must_use]
pub(crate) fn nvidia_driver_files_are_visible() -> bool {
    Path::new(NVIDIA_CONTROL_DEVICE_PATH).exists()
        || Path::new(NVIDIA_UVM_DEVICE_PATH).exists()
        || Path::new(NVIDIA_DRIVER_DIRECTORY_PATH).exists()
}

#[must_use]
pub(crate) fn plan_jax_gpu_validation(
    nvidia_driver_visible: bool,
    backend_initialization_failed: bool,
    devices: &[JaxDevice],
) -> JaxGpuValidationPlan {
    if !nvidia_driver_visible {
        return JaxGpuValidationPlan {
            status: JaxGpuValidationStatus::Failed,
            message: "JAX GPU execution was requested, but this process cannot see the NVIDIA driver or device files. \
                      Observed no /dev/nvidiactl, no /dev/nvidia-uvm, and no /proc/driver/nvidia. \
                      Check the NVIDIA driver and device access in this session or container. On a cluster, request a GPU."
                .into(),
        };
    }
    if backend_initialization_failed {
        return JaxGpuValidationPlan {
            status: JaxGpuValidationStatus::Failed,
            message: "JAX GPU execution was requested, but no CUDA-enabled JAX backend could be initialized. \
                      Check the NVIDIA driver, device access and CUDA_VISIBLE_DEVICES in this session. \
                      Verify that the driver supports the installed JAX CUDA plugin. In a source checkout, \
                      restore the pinned CUDA dependencies with `uv sync --frozen`."
                .into(),
        };
    }
    if devices.iter().any(|device| device.platform == JAX_GPU_DEVICE_PLATFORM_NAME) {
        return JaxGpuValidationPlan {
            status: JaxGpuValidationStatus::Succeeded,
            message: Cow::Borrowed("JAX reported at least one GPU device."),
        };
    }
    let mut message =
        String::from("JAX GPU execution was requested, but JAX did not report any GPU devices. Observed devices: ");
    if devices.is_empty() {
        message.push_str("none");
    } else {
        for (device_index, device) in devices.iter().enumerate() {
            if device_index != 0 {
                message.push_str(", ");
            }
            message.push_str(&device.description);
        }
    }
    message.push('.');
    JaxGpuValidationPlan { status: JaxGpuValidationStatus::Failed, message: Cow::Owned(message) }
}

#[cfg(test)]
mod tests {
    use super::plan_jax_gpu_validation;
    use crate::jax_runtime::{JaxDevice, JaxGpuValidationStatus};

    #[test]
    fn validation_rejects_invisible_driver_before_device_discovery() {
        let plan = plan_jax_gpu_validation(
            false,
            true,
            &[JaxDevice { platform: "gpu".to_string(), description: "ignored".to_string() }],
        );
        assert_eq!(plan.status, JaxGpuValidationStatus::Failed);
        assert!(plan.message.contains("cannot see the NVIDIA driver"));
    }

    #[test]
    fn validation_distinguishes_backend_initialization_failure() {
        let plan = plan_jax_gpu_validation(true, true, &[]);
        assert_eq!(plan.status, JaxGpuValidationStatus::Failed);
        assert!(plan.message.contains("no CUDA-enabled JAX backend could be initialized"));
        assert!(plan.message.contains("`uv sync --frozen`"));
    }

    #[test]
    fn validation_accepts_any_reported_gpu_device() {
        let plan = plan_jax_gpu_validation(
            true,
            false,
            &[
                JaxDevice { platform: "cpu".to_string(), description: "CPU".to_string() },
                JaxDevice { platform: "gpu".to_string(), description: "NVIDIA GPU".to_string() },
            ],
        );
        assert_eq!(plan.status, JaxGpuValidationStatus::Succeeded);
        assert_eq!(plan.message, "JAX reported at least one GPU device.");
    }

    #[test]
    fn validation_reports_empty_and_non_gpu_observations() {
        let empty_plan = plan_jax_gpu_validation(true, false, &[]);
        assert_eq!(empty_plan.status, JaxGpuValidationStatus::Failed);
        assert!(empty_plan.message.ends_with("Observed devices: none."));

        let cpu_plan = plan_jax_gpu_validation(
            true,
            false,
            &[
                JaxDevice { platform: "cpu".to_string(), description: "CPU 0".to_string() },
                JaxDevice { platform: "tpu".to_string(), description: "TPU 0".to_string() },
            ],
        );
        assert_eq!(cpu_plan.status, JaxGpuValidationStatus::Failed);
        assert!(cpu_plan.message.ends_with("Observed devices: CPU 0, TPU 0."));
    }
}
