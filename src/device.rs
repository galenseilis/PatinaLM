use crate::{Error, Result};

/// GPU manufacturer / vendor to select.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuVendor {
    /// Any vendor (AMD, NVIDIA, Intel, ...).
    #[default]
    Any,
    /// AMD / ATI (Vulkan RADV, AMDVLK, or ROCm-enabled Vulkan).
    Amd,
    /// NVIDIA (Vulkan or proprietary driver).
    Nvidia,
    /// Intel.
    Intel,
    /// Another vendor.
    Other,
}

impl GpuVendor {
    /// Classifies a Vulkan PCI vendor ID.
    pub fn from_vendor_id(id: u32) -> Self {
        match id {
            0x1002 => Self::Amd,
            0x10DE => Self::Nvidia,
            0x8086 => Self::Intel,
            0x10005 | 0x10006 => Self::Other, // Mesa / software IDs
            _ => Self::Other,
        }
    }

    /// Human-readable name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::Amd => "AMD",
            Self::Nvidia => "NVIDIA",
            Self::Intel => "Intel",
            Self::Other => "other",
        }
    }
}

/// Compute device selection passed to [`PromptResponseLM::new_with_device`](crate::PromptResponseLM::new_with_device).
///
/// By default [`Device::Auto`] picks the best available GPU (AMD first, then
/// NVIDIA, then other vendors) and silently falls back to the CPU if none is
/// usable. Explicit GPU selections error when the requested hardware is absent,
/// unless `.fallback_to_cpu()` is chained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    /// Prefer a GPU (AMD prioritized), fall back to CPU if none is available.
    #[default]
    Auto,
    /// Always use the CPU implementation.
    Cpu,
    /// Request a GPU, optionally restricted to a vendor, with optional CPU fallback.
    Gpu {
        vendor: GpuVendor,
        fallback_to_cpu: bool,
    },
}

impl Device {
    /// Always use the CPU implementation.
    pub fn cpu() -> Self {
        Self::Cpu
    }

    /// Automatically choose the best GPU (AMD prioritized), or CPU fallback.
    pub fn auto() -> Self {
        Self::Auto
    }

    /// Any available GPU, erroring if there is none.
    pub fn gpu() -> Self {
        Self::Gpu {
            vendor: GpuVendor::Any,
            fallback_to_cpu: false,
        }
    }

    /// Require an AMD GPU (no CPU fallback).
    pub fn amd() -> Self {
        Self::Gpu {
            vendor: GpuVendor::Amd,
            fallback_to_cpu: false,
        }
    }

    /// Require an NVIDIA GPU (no CPU fallback).
    pub fn nvidia() -> Self {
        Self::Gpu {
            vendor: GpuVendor::Nvidia,
            fallback_to_cpu: false,
        }
    }

    /// Require an Intel GPU (no CPU fallback).
    pub fn intel() -> Self {
        Self::Gpu {
            vendor: GpuVendor::Intel,
            fallback_to_cpu: false,
        }
    }

    /// Returns this selection with CPU fallback enabled.
    pub fn fallback_to_cpu(self) -> Self {
        match self {
            Self::Auto => Self::Auto,
            Self::Cpu => Self::Cpu,
            Self::Gpu { vendor, .. } => Self::Gpu {
                vendor,
                fallback_to_cpu: true,
            },
        }
    }

    pub fn allows_cpu_fallback(&self) -> bool {
        match self {
            Self::Auto => true,
            Self::Cpu => true,
            Self::Gpu {
                fallback_to_cpu, ..
            } => *fallback_to_cpu,
        }
    }

    /// Resolves this selection against the adapters currently present.
    pub fn resolve(self) -> Result<ActiveDevice> {
        #[cfg(feature = "gpu")]
        {
            let adapters = crate::gpu::enumerate_adapters();
            match self {
                Device::Cpu => Ok(ActiveDevice::Cpu),
                Device::Auto => {
                    let real: Vec<_> = adapters.iter().filter(|a| !a.is_software).collect();
                    match real.into_iter().max_by_key(|a| adapter_rank(a)) {
                        Some(best) => Ok(best.active_device()),
                        None => Ok(ActiveDevice::Cpu),
                    }
                }
                Device::Gpu {
                    vendor,
                    fallback_to_cpu,
                } => {
                    let matches: Vec<_> = adapters
                        .iter()
                        .filter(|a| {
                            !a.is_software && (vendor == GpuVendor::Any || a.vendor == vendor)
                        })
                        .collect();
                    if let Some(best) = matches.into_iter().max_by_key(|a| adapter_rank(a)) {
                        Ok(best.active_device())
                    } else if fallback_to_cpu {
                        Ok(ActiveDevice::Cpu)
                    } else {
                        Err(Error::GpuUnavailable(format!(
                            "no {} GPU adapter found (available: {})",
                            vendor.as_str(),
                            if adapters.is_empty() {
                                "none".to_string()
                            } else {
                                adapters
                                    .iter()
                                    .map(|a| format!("{} [{}]", a.name, a.vendor.as_str()))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            }
                        )))
                    }
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            match self {
                Device::Cpu | Device::Auto => Ok(ActiveDevice::Cpu),
                Device::Gpu { .. } => Err(Error::GpuUnavailable(
                    "compiled without the `gpu` feature".into(),
                )),
            }
        }
    }
}

/// Description of a GPU adapter discovered on the system.
#[cfg(feature = "gpu")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AdapterDescription {
    pub name: String,
    pub vendor: GpuVendor,
    pub backend: &'static str,
    pub is_software: bool,
    pub discrete: bool,
}

#[cfg(feature = "gpu")]
impl AdapterDescription {
    pub fn active_device(&self) -> ActiveDevice {
        ActiveDevice::Gpu {
            name: self.name.clone(),
            vendor: self.vendor,
            backend: self.backend,
            is_software: self.is_software,
        }
    }
}

#[cfg(feature = "gpu")]
fn adapter_rank(a: &AdapterDescription) -> i32 {
    // AMD is prioritized, then NVIDIA, then other real vendors; discrete beats integrated.
    let vendor_score = match a.vendor {
        GpuVendor::Amd => 40,
        GpuVendor::Nvidia => 30,
        GpuVendor::Intel => 15,
        GpuVendor::Other => 10,
        GpuVendor::Any => 0,
    };
    vendor_score + if a.discrete { 5 } else { 0 }
}

/// The compute device actually in use after resolving a [`Device`] selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActiveDevice {
    Cpu,
    Gpu {
        name: String,
        vendor: GpuVendor,
        backend: &'static str,
        is_software: bool,
    },
}

impl ActiveDevice {
    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu { .. })
    }

    pub fn vendor(&self) -> Option<GpuVendor> {
        match self {
            Self::Cpu => None,
            Self::Gpu { vendor, .. } => Some(*vendor),
        }
    }

    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Cpu => None,
            Self::Gpu { name, .. } => Some(name),
        }
    }

    pub fn backend(&self) -> Option<&'static str> {
        match self {
            Self::Cpu => None,
            Self::Gpu { backend, .. } => Some(*backend),
        }
    }

    /// Human-readable summary suitable for logging.
    pub fn describe(&self) -> String {
        match self {
            Self::Cpu => "CPU".to_string(),
            Self::Gpu {
                name,
                vendor,
                backend,
                ..
            } => format!("{backend} GPU ({}, {name})", vendor.as_str()),
        }
    }
}

/// Lists all selectable compute devices (non-software GPU adapters plus the CPU).
pub fn available_devices() -> Vec<ActiveDevice> {
    #[cfg(feature = "gpu")]
    let devices: Vec<ActiveDevice> = crate::gpu::enumerate_adapters()
        .into_iter()
        .filter(|a| !a.is_software)
        .map(|a| a.active_device())
        .chain(std::iter::once(ActiveDevice::Cpu))
        .collect();
    #[cfg(not(feature = "gpu"))]
    let devices: Vec<ActiveDevice> = vec![ActiveDevice::Cpu];
    devices
}
