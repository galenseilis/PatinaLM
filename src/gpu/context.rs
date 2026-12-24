use std::sync::{Arc, Mutex, OnceLock};

/// Mesa's Vulkan loader can crash (`dlclose` of an ICD) when multiple wgpu
/// instances are created and torn down concurrently across threads. Sharing a
/// single process-wide wgpu `Instance` keeps the Vulkan loader alive for the
/// lifetime of the process and avoids that race.
static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();
static GPU_INIT_LOCK: Mutex<()> = Mutex::new(());

fn global_instance() -> &'static wgpu::Instance {
    INSTANCE.get_or_init(|| {
        let _guard = GPU_INIT_LOCK.lock().unwrap();
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        })
    })
}

use bytemuck::Pod;
use wgpu::util::DeviceExt;

use super::kernels::{kernel_index, KERNELS};
use crate::device::{AdapterDescription, GpuVendor};
use crate::ActiveDevice;
use crate::{Error, Result};

/// Enumeration of Vulkan GPU adapters via wgpu (RADV for AMD, NVK/NVIDIA for NVIDIA).
pub(crate) fn enumerate_adapters() -> Vec<AdapterDescription> {
    let instance = global_instance();
    let _guard = GPU_INIT_LOCK.lock().unwrap();
    pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
        .into_iter()
        .map(|adapter| {
            let info = adapter.get_info();
            let name_is_software = [
                "llvmpipe",
                "lavapipe",
                "softpipe",
                "swiftshader",
                "software",
            ]
            .iter()
            .any(|s| info.name.to_lowercase().contains(s));
            AdapterDescription {
                name: info.name,
                vendor: GpuVendor::from_vendor_id(info.vendor),
                backend: backend_name(info.backend),
                is_software: info.device_type == wgpu::DeviceType::Cpu || name_is_software,
                discrete: info.device_type == wgpu::DeviceType::DiscreteGpu,
            }
        })
        .collect()
}

fn backend_name(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Dx12 => "DX12",
        wgpu::Backend::Gl => "OpenGL",
        wgpu::Backend::BrowserWebGpu => "WebGPU",
        _ => "Other",
    }
}

/// Owns the wgpu device, queue, and compiled compute pipelines.
pub(crate) struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pipelines: Vec<(wgpu::ComputePipeline, wgpu::BindGroupLayout)>,
}

impl GpuContext {
    pub fn new(target: &ActiveDevice) -> Result<Arc<Self>> {
        let instance = global_instance();
        let _guard = GPU_INIT_LOCK.lock().unwrap();
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let adapter = adapters
            .into_iter()
            .find(|a| {
                let info = a.get_info();
                match target {
                    ActiveDevice::Cpu => false,
                    ActiveDevice::Gpu {
                        name,
                        vendor,
                        backend,
                        ..
                    } => {
                        &info.name == name
                            && GpuVendor::from_vendor_id(info.vendor) == *vendor
                            && backend_name(info.backend) == *backend
                    }
                }
            })
            .ok_or_else(|| Error::GpuUnavailable("selected GPU adapter disappeared".into()))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("patina-lm"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            default_queue: wgpu::QueueDescriptor {
                label: Some("patina-lm queue"),
            },
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| Error::Gpu(format!("request_device failed: {e}")))?;

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader_cache: Vec<_> = KERNELS
            .iter()
            .map(|spec| {
                (
                    spec.name,
                    device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(spec.name),
                        source: wgpu::ShaderSource::Wgsl(
                            format!("{}{}", spec.source, spec.prelude).into(),
                        ),
                    }),
                )
            })
            .collect();
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        if let Some(err) = pollster::block_on(scope.pop()) {
            let mut detail = format!("shader compilation failed: {err}");
            for (name, module) in &shader_cache {
                let info = pollster::block_on(module.get_compilation_info());
                for msg in info.messages {
                    detail.push_str(&format!(
                        "\n  {name}: {:?}: {:?}: {}",
                        msg.location, msg.message_type, msg.message
                    ));
                }
            }
            return Err(Error::Gpu(detail));
        }

        let mut pipelines = Vec::with_capacity(KERNELS.len());
        for (spec, (_, module)) in KERNELS.iter().zip(&shader_cache) {
            let entries: Vec<_> = std::iter::once(uniform_entry(0))
                .chain(
                    spec.bindings
                        .iter()
                        .map(|&(binding, read_only)| storage_entry(binding, read_only)),
                )
                .collect();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(spec.name),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(spec.name),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(spec.name),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            pipelines.push((pipeline, layout));
        }

        Ok(Arc::new(Self {
            device,
            queue,
            pipelines,
        }))
    }

    /// Encodes one compute kernel dispatch into `encoder`.
    pub fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        kernel: &str,
        params: [u32; 8],
        buffers: &[&wgpu::Buffer],
        workgroups: (u32, u32, u32),
    ) {
        let slices: Vec<_> = buffers.iter().map(|b| (*b, 0, 0)).collect();
        self.dispatch_slices(encoder, kernel, params, &slices, workgroups);
    }

    /// Like [`dispatch`](Self::dispatch), with optional byte `(offset, size)`
    /// sub-ranges per storage buffer (`size == 0` means the whole buffer).
    pub fn dispatch_slices(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        kernel: &str,
        params: [u32; 8],
        buffers: &[(&wgpu::Buffer, u64, u64)],
        workgroups: (u32, u32, u32),
    ) {
        let idx = kernel_index(kernel);
        let (pipeline, layout) = &self.pipelines[idx];
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("uniform"),
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let entries: Vec<_> =
            std::iter::once(wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            })
            .chain(buffers.iter().enumerate().map(|(i, &(buf, offset, size))| {
                wgpu::BindGroupEntry {
                    binding: (i + 1) as u32,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: buf,
                        offset,
                        size: std::num::NonZeroU64::new(size),
                    }),
                }
            }))
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(kernel),
            layout,
            entries: &entries,
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(kernel),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
    }

    pub fn buffer_from_slice<T: Pod>(&self, data: &[T]) -> wgpu::Buffer {
        let mut contents: Vec<u8> = bytemuck::cast_slice(data).to_vec();
        // wgpu requires buffer sizes to be a multiple of 4 bytes.
        while !contents.len().is_multiple_of(4) {
            contents.push(0);
        }
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("param"),
                contents: &contents,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            })
    }

    pub fn zero_buffer(&self, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scratch"),
            size: bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Submits `encoder` and reads the requested `f32` buffers back to host memory.
    pub fn submit_and_read(
        &self,
        mut encoder: wgpu::CommandEncoder,
        reads: &[(&wgpu::Buffer, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        let staging: Vec<_> = reads
            .iter()
            .map(|&(_, len)| {
                let bytes = (len * std::mem::size_of::<f32>()) as u64;
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("readback"),
                    size: bytes.max(4),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        for ((src, len), dst) in reads.iter().zip(&staging) {
            encoder.copy_buffer_to_buffer(src, 0, dst, 0, (len * 4) as u64);
        }
        self.queue.submit(Some(encoder.finish()));

        let mut out = Vec::with_capacity(staging.len());
        for (&(_, len), buf) in reads.iter().zip(&staging) {
            let slice = buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| Error::Gpu(format!("device poll failed: {e}")))?;
            rx.recv()
                .map_err(|e| Error::Gpu(format!("buffer map callback lost: {e}")))?
                .map_err(|e| Error::Gpu(format!("buffer map failed: {e}")))?;
            let view = slice
                .get_mapped_range()
                .map_err(|e| Error::Gpu(format!("buffer view failed: {e}")))?;
            let values: Vec<f32> = bytemuck::cast_slice(&view[..len * 4]).to_vec();
            drop(view);
            buf.unmap();
            out.push(values);
        }
        Ok(out)
    }

    pub fn submit(&self, encoder: wgpu::CommandEncoder) {
        self.queue.submit(Some(encoder.finish()));
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
