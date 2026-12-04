//! Cross-platform `wgpu` GPU & native surface presenter for LightFinder Mobile.
//!
//! Supports:
//! - **iOS / macOS**: `CAMetalLayer *` via `wgpu::SurfaceTargetUnsafe::CoreAnimationLayer`
//! - **Android**: `ANativeWindow *` via `wgpu::SurfaceTargetUnsafe::RawHandle` (`AndroidNdkWindowHandle`)
//! - **Headless (Linux / CI / tests)**: Offscreen GPU/fallback adapter with zero window dependencies
//!
//! `PhotoRenderer` renders into its own offscreen `Rgba8Unorm` texture (already tonemapped & sRGB-encoded).
//! `BlitPresenter` copies that texture onto the native swapchain surface in a single fullscreen-triangle pass,
//! automatically preserving exact colors on both linear (`Bgra8Unorm`) and sRGB (`Bgra8UnormSrgb`) surfaces.

use anyhow::{anyhow, Result};
use std::ffi::c_void;

const BLIT_WGSL_PASSTHROUGH: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = positions[idx];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, src_sampler, in.uv);
    return vec4<f32>(c.rgb, 1.0);
}
"#;

#[allow(dead_code)]
const BLIT_WGSL_SRGB_SURFACE: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = positions[idx];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, src_sampler, in.uv);
    return vec4<f32>(srgb_to_linear(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0))), 1.0);
}
"#;

pub struct SwapchainPresenter {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl SwapchainPresenter {
    #[allow(dead_code)]
    fn new(
        device: &wgpu::Device,
        adapter: &wgpu::Adapter,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let caps = surface.get_capabilities(adapter);
        if caps.formats.is_empty() {
            return Err(anyhow!("Native surface reported zero supported texture formats"));
        }

        // PhotoRenderer outputs already-tonemapped/sRGB values into Rgba8Unorm.
        // Prefer a non-sRGB swapchain format for exact 1:1 passthrough; if only sRGB formats
        // exist, decode sRGB->linear in the blit fragment shader before hardware sRGB encode.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .unwrap_or(caps.formats[0]);

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes[0]
        };

        let alpha_mode = caps
            .alpha_modes
            .iter()
            .copied()
            .find(|m| *m == wgpu::CompositeAlphaMode::Opaque)
            .unwrap_or(caps.alpha_modes[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: width.max(64),
            height: height.max(64),
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::default(),
        };
        surface.configure(device, &config);

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pp_mobile_blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let shader_src = if format.is_srgb() {
            BLIT_WGSL_SRGB_SURFACE
        } else {
            BLIT_WGSL_PASSTHROUGH
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pp_mobile_blit_shader"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pp_mobile_blit_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_mobile_blit_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pp_mobile_blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Ok(Self {
            surface,
            config,
            pipeline,
            bgl,
            sampler,
        })
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let w = width.max(64);
        let h = height.max(64);
        if self.config.width == w && self.config.height == h {
            return false;
        }
        self.config.width = w;
        self.config.height = h;
        self.surface.configure(device, &self.config);
        true
    }

    pub fn present(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src_color_view: &wgpu::TextureView,
    ) -> Result<bool> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex) => tex,
            wgpu::CurrentSurfaceTexture::Suboptimal(tex) => {
                self.surface.configure(device, &self.config);
                tex
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(false);
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(device, &self.config);
                return Ok(false);
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(anyhow!("wgpu surface validation error"));
            }
        };

        let dst_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_mobile_blit_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pp_mobile_present_encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pp_mobile_present_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }

        queue.submit(std::iter::once(encoder.finish()));
        queue.present(frame);
        Ok(true)
    }
}

pub struct MobileGpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub presenter: Option<SwapchainPresenter>,
}

impl MobileGpuContext {
    /// Creates an offscreen/headless GPU context (used for unit tests, Linux CI, & PNG verification).
    pub fn new_headless() -> Result<Self> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(desc);
        let adapter = request_best_adapter(&instance, None)?;
        let (device, queue) = request_mobile_device(&adapter)?;
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            presenter: None,
        })
    }

    /// Creates a GPU context bound directly to an iOS/macOS `CAMetalLayer *`.
    ///
    /// # Safety
    /// `metal_layer_ptr` must be a valid, retained `CAMetalLayer *` that outlives this engine.
    #[allow(unused_variables)]
    pub unsafe fn new_metal_layer(
        metal_layer_ptr: *mut c_void,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        #[cfg(any(target_os = "ios", target_os = "macos"))]
        {
            if metal_layer_ptr.is_null() {
                return Err(anyhow!("CAMetalLayer pointer must not be null"));
            }
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = wgpu::Backends::METAL;
            let instance = wgpu::Instance::new(desc);
            let surface = instance
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(
                    metal_layer_ptr,
                ))
                .map_err(|e| anyhow!("Failed to create wgpu Metal surface: {}", e))?;
            let adapter = request_best_adapter(&instance, Some(&surface))?;
            let (device, queue) = request_mobile_device(&adapter)?;
            let presenter = SwapchainPresenter::new(&device, &adapter, surface, width, height)?;
            return Ok(Self {
                instance,
                adapter,
                device,
                queue,
                presenter: Some(presenter),
            });
        }

        #[cfg(not(any(target_os = "ios", target_os = "macos")))]
        {
            Err(anyhow!(
                "CAMetalLayer surface creation is only supported on iOS/macOS targets"
            ))
        }
    }

    /// Creates a GPU context bound directly to an Android `ANativeWindow *` (Vulkan backend).
    ///
    /// # Safety
    /// `android_window_ptr` must be a valid `ANativeWindow *` (acquired via `ANativeWindow_fromSurface`)
    /// that outlives this engine.
    #[allow(unused_variables)]
    pub unsafe fn new_android_window(
        android_window_ptr: *mut c_void,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        #[cfg(target_os = "android")]
        {
            let nn = std::ptr::NonNull::new(android_window_ptr)
                .ok_or_else(|| anyhow!("ANativeWindow pointer must not be null"))?;
            let win = raw_window_handle::AndroidNdkWindowHandle::new(nn);
            let disp = raw_window_handle::AndroidDisplayHandle::new();
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = wgpu::Backends::VULKAN;
            let instance = wgpu::Instance::new(desc);
            let surface = instance
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                    raw_display_handle: Some(raw_window_handle::RawDisplayHandle::Android(disp)),
                    raw_window_handle: raw_window_handle::RawWindowHandle::AndroidNdk(win),
                })
                .map_err(|e| anyhow!("Failed to create wgpu Android Vulkan surface: {}", e))?;
            let adapter = request_best_adapter(&instance, Some(&surface))?;
            let (device, queue) = request_mobile_device(&adapter)?;
            let presenter = SwapchainPresenter::new(&device, &adapter, surface, width, height)?;
            return Ok(Self {
                instance,
                adapter,
                device,
                queue,
                presenter: Some(presenter),
            });
        }

        #[cfg(not(target_os = "android"))]
        {
            Err(anyhow!(
                "ANativeWindow surface creation is only supported on Android targets"
            ))
        }
    }

    pub fn resize_surface(&mut self, width: u32, height: u32) -> bool {
        if let Some(ref mut p) = self.presenter {
            return p.resize(&self.device, width, height);
        }
        false
    }

    pub fn present(&mut self, src_color_view: &wgpu::TextureView) -> Result<bool> {
        if let Some(ref mut p) = self.presenter {
            return p.present(&self.device, &self.queue, src_color_view);
        }
        Ok(true)
    }
}

fn request_best_adapter(
    instance: &wgpu::Instance,
    compatible_surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter> {
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .or_else(|_| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface,
            force_fallback_adapter: true,
            ..Default::default()
        }))
    })
    .map_err(|e| anyhow!("No compatible wgpu adapter found: {:?}", e))
}

fn request_mobile_device(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pp_mobile_device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults()
            .using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .map_err(|e| anyhow!("Failed to create wgpu mobile device: {}", e))
}
