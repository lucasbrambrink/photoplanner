//! Core `wgpu` Photorealistic 3D Mountain & Weather Renderer (`PhotoRenderer`).
//!
//! Renders to an internal RGBA8 + Depth32F offscreen target so the exact same GPU pipeline
//! powers BOTH the live interactive `eframe`/`egui` native desktop viewport AND headless
//! automated PNG screenshot verification (`render_headless_png`).

use crate::camera::SceneCamera;
use crate::mesh::{build_conifer_mesh, build_warped_terrain_mesh, TerrainVertex, TreeInstance, TreeVertex};
use crate::terrain_data::TerrainSceneData;
use anyhow::{anyhow, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use pp_weather::WeatherVisualState;
use std::path::Path;
use wgpu::util::DeviceExt;

pub const PRECIP_PARTICLE_COUNT: u32 = 9_500;
pub const TERRAIN_GRID_N: u32 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceStyle {
    Photoreal = 0,
    Topo = 1,
    Relief = 2,
}

#[derive(Debug, Clone)]
pub struct FrameParams {
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub time_sec: f32,
    pub surface_style: SurfaceStyle,
    /// Shadow darkness multiplier (`1.18` = crisp deep mountain umbra)
    pub shadow_depth: f32,
    pub show_trees: bool,
    pub show_precip: bool,
    pub weather: WeatherVisualState,
}

impl Default for FrameParams {
    fn default() -> Self {
        Self {
            sun_azimuth_deg: 258.0,
            sun_elevation_deg: 7.5,
            time_sec: 0.0,
            surface_style: SurfaceStyle::Photoreal,
            shadow_depth: 1.22,
            show_trees: true,
            show_precip: true,
            weather: WeatherVisualState::default(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SceneUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_beam_rgb: [f32; 4],
    terrain_params: [f32; 4],
    weather_a: [f32; 4],
    weather_b: [f32; 4],
    fog_params: [f32; 4],
    wind_storm: [f32; 4],
    render_flags: [f32; 4],
}

pub struct PhotoRenderer {
    uniform_buf: wgpu::Buffer,
    _sky_bgl: wgpu::BindGroupLayout,
    terrain_bgl: wgpu::BindGroupLayout,
    trees_bgl: wgpu::BindGroupLayout,
    sky_bg: wgpu::BindGroup,
    terrain_bg: Option<wgpu::BindGroup>,
    trees_bg: Option<wgpu::BindGroup>,

    sky_pipeline: wgpu::RenderPipeline,
    terrain_pipeline: wgpu::RenderPipeline,
    trees_pipeline: wgpu::RenderPipeline,
    precip_pipeline: wgpu::RenderPipeline,

    terrain_vb: wgpu::Buffer,
    terrain_ib: wgpu::Buffer,
    terrain_index_count: u32,

    tree_vb: wgpu::Buffer,
    tree_ib: wgpu::Buffer,
    tree_index_count: u32,
    tree_instance_buf: Option<wgpu::Buffer>,
    tree_instance_count: u32,

    sampler_linear: wgpu::Sampler,
    sampler_nearest: wgpu::Sampler,

    // Active terrain metadata
    span_m: f32,
    near_span_m: f32,
    min_elev_m: f32,
    max_elev_m: f32,
    center_elev_m: f32,
    has_imagery: f32,

    // Offscreen render target
    pub width: u32,
    pub height: u32,
    color_tex: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

fn create_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::Texture, wgpu::TextureView) {
    let w = width.max(64);
    let h = height.max(64);
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pp_scene_color"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pp_scene_depth"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
    (color_tex, color_view, depth_tex, depth_view)
}

impl PhotoRenderer {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let target_format = wgpu::TextureFormat::Rgba8Unorm;

        let init_uniform = SceneUniforms {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0; 4],
            sun_dir: [0.0, 0.5, 0.866, 30.0],
            sun_beam_rgb: [1.0, 0.85, 0.65, 0.85],
            terrain_params: [28_000.0, 5_200.0, 0.0, 3_000.0],
            weather_a: [0.0, 0.0, 3_000.0, 0.0],
            weather_b: [0.1, 0.15, 0.25, 0.2],
            fog_params: [100.0, 400.0, 0.0, 0.08],
            wind_storm: [3.0, 1.0, 0.0, 0.4],
            render_flags: [0.0, 1.22, 1.0, 2_000.0],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pp_scene_uniforms"),
            contents: bytemuck::bytes_of(&init_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pp_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pp_nearest_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // 1. Sky + Precip bind group layout (uniform only)
        let sky_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pp_sky_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_sky_bg"),
            layout: &sky_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        // 2. Terrain bind group layout
        let terrain_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pp_terrain_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // t_height (R32Float, unfilterable -> textureLoad)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // t_detail (RGBA8)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // t_near_ortho (RGBA8)
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // t_wide_ortho (RGBA8)
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });

        // 3. Trees bind group layout (uniform + height texture)
        let trees_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pp_trees_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        // Compile WGSL shader modules
        let sky_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sky.wgsl").into()),
        });
        let terrain_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/terrain.wgsl").into()),
        });
        let trees_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("trees.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/trees.wgsl").into()),
        });
        let precip_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("precip.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/precip.wgsl").into()),
        });

        // Sky pipeline
        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pp_sky_pl"),
            bind_group_layouts: &[Some(&sky_bgl)],
            immediate_size: 0,
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_sky_pipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &sky_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        // Terrain pipeline
        let terrain_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pp_terrain_pl"),
            bind_group_layouts: &[Some(&terrain_bgl)],
            immediate_size: 0,
        });
        let terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_terrain_pipeline"),
            layout: Some(&terrain_pl),
            vertex: wgpu::VertexState {
                module: &terrain_mod,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<TerrainVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32x2,
                    }],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &terrain_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        // Trees instanced pipeline
        let trees_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pp_trees_pl"),
            bind_group_layouts: &[Some(&trees_bgl)],
            immediate_size: 0,
        });
        let trees_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_trees_pipeline"),
            layout: Some(&trees_pl),
            vertex: wgpu::VertexState {
                module: &trees_mod,
                entry_point: Some("vs_main"),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<TreeVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 0,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 12,
                                shader_location: 1,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 24,
                                shader_location: 2,
                                format: wgpu::VertexFormat::Float32,
                            },
                            wgpu::VertexAttribute {
                                offset: 28,
                                shader_location: 3,
                                format: wgpu::VertexFormat::Float32,
                            },
                        ],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<TreeInstance>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 4,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 12,
                                shader_location: 5,
                                format: wgpu::VertexFormat::Float32,
                            },
                            wgpu::VertexAttribute {
                                offset: 16,
                                shader_location: 6,
                                format: wgpu::VertexFormat::Float32x4,
                            },
                        ],
                    }),
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &trees_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        // 3D Rain / Snow alpha-blended pipeline
        let precip_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_precip_pipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &precip_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &precip_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        // Static terrain clipmap mesh & conifer mesh
        let (t_verts, t_idx) = build_warped_terrain_mesh(TERRAIN_GRID_N);
        let terrain_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pp_terrain_vb"),
            contents: bytemuck::cast_slice(&t_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let terrain_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pp_terrain_ib"),
            contents: bytemuck::cast_slice(&t_idx),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (c_verts, c_idx) = build_conifer_mesh();
        let tree_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pp_tree_vb"),
            contents: bytemuck::cast_slice(&c_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let tree_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pp_tree_ib"),
            contents: bytemuck::cast_slice(&c_idx),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (color_tex, color_view, depth_tex, depth_view) = create_targets(device, width, height);

        Self {
            uniform_buf,
            _sky_bgl: sky_bgl,
            terrain_bgl,
            trees_bgl,
            sky_bg,
            terrain_bg: None,
            trees_bg: None,
            sky_pipeline,
            terrain_pipeline,
            trees_pipeline,
            precip_pipeline,
            terrain_vb,
            terrain_ib,
            terrain_index_count: t_idx.len() as u32,
            tree_vb,
            tree_ib,
            tree_index_count: c_idx.len() as u32,
            tree_instance_buf: None,
            tree_instance_count: 0,
            sampler_linear,
            sampler_nearest,
            span_m: 28_000.0,
            near_span_m: 5_200.0,
            min_elev_m: 0.0,
            max_elev_m: 3_000.0,
            center_elev_m: 2_000.0,
            has_imagery: 0.0,
            width: width.max(64),
            height: height.max(64),
            color_tex,
            color_view,
            depth_tex,
            depth_view,
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let w = width.max(64);
        let h = height.max(64);
        if w == self.width && h == self.height {
            return false;
        }
        let (ct, cv, dt, dv) = create_targets(device, w, h);
        self.width = w;
        self.height = h;
        self.color_tex = ct;
        self.color_view = cv;
        self.depth_tex = dt;
        self.depth_view = dv;
        true
    }

    /// Uploads DEM heightmap, normal/cavity-AO map, nested satellite atlases, and 3D conifer instances to the GPU.
    pub fn upload_terrain_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &TerrainSceneData,
    ) {
        let res = data.height_res;
        let height_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pp_height_r32f"),
            size: wgpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &height_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&data.heights_m),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(res * 4),
                rows_per_image: Some(res),
            },
            wgpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: 1,
            },
        );
        let height_view = height_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let upload_rgba8 = |label: &str, bytes: &[u8], w: u32, h: u32| -> wgpu::TextureView {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };

        let detail_view = upload_rgba8("pp_detail_rgba", &data.detail_rgba, res, res);
        let near_view = upload_rgba8(
            "pp_near_ortho",
            &data.imagery.near_rgba,
            data.imagery.near_res,
            data.imagery.near_res,
        );
        let wide_view = upload_rgba8(
            "pp_wide_ortho",
            &data.imagery.wide_rgba,
            data.imagery.wide_res,
            data.imagery.wide_res,
        );

        self.terrain_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_terrain_bg"),
            layout: &self.terrain_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&height_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&detail_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&near_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&wide_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_nearest),
                },
            ],
        }));

        self.trees_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_trees_bg"),
            layout: &self.trees_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&height_view),
                },
            ],
        }));

        if !data.trees.is_empty() {
            self.tree_instance_buf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pp_tree_instances"),
                contents: bytemuck::cast_slice(&data.trees),
                usage: wgpu::BufferUsages::VERTEX,
            }));
            self.tree_instance_count = data.trees.len() as u32;
        } else {
            self.tree_instance_buf = None;
            self.tree_instance_count = 0;
        }

        self.span_m = data.span_m as f32;
        self.near_span_m = data.imagery.near_span_m as f32;
        self.min_elev_m = data.min_elev_m;
        self.max_elev_m = data.max_elev_m;
        self.center_elev_m = data.center_elev_m;
        self.has_imagery = if data.imagery.has_live_imagery { 1.0 } else { 0.0 };
    }

    /// Renders one frame into `self.color_tex` + `self.depth_tex`.
    pub fn render_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &SceneCamera,
        params: &FrameParams,
    ) {
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let vp = camera.view_proj(aspect);
        let inv_vp = vp.inverse();
        let eye = camera.eye_position();

        // Convert sun azimuth (CW from North) + elevation into scene (+X=East, +Y=Up, +Z=South=-North)
        let az = params.sun_azimuth_deg.to_radians();
        let el = params.sun_elevation_deg.to_radians();
        let sun_vec = Vec3::new(el.cos() * az.sin(), el.sin(), -el.cos() * az.cos()).normalize();
        let w = &params.weather;

        let uniforms = SceneUniforms {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z, params.time_sec],
            sun_dir: [sun_vec.x, sun_vec.y, sun_vec.z, params.sun_elevation_deg],
            sun_beam_rgb: [
                w.sun_beam_rgb[0],
                w.sun_beam_rgb[1],
                w.sun_beam_rgb[2],
                w.direct_transmittance,
            ],
            terrain_params: [
                self.span_m,
                self.near_span_m,
                self.min_elev_m,
                self.max_elev_m,
            ],
            weather_a: [
                if params.show_precip { w.rain_intensity } else { 0.0 },
                if params.show_precip { w.snow_intensity } else { 0.0 },
                w.snow_line_m,
                w.surface_wetness,
            ],
            weather_b: [
                w.cloud_low,
                w.cloud_mid,
                w.cloud_high,
                w.snow_cover_factor,
            ],
            fog_params: [w.fog_base_m, w.fog_top_m, w.fog_density, w.aod_550],
            wind_storm: [
                w.wind_east_ms,
                w.wind_north_ms,
                w.storm_darkening,
                w.sky_fire_intensity,
            ],
            render_flags: [
                params.surface_style as u32 as f32,
                params.shadow_depth,
                self.has_imagery,
                self.center_elev_m,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pp_frame_encoder"),
        });

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pp_main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.02,
                            g: 0.04,
                            b: 0.08,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // 1. Atmospheric Sky & Clouds
            rpass.set_pipeline(&self.sky_pipeline);
            rpass.set_bind_group(0, &self.sky_bg, &[]);
            rpass.draw(0..3, 0..1);

            // 2. Photorealistic Mountain Terrain
            if let Some(ref t_bg) = self.terrain_bg {
                rpass.set_pipeline(&self.terrain_pipeline);
                rpass.set_bind_group(0, t_bg, &[]);
                rpass.set_vertex_buffer(0, self.terrain_vb.slice(..));
                rpass.set_index_buffer(self.terrain_ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.terrain_index_count, 0, 0..1);
            }

            // 3. GPU-Instanced 3D Conifer Forests
            if params.show_trees && self.tree_instance_count > 0 {
                if let (Some(ref tr_bg), Some(ref inst_buf)) = (&self.trees_bg, &self.tree_instance_buf) {
                    rpass.set_pipeline(&self.trees_pipeline);
                    rpass.set_bind_group(0, tr_bg, &[]);
                    rpass.set_vertex_buffer(0, self.tree_vb.slice(..));
                    rpass.set_vertex_buffer(1, inst_buf.slice(..));
                    rpass.set_index_buffer(self.tree_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.tree_index_count, 0, 0..self.tree_instance_count);
                }
            }

            // 4. 3D Rain Streaks / Falling Snowflakes
            if params.show_precip && (w.rain_intensity > 0.03 || w.snow_intensity > 0.03) {
                rpass.set_pipeline(&self.precip_pipeline);
                rpass.set_bind_group(0, &self.sky_bg, &[]);
                rpass.draw(0..6, 0..PRECIP_PARTICLE_COUNT);
            }
        }

        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Reads back the rendered RGBA8 offscreen target and saves it to a PNG file.
    pub fn save_current_frame_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out_path: &Path,
    ) -> Result<()> {
        let bytes_per_pixel = 4u32;
        let unpadded_row = self.width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = ((unpadded_row + align - 1) / align) * align;
        let buf_size = (padded_row * self.height) as u64;

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pp_png_readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pp_png_copy"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|e| anyhow!("GPU map recv error: {}", e))?
            .map_err(|e| anyhow!("GPU map error: {:?}", e))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("GPU mapped range error: {:?}", e))?;
        let mut pixels = Vec::with_capacity((self.width * self.height * 4) as usize);
        for row in 0..self.height as usize {
            let start = row * padded_row as usize;
            pixels.extend_from_slice(&data[start..start + unpadded_row as usize]);
        }
        drop(data);
        readback.unmap();

        if let Some(parent) = out_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        image::save_buffer(
            out_path,
            &pixels,
            self.width,
            self.height,
            image::ColorType::Rgba8,
        )?;
        Ok(())
    }
}

/// Creates a standalone headless `wgpu` device (Metal on macOS, Vulkan/Lavapipe on Linux, DX12 on Win)
/// and renders a single scene frame directly to a PNG file.
pub fn render_headless_png(
    terrain_data: &TerrainSceneData,
    camera: &SceneCamera,
    params: &FrameParams,
    width: u32,
    height: u32,
    out_path: &Path,
) -> Result<()> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .or_else(|_| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
    })
    .map_err(|e| anyhow!("No wgpu adapter available for headless rendering: {:?}", e))?;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pp_headless_device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults(),
        ..Default::default()
    }))?;

    let mut renderer = PhotoRenderer::new(&device, width, height);
    renderer.upload_terrain_scene(&device, &queue, terrain_data);
    renderer.render_frame(&device, &queue, camera, params);
    renderer.save_current_frame_png(&device, &queue, out_path)
}
