//! Core `wgpu` Photorealistic 3D Mountain, Forest, Trail & Weather Renderer (`PhotoRenderer`).
//!
//! Architecture highlights:
//! - **96-Step GPU Compute Shadow Map (`shadow_map.wgsl`)**: Dispatched ONLY when sun angle or
//!   terrain changes -> turns terrain & 35k-tree shadowing into O(1) bilinear texture lookups (~10x FPS!).
//! - **Live 380 km `CorridorRadiativeLut` Upload**: Couples real curved-Earth atmospheric color directly into WGSL.
//! - **3D Ground-Draped Trail Ribbons (`trails.wgsl`)**: Renders real photography trails over terrain.
//! - Shared offscreen RGBA8 + Depth32F target powers both interactive `eframe`/`egui` AND headless PNG QA.

use crate::camera::SceneCamera;
use crate::city::{build_city_landmarks_mesh, LandmarkVertex};
use crate::composition::{build_composition_cone_mesh, CompositionCone};
use crate::mesh::{
    build_conifer_mesh, build_light_ray_field_mesh, build_warped_terrain_mesh, LightRayVertex,
    TerrainVertex, TrailVertex, TreeInstance, TreeVertex,
};
use crate::terrain_data::TerrainSceneData;
use anyhow::{anyhow, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use pp_raycast::CorridorRadiativeLut;
use pp_weather::{TroposphericCorridorSlab, TroposphericLevel, WeatherVisualState};
use std::path::Path;
use wgpu::util::DeviceExt;

pub const PRECIP_PARTICLE_COUNT: u32 = 9_500;
pub const TERRAIN_GRID_N: u32 = 512;
/// Fixed 3:2 full-frame DSLR aspect ratio offscreen target for Live Camera POV Picture-in-Picture.
pub const PIP_WIDTH: u32 = 420;
pub const PIP_HEIGHT: u32 = 280;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceStyle {
    Photoreal = 0,
    Topo = 1,
    Relief = 2,
    LightMap = 3,
}

#[derive(Debug, Clone)]
pub struct FrameParams {
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub time_sec: f32,
    pub surface_style: SurfaceStyle,
    /// Shadow darkness multiplier (`1.22` = crisp deep mountain umbra)
    pub shadow_depth: f32,
    pub show_trees: bool,
    /// Draw 3D city landmarks, bridges (e.g. Golden Gate Bridge) & extruded OSM buildings
    pub show_landmarks: bool,
    pub show_precip: bool,
    pub show_trails: bool,
    /// Draw 3D GPU vector field of light rays, directional arrowheads & shadow-casting boundaries
    pub show_light_rays: bool,
    /// Visual intensity multiplier for the 3D light-ray vector field (`0.2..1.8`, default `1.0`)
    pub light_ray_opacity: f32,
    /// Draw half-res depth-aware 3D volumetric fluid clouds (`pp-atmosphere` -> `clouds.wgsl`)
    pub show_volumetric_clouds: bool,
    /// Optional open-ended 2-point Composition Frustum (nested 20–400mm light cones + GPU ground footprint!)
    pub composition_cone: Option<CompositionCone>,
    /// Physical peak sunset/alpenglow RGB from `SkyDomeFireReport` (drives cloud undersides & peak glow)
    pub sky_fire_rgb: [f32; 3],
    /// Normalized directional sky-fire boost `[0.0 ..= 1.0]` from `SkyDomeFireReport` / Burn Index
    pub alpenglow_fire_boost: f32,
    /// Unit vector pointing toward the Moon in world axes `(+X East, +Y Up, +Z South)`
    pub moon_dir_world: [f32; 3],
    /// Lunar illuminated fraction `[0.0 ..= 1.0]`
    pub moon_illum_frac: f32,
    /// Orthonormal Galactic coordinate basis in world axes `(+X East, +Y Up, +Z South)`
    pub gal_center_world: [f32; 3],
    pub gal_east_world: [f32; 3],
    pub gal_north_world: [f32; 3],
    /// Drape translucent live satellite cloud-top radar (GOES/Meteosat/Himawari-9) over 3D/2D terrain
    pub show_satellite_overlay: bool,
    /// Semi-Lagrangian satellite cloud displacement `(east_m, north_m)` at the active forecast hour
    pub sat_advect_east_m: f32,
    pub sat_advect_north_m: f32,
    /// Active dominant photographic light archetype (`0..=6` in `ARCHETYPE_ORDER`, or `255` = neutral)
    pub dominant_archetype_idx: u8,
    /// Confidence/probability weight `[0.0..=1.0]` for physical spectral archetype color grading
    pub archetype_confidence: f32,
    /// Render 3D Depth-of-Field sharp-zone overlay (`[dof_near_m .. dof_far_m]`) on terrain
    pub show_dof_band: bool,
    pub dof_near_m: f32,
    pub dof_far_m: f32,
    pub dof_focus_m: f32,
    pub weather: WeatherVisualState,
}

impl Default for FrameParams {
    fn default() -> Self {
        Self {
            sun_azimuth_deg: 258.0,
            sun_elevation_deg: 7.5,
            time_sec: 0.0,
            surface_style: SurfaceStyle::Photoreal,
            shadow_depth: 1.24,
            show_trees: true,
            show_landmarks: true,
            show_precip: true,
            show_trails: true,
            show_light_rays: true,
            light_ray_opacity: 1.0,
            show_volumetric_clouds: true,
            composition_cone: None,
            sky_fire_rgb: [1.0, 0.44, 0.20],
            alpenglow_fire_boost: 0.0,
            moon_dir_world: [0.0, -1.0, 0.0],
            moon_illum_frac: 0.0,
            gal_center_world: [0.0, 0.42, 0.9075],
            gal_east_world: [1.0, 0.0, 0.0],
            gal_north_world: [0.0, 0.9075, -0.42],
            show_satellite_overlay: false,
            sat_advect_east_m: 0.0,
            sat_advect_north_m: 0.0,
            dominant_archetype_idx: 255,
            archetype_confidence: 0.0,
            show_dof_band: false,
            dof_near_m: 0.0,
            dof_far_m: 1e7,
            dof_focus_m: 0.0,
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
    ray_params: [f32; 4],
    cloud_params: [f32; 4],
    comp_origin: [f32; 4],
    comp_forward: [f32; 4],
    comp_right: [f32; 4],
    comp_up: [f32; 4],
    comp_focals: [f32; 4],
    sky_fire_color: [f32; 4],
    moon_dir: [f32; 4],
    gal_center: [f32; 4],
    gal_east: [f32; 4],
    gal_north: [f32; 4],
    sat_params: [f32; 4],
    light_grade: [f32; 4],
    dof_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ShadowUniforms {
    sun_dir: [f32; 4],
    terrain_params: [f32; 4],
}

pub struct PhotoRenderer {
    uniform_buf: wgpu::Buffer,
    shadow_uniform_buf: wgpu::Buffer,

    terrain_bgl: wgpu::BindGroupLayout,
    trees_bgl: wgpu::BindGroupLayout,
    shadow_cs_bgl: wgpu::BindGroupLayout,
    cloud_raymarch_bgl: wgpu::BindGroupLayout,
    cloud_comp_bgl: wgpu::BindGroupLayout,
    post_bloom_bgl: wgpu::BindGroupLayout,
    post_blur_bgl: wgpu::BindGroupLayout,
    post_comp_bgl: wgpu::BindGroupLayout,

    sky_bg: wgpu::BindGroup,
    terrain_bg: Option<wgpu::BindGroup>,
    trees_bg: Option<wgpu::BindGroup>,
    shadow_cs_bg: Option<wgpu::BindGroup>,
    cloud_raymarch_bg: wgpu::BindGroup,
    cloud_comp_bg: wgpu::BindGroup,
    pip_cloud_raymarch_bg: wgpu::BindGroup,
    pip_cloud_comp_bg: wgpu::BindGroup,
    post_bloom_bg: wgpu::BindGroup,
    post_blur_h_bg: wgpu::BindGroup,
    post_blur_v_bg: wgpu::BindGroup,
    post_comp_bg: wgpu::BindGroup,
    pip_post_bloom_bg: wgpu::BindGroup,
    pip_post_blur_h_bg: wgpu::BindGroup,
    pip_post_blur_v_bg: wgpu::BindGroup,
    pip_post_comp_bg: wgpu::BindGroup,

    shadow_compute_pipeline: wgpu::ComputePipeline,
    sky_pipeline: wgpu::RenderPipeline,
    terrain_pipeline: wgpu::RenderPipeline,
    trees_pipeline: wgpu::RenderPipeline,
    landmarks_pipeline: wgpu::RenderPipeline,
    trails_pipeline: wgpu::RenderPipeline,
    clouds_raymarch_pipeline: wgpu::RenderPipeline,
    clouds_comp_pipeline: wgpu::RenderPipeline,
    light_rays_pipeline: wgpu::RenderPipeline,
    precip_pipeline: wgpu::RenderPipeline,
    post_bloom_pipeline: wgpu::RenderPipeline,
    post_blur_h_pipeline: wgpu::RenderPipeline,
    post_blur_v_pipeline: wgpu::RenderPipeline,
    post_comp_pipeline: wgpu::RenderPipeline,

    terrain_vb: wgpu::Buffer,
    terrain_ib: wgpu::Buffer,
    terrain_index_count: u32,

    tree_vb: wgpu::Buffer,
    tree_ib: wgpu::Buffer,
    tree_index_count: u32,
    tree_instance_buf: Option<wgpu::Buffer>,
    tree_instance_count: u32,

    landmark_vb: Option<wgpu::Buffer>,
    landmark_vert_count: u32,

    trail_vb: Option<wgpu::Buffer>,
    trail_vert_count: u32,

    comp_cone_vb: Option<wgpu::Buffer>,
    comp_cone_vert_count: u32,

    light_rays_vb: wgpu::Buffer,
    light_rays_vert_count: u32,

    sampler_linear: wgpu::Sampler,
    sampler_repeat: wgpu::Sampler,

    // Retained texture views so LUT/cloud/resize updates can rebuild bind groups cleanly
    height_view: Option<wgpu::TextureView>,
    detail_view: Option<wgpu::TextureView>,
    near_view: Option<wgpu::TextureView>,
    wide_view: Option<wgpu::TextureView>,
    shadow_view: Option<wgpu::TextureView>,
    corridor_lut_view: wgpu::TextureView,
    has_corridor_lut: f32,
    corridor_slab_view: wgpu::TextureView,
    has_corridor_slab: f32,
    corridor_slab_max_dist_km: f32,
    sat_cloud_view: wgpu::TextureView,
    sat_half_span_m: f32,

    cloud_vol_view: wgpu::TextureView,
    detail_noise_3d_view: wgpu::TextureView,
    cloud_domain_m: f32,
    cloud_z_base_m: f32,
    cloud_z_top_m: f32,

    // Shadow map cache state
    height_res: u32,
    last_shadow_sun: Option<(f32, f32)>,
    pub shadow_dispatches: u64,

    // Active terrain metadata
    span_m: f32,
    near_span_m: f32,
    min_elev_m: f32,
    max_elev_m: f32,
    has_imagery: f32,

    // Offscreen render targets (HDR Rgba16Float + LDR Rgba8Unorm + depth + half-res clouds + quarter-res bloom/god-rays)
    pub width: u32,
    pub height: u32,
    hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    color_tex: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    cloud_half_tex: wgpu::Texture,
    cloud_half_view: wgpu::TextureView,
    bloom_a_tex: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    bloom_b_tex: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,

    // Fixed 420x280 (3:2 DSLR) Picture-in-Picture Camera POV offscreen targets (zero-copy egui texture)
    pip_targets: RenderTargets,
}

#[allow(dead_code)]
struct RenderTargets {
    hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    cloud_half_tex: wgpu::Texture,
    cloud_half_view: wgpu::TextureView,
    bloom_a_tex: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    bloom_b_tex: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,
}

fn create_targets(device: &wgpu::Device, width: u32, height: u32) -> RenderTargets {
    let w = width.max(64);
    let h = height.max(64);
    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pp_scene_hdr"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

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
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let cloud_half_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pp_cloud_half_hdr"),
        size: wgpu::Extent3d {
            width: (w / 2).max(32),
            height: (h / 2).max(32),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let cloud_half_view = cloud_half_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let bw = (w / 4).max(16);
    let bh = (h / 4).max(16);
    let bloom_a_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pp_bloom_a_hdr"),
        size: wgpu::Extent3d {
            width: bw,
            height: bh,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let bloom_a_view = bloom_a_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let bloom_b_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pp_bloom_b_hdr"),
        size: wgpu::Extent3d {
            width: bw,
            height: bh,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let bloom_b_view = bloom_b_tex.create_view(&wgpu::TextureViewDescriptor::default());

    RenderTargets {
        hdr_tex,
        hdr_view,
        color_tex,
        color_view,
        depth_tex,
        depth_view,
        cloud_half_tex,
        cloud_half_view,
        bloom_a_tex,
        bloom_a_view,
        bloom_b_tex,
        bloom_b_view,
    }
}

fn create_rgba8_3d_texture_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
    nx: u32,
    ny: u32,
    nz: u32,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: nx,
            height: ny,
            depth_or_array_layers: nz,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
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
            bytes_per_row: Some(nx * 4),
            rows_per_image: Some(ny),
        },
        wgpu::Extent3d {
            width: nx,
            height: ny,
            depth_or_array_layers: nz,
        },
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_rgba8_texture_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
    w: u32,
    h: u32,
) -> wgpu::TextureView {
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
}

impl PhotoRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Self {
        let target_format = wgpu::TextureFormat::Rgba16Float;
        let ldr_format = wgpu::TextureFormat::Rgba8Unorm;

        let init_uniform = SceneUniforms {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0; 4],
            sun_dir: [0.0, 0.5, 0.866, 30.0],
            sun_beam_rgb: [1.0, 0.85, 0.65, 0.85],
            terrain_params: [28_000.0, 4_200.0, 0.0, 3_000.0],
            weather_a: [0.0, 0.0, 3_000.0, 0.0],
            weather_b: [0.1, 0.15, 0.25, 0.2],
            fog_params: [100.0, 400.0, 0.0, 0.08],
            wind_storm: [3.0, 1.0, 0.0, 0.4],
            render_flags: [0.0, 1.24, 1.0, 0.0],
            ray_params: [1.0, 0.0, 0.0, 0.0],
            cloud_params: [2400.0, 5800.0, 0.0, pp_weather::SLAB_MAX_DIST_KM],
            comp_origin: [0.0; 4],
            comp_forward: [0.0, 0.0, -1.0, 0.0],
            comp_right: [1.0, 0.0, 0.0, 0.0],
            comp_up: [0.0, 1.0, 0.0, 0.0],
            comp_focals: [20.0, 35.0, 70.0, 1.0],
            sky_fire_color: [1.0, 0.44, 0.20, 0.0],
            moon_dir: [0.0, -1.0, 0.0, 0.0],
            gal_center: [0.0, 0.42, 0.9075, 0.0],
            gal_east: [1.0, 0.0, 0.0, 0.0],
            gal_north: [0.0, 0.9075, -0.42, 0.0],
            sat_params: [0.0, 0.0, 0.0, 0.0],
            light_grade: [255.0, 0.0, 0.0, 0.0],
            dof_params: [0.0, 1e7, 0.0, 0.0],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pp_scene_uniforms"),
            contents: bytemuck::bytes_of(&init_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let init_shadow_u = ShadowUniforms {
            sun_dir: [0.0, 0.5, 0.866, 30.0],
            terrain_params: [28_000.0, 4_200.0, 0.0, 3_000.0],
        };
        let shadow_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pp_shadow_uniforms"),
            contents: bytemuck::bytes_of(&init_shadow_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pp_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let sampler_repeat = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pp_linear_repeat_3d"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Static 64x64x64 procedural Worley/Perlin 3D cloud detail noise volume (uploaded once!)
        let detail_noise_bytes = pp_atmosphere::generate_detail_noise_volume_64(1337);
        let detail_noise_3d_view = create_rgba8_3d_texture_view(
            device,
            queue,
            "pp_cloud_detail_3d",
            &detail_noise_bytes,
            64,
            64,
            64,
        );
        // 1x1x1 dummy transparent 3D cloud volume until FluidAtmosphere finishes spinning up
        let cloud_vol_view = create_rgba8_3d_texture_view(
            device,
            queue,
            "pp_dummy_cloud_vol_3d",
            &[0, 0, 128, 0],
            1,
            1,
            1,
        );

        // 1x1 dummy corridor LUT until live Tier-1/2 LUT arrives
        let corridor_lut_view = create_rgba8_texture_view(
            device,
            queue,
            "pp_dummy_lut",
            &[255, 220, 180, 255],
            1,
            1,
        );
        // 1x1 dummy tropospheric corridor slab until live or preset slab uploads
        let corridor_slab_view = create_rgba8_texture_view(
            device,
            queue,
            "pp_dummy_corridor_slab",
            &[0, 0, 210, 90],
            1,
            1,
        );
        // 1x1 transparent dummy satellite cloud mask until live GOES/Meteosat/Himawari-9 data uploads
        let sat_cloud_view = create_rgba8_texture_view(
            device,
            queue,
            "pp_dummy_sat_cloud",
            &[0, 0, 0, 0],
            1,
            1,
        );

        // 1. Sky / Trails / Precip bind group layout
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

        // 2. Shadow Compute bind group layout
        let shadow_cs_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pp_shadow_cs_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        // 3. Terrain bind group layout (with O(1) t_shadow + t_corridor_lut + t_corridor_slab!)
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
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        // 4. Trees bind group layout (uniform + O(1) t_shadow + s_linear)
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // Compile WGSL shader modules
        let shadow_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow_map.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shadow_map.wgsl").into()),
        });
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
        let landmarks_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("landmarks.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/landmarks.wgsl").into()),
        });
        let trails_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("trails.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/trails.wgsl").into()),
        });
        let light_rays_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light_rays.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/light_rays.wgsl").into()),
        });
        let precip_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("precip.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/precip.wgsl").into()),
        });

        // Shadow compute pipeline
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pp_shadow_cs_pl"),
            bind_group_layouts: &[Some(&shadow_cs_bgl)],
            immediate_size: 0,
        });
        let shadow_compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pp_shadow_compute"),
            layout: Some(&shadow_pl),
            module: &shadow_mod,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });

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
                            wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                            wgpu::VertexAttribute { offset: 12, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
                            wgpu::VertexAttribute { offset: 24, shader_location: 2, format: wgpu::VertexFormat::Float32 },
                            wgpu::VertexAttribute { offset: 28, shader_location: 3, format: wgpu::VertexFormat::Float32 },
                        ],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<TreeInstance>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute { offset: 0, shader_location: 4, format: wgpu::VertexFormat::Float32x3 },
                            wgpu::VertexAttribute { offset: 12, shader_location: 5, format: wgpu::VertexFormat::Float32 },
                            wgpu::VertexAttribute { offset: 16, shader_location: 6, format: wgpu::VertexFormat::Float32x4 },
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

        let landmarks_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_landmarks_pipeline"),
            layout: Some(&terrain_pl),
            vertex: wgpu::VertexState {
                module: &landmarks_mod,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LandmarkVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                        wgpu::VertexAttribute { offset: 12, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
                        wgpu::VertexAttribute { offset: 24, shader_location: 2, format: wgpu::VertexFormat::Float32x4 },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &landmarks_mod,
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

        let trails_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_trails_pipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &trails_mod,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<TrailVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                        wgpu::VertexAttribute { offset: 12, shader_location: 1, format: wgpu::VertexFormat::Float32x4 },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &trails_mod,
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
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: -2,
                    slope_scale: -1.5,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let light_rays_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let light_rays_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_light_rays_pipeline"),
            layout: Some(&terrain_pl),
            vertex: wgpu::VertexState {
                module: &light_rays_mod,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LightRayVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32 },
                        wgpu::VertexAttribute { offset: 4, shader_location: 1, format: wgpu::VertexFormat::Float32 },
                        wgpu::VertexAttribute { offset: 8, shader_location: 2, format: wgpu::VertexFormat::Float32 },
                        wgpu::VertexAttribute { offset: 12, shader_location: 3, format: wgpu::VertexFormat::Float32x3 },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &light_rays_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(light_rays_blend),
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
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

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

        let lr_verts = build_light_ray_field_mesh();
        let light_rays_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pp_light_rays_vb"),
            contents: bytemuck::cast_slice(&lr_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let light_rays_vert_count = lr_verts.len() as u32;

        let targets = create_targets(device, width, height);
        let pip_targets = create_targets(device, PIP_WIDTH, PIP_HEIGHT);

        // 5. Half-Res Depth-Aware 3D Volumetric Cloud Raymarch & Composite Pipelines
        let cloud_raymarch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pp_cloud_raymarch_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let cloud_comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pp_cloud_comp_bgl"),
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

        let clouds_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/clouds.wgsl").into()),
        });
        let clouds_comp_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds_composite.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/clouds_composite.wgsl").into()),
        });

        let cloud_rm_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pp_cloud_rm_pl"),
            bind_group_layouts: &[Some(&cloud_raymarch_bgl)],
            immediate_size: 0,
        });
        let clouds_raymarch_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_clouds_raymarch_pipeline"),
            layout: Some(&cloud_rm_pl),
            vertex: wgpu::VertexState {
                module: &clouds_mod,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &clouds_mod,
                entry_point: Some("fs_raymarch"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let cloud_comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pp_cloud_comp_pl"),
            bind_group_layouts: &[Some(&cloud_comp_bgl)],
            immediate_size: 0,
        });
        let clouds_comp_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_clouds_comp_pipeline"),
            layout: Some(&cloud_comp_pl),
            vertex: wgpu::VertexState {
                module: &clouds_comp_mod,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &clouds_comp_mod,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let cloud_raymarch_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_cloud_raymarch_bg"),
            layout: &cloud_raymarch_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&cloud_vol_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&detail_noise_3d_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&targets.depth_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&corridor_lut_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&sampler_linear) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&sampler_repeat) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&corridor_slab_view) },
            ],
        });
        let cloud_comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_cloud_comp_bg"),
            layout: &cloud_comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&targets.cloud_half_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler_linear) },
            ],
        });
        let pip_cloud_raymarch_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_pip_cloud_raymarch_bg"),
            layout: &cloud_raymarch_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&cloud_vol_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&detail_noise_3d_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&pip_targets.depth_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&corridor_lut_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&sampler_linear) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&sampler_repeat) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&corridor_slab_view) },
            ],
        });
        let pip_cloud_comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_pip_cloud_comp_bg"),
            layout: &cloud_comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&pip_targets.cloud_half_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler_linear) },
            ],
        });

        // Cinematic HDR Post-Processing Pipelines (Quarter-Res Bloom + God Rays -> Separable Blur -> AgX + FXAA)
        let post_bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pp_post_bloom_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let post_blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pp_post_blur_bgl"),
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

        let post_comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pp_post_comp_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let post_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post_process.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/post_process.wgsl").into()),
        });

        let post_bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pp_post_bloom_pl"),
            bind_group_layouts: &[Some(&post_bloom_bgl)],
            immediate_size: 0,
        });
        let post_bloom_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_post_bloom_pipeline"),
            layout: Some(&post_bloom_pl),
            vertex: wgpu::VertexState {
                module: &post_mod,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_mod,
                entry_point: Some("fs_bloom_godrays"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let post_blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pp_post_blur_pl"),
            bind_group_layouts: &[Some(&post_blur_bgl)],
            immediate_size: 0,
        });
        let post_blur_h_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_post_blur_h_pipeline"),
            layout: Some(&post_blur_pl),
            vertex: wgpu::VertexState {
                module: &post_mod,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_mod,
                entry_point: Some("fs_blur_h"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let post_blur_v_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_post_blur_v_pipeline"),
            layout: Some(&post_blur_pl),
            vertex: wgpu::VertexState {
                module: &post_mod,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_mod,
                entry_point: Some("fs_blur_v"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let post_comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pp_post_comp_pl"),
            bind_group_layouts: &[Some(&post_comp_bgl)],
            immediate_size: 0,
        });
        let post_comp_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pp_post_comp_pipeline"),
            layout: Some(&post_comp_pl),
            vertex: wgpu::VertexState {
                module: &post_mod,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_mod,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: ldr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let mk_post_bgs = |prefix: &str, t: &RenderTargets| {
            let bloom_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{prefix}_post_bloom_bg")),
                layout: &post_bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&t.hdr_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&t.depth_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler_linear) },
                ],
            });
            let blur_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{prefix}_post_blur_h_bg")),
                layout: &post_blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&t.bloom_a_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler_linear) },
                ],
            });
            let blur_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{prefix}_post_blur_v_bg")),
                layout: &post_blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&t.bloom_b_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler_linear) },
                ],
            });
            let comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{prefix}_post_comp_bg")),
                layout: &post_comp_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&t.hdr_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&t.bloom_a_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler_linear) },
                ],
            });
            (bloom_bg, blur_h_bg, blur_v_bg, comp_bg)
        };
        let (post_bloom_bg, post_blur_h_bg, post_blur_v_bg, post_comp_bg) =
            mk_post_bgs("pp_main", &targets);
        let (pip_post_bloom_bg, pip_post_blur_h_bg, pip_post_blur_v_bg, pip_post_comp_bg) =
            mk_post_bgs("pp_pip", &pip_targets);

        Self {
            uniform_buf,
            shadow_uniform_buf,
            terrain_bgl,
            trees_bgl,
            shadow_cs_bgl,
            cloud_raymarch_bgl,
            cloud_comp_bgl,
            post_bloom_bgl,
            post_blur_bgl,
            post_comp_bgl,
            sky_bg,
            terrain_bg: None,
            trees_bg: None,
            shadow_cs_bg: None,
            cloud_raymarch_bg,
            cloud_comp_bg,
            pip_cloud_raymarch_bg,
            pip_cloud_comp_bg,
            post_bloom_bg,
            post_blur_h_bg,
            post_blur_v_bg,
            post_comp_bg,
            pip_post_bloom_bg,
            pip_post_blur_h_bg,
            pip_post_blur_v_bg,
            pip_post_comp_bg,
            shadow_compute_pipeline,
            sky_pipeline,
            terrain_pipeline,
            trees_pipeline,
            landmarks_pipeline,
            trails_pipeline,
            clouds_raymarch_pipeline,
            clouds_comp_pipeline,
            light_rays_pipeline,
            precip_pipeline,
            post_bloom_pipeline,
            post_blur_h_pipeline,
            post_blur_v_pipeline,
            post_comp_pipeline,
            terrain_vb,
            terrain_ib,
            terrain_index_count: t_idx.len() as u32,
            tree_vb,
            tree_ib,
            tree_index_count: c_idx.len() as u32,
            tree_instance_buf: None,
            tree_instance_count: 0,
            landmark_vb: None,
            landmark_vert_count: 0,
            trail_vb: None,
            trail_vert_count: 0,
            comp_cone_vb: None,
            comp_cone_vert_count: 0,
            light_rays_vb,
            light_rays_vert_count,
            sampler_linear,
            sampler_repeat,
            height_view: None,
            detail_view: None,
            near_view: None,
            wide_view: None,
            shadow_view: None,
            corridor_lut_view,
            has_corridor_lut: 0.0,
            corridor_slab_view,
            has_corridor_slab: 0.0,
            corridor_slab_max_dist_km: pp_weather::SLAB_MAX_DIST_KM,
            sat_cloud_view,
            sat_half_span_m: 0.0,
            cloud_vol_view,
            detail_noise_3d_view,
            cloud_domain_m: 0.0,
            cloud_z_base_m: 0.0,
            cloud_z_top_m: 12_200.0,
            height_res: 1024,
            last_shadow_sun: None,
            shadow_dispatches: 0,
            span_m: 28_000.0,
            near_span_m: 4_200.0,
            min_elev_m: 0.0,
            max_elev_m: 3_000.0,
            has_imagery: 0.0,
            width: width.max(64),
            height: height.max(64),
            hdr_tex: targets.hdr_tex,
            hdr_view: targets.hdr_view,
            color_tex: targets.color_tex,
            color_view: targets.color_view,
            depth_tex: targets.depth_tex,
            depth_view: targets.depth_view,
            cloud_half_tex: targets.cloud_half_tex,
            cloud_half_view: targets.cloud_half_view,
            bloom_a_tex: targets.bloom_a_tex,
            bloom_a_view: targets.bloom_a_view,
            bloom_b_tex: targets.bloom_b_tex,
            bloom_b_view: targets.bloom_b_view,
            pip_targets,
        }
    }

    /// Returns the fixed `420 × 280` (3:2) offscreen color texture view for zero-copy `egui` PiP display.
    pub fn pip_color_view(&self) -> &wgpu::TextureView {
        &self.pip_targets.color_view
    }

    fn rebuild_cloud_bind_groups(&mut self, device: &wgpu::Device) {
        self.cloud_raymarch_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_cloud_raymarch_bg"),
            layout: &self.cloud_raymarch_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.cloud_vol_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.detail_noise_3d_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.depth_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.corridor_lut_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sampler_linear) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.sampler_repeat) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.corridor_slab_view) },
            ],
        });
        self.cloud_comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_cloud_comp_bg"),
            layout: &self.cloud_comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.cloud_half_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler_linear) },
            ],
        });
        self.pip_cloud_raymarch_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_pip_cloud_raymarch_bg"),
            layout: &self.cloud_raymarch_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.cloud_vol_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.detail_noise_3d_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.pip_targets.depth_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.corridor_lut_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sampler_linear) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.sampler_repeat) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.corridor_slab_view) },
            ],
        });
        self.pip_cloud_comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_pip_cloud_comp_bg"),
            layout: &self.cloud_comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.pip_targets.cloud_half_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler_linear) },
            ],
        });
    }

    fn rebuild_post_bind_groups(&mut self, device: &wgpu::Device) {
        self.post_bloom_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_main_post_bloom_bg"),
            layout: &self.post_bloom_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.depth_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler_linear) },
            ],
        });
        self.post_blur_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_main_post_blur_h_bg"),
            layout: &self.post_blur_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.bloom_a_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler_linear) },
            ],
        });
        self.post_blur_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_main_post_blur_v_bg"),
            layout: &self.post_blur_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.bloom_b_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler_linear) },
            ],
        });
        self.post_comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_main_post_comp_bg"),
            layout: &self.post_comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.bloom_a_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler_linear) },
            ],
        });
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let w = width.max(64);
        let h = height.max(64);
        if w == self.width && h == self.height {
            return false;
        }
        let targets = create_targets(device, w, h);
        self.width = w;
        self.height = h;
        self.hdr_tex = targets.hdr_tex;
        self.hdr_view = targets.hdr_view;
        self.color_tex = targets.color_tex;
        self.color_view = targets.color_view;
        self.depth_tex = targets.depth_tex;
        self.depth_view = targets.depth_view;
        self.cloud_half_tex = targets.cloud_half_tex;
        self.cloud_half_view = targets.cloud_half_view;
        self.bloom_a_tex = targets.bloom_a_tex;
        self.bloom_a_view = targets.bloom_a_view;
        self.bloom_b_tex = targets.bloom_b_tex;
        self.bloom_b_view = targets.bloom_b_view;
        self.rebuild_cloud_bind_groups(device);
        self.rebuild_post_bind_groups(device);
        true
    }

    /// Uploads a live 3D `pp-atmosphere::FluidAtmosphere` RGBA8 cloud density volume (`64 x 64 x 48`).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_cloud_volume(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rgba: &[u8],
        nx: u32,
        ny: u32,
        nz: u32,
        domain_xy_m: f32,
        z_base_m: f32,
        z_top_m: f32,
    ) {
        if rgba.len() == (nx * ny * nz * 4) as usize {
            self.cloud_vol_view = create_rgba8_3d_texture_view(
                device,
                queue,
                "pp_fluid_cloud_vol_3d",
                rgba,
                nx,
                ny,
                nz,
            );
            self.cloud_domain_m = domain_xy_m;
            self.cloud_z_base_m = z_base_m;
            self.cloud_z_top_m = z_top_m;
            self.rebuild_cloud_bind_groups(device);
            self.rebuild_terrain_bind_group(device);
        }
    }

    fn rebuild_terrain_bind_group(&mut self, device: &wgpu::Device) {
        if let (Some(hv), Some(dv), Some(nv), Some(wv), Some(sv)) = (
            &self.height_view,
            &self.detail_view,
            &self.near_view,
            &self.wide_view,
            &self.shadow_view,
        ) {
            self.terrain_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pp_terrain_bg"),
                layout: &self.terrain_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hv) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(dv) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(nv) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(wv) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sampler_linear) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(sv) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.corridor_lut_view) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.corridor_slab_view) },
                    wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&self.cloud_vol_view) },
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&self.sat_cloud_view) },
                ],
            }));
        }
    }

    /// Uploads a live `CorridorRadiativeLut` (`az_bins x alt_bins` RGBA8) onto the GPU for real-time 380 km alpenglow!
    pub fn upload_corridor_lut(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lut: &CorridorRadiativeLut,
    ) {
        let bytes = &lut.rgba8;
        let expected = lut.az_bins * lut.alt_bins * 4;
        if bytes.len() == expected && lut.az_bins > 0 && lut.alt_bins > 0 {
            self.corridor_lut_view = create_rgba8_texture_view(
                device,
                queue,
                "pp_corridor_lut",
                bytes,
                lut.az_bins as u32,
                lut.alt_bins as u32,
            );
            self.has_corridor_lut = 1.0;
            self.rebuild_terrain_bind_group(device);
            self.rebuild_cloud_bind_groups(device);
        }
    }

    /// Uploads the `64 x 32` `TroposphericCorridorSlab` (`0..140 km` curved-Earth cloud layers +
    /// `1, 2, 5, 10 .. 100 km` radiative beam survival gates) to drive `clouds.wgsl`, `terrain.wgsl`, and `light_rays.wgsl`!
    pub fn upload_corridor_slab(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slab: &TroposphericCorridorSlab,
    ) {
        let expected = slab.dist_bins * slab.alt_bins * 4;
        if slab.rgba8.len() == expected && slab.dist_bins > 0 && slab.alt_bins > 0 {
            self.corridor_slab_view = create_rgba8_texture_view(
                device,
                queue,
                "pp_corridor_slab",
                &slab.rgba8,
                slab.dist_bins as u32,
                slab.alt_bins as u32,
            );
            self.has_corridor_slab = 1.0;
            self.corridor_slab_max_dist_km = slab.max_dist_km;
            self.rebuild_terrain_bind_group(device);
            self.rebuild_cloud_bind_groups(device);
        }
    }

    /// Uploads a live geostationary satellite cloud mask (`dim x dim` RGBA8: `R=low, G=mid, B=high, A=opacity`,
    /// row 0 = North, row dim-1 = South) for real-time 3D cloud-shadow ground spotlights and draped radar overlay!
    pub fn upload_satellite_cloud_mask(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dim: u32,
        half_span_km: f32,
        rgba8: &[u8],
    ) {
        let expected = (dim as usize) * (dim as usize) * 4;
        if dim >= 2 && half_span_km > 10.0 && rgba8.len() == expected {
            self.sat_cloud_view = create_rgba8_texture_view(
                device,
                queue,
                "pp_sat_cloud_mask",
                rgba8,
                dim,
                dim,
            );
            self.sat_half_span_m = half_span_km * 1000.0;
            self.rebuild_terrain_bind_group(device);
        }
    }

    /// Disables live satellite cloud-shadow projection & draped radar overlay (e.g. on location reset).
    pub fn clear_satellite_cloud_mask(&mut self) {
        self.sat_half_span_m = 0.0;
    }

    /// Uploads ground-draped 3D trail ribbon vertices to the GPU.
    pub fn upload_trails(&mut self, device: &wgpu::Device, verts: &[TrailVertex]) {
        if verts.is_empty() {
            self.trail_vb = None;
            self.trail_vert_count = 0;
        } else {
            self.trail_vb = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pp_trail_vb"),
                contents: bytemuck::cast_slice(verts),
                usage: wgpu::BufferUsages::VERTEX,
            }));
            self.trail_vert_count = verts.len() as u32;
        }
    }

    /// Uploads 3D architectural landmarks (Golden Gate Bridge, skyline heroes, extruded OSM buildings).
    pub fn upload_landmarks(&mut self, device: &wgpu::Device, verts: &[LandmarkVertex]) {
        if verts.is_empty() {
            self.landmark_vb = None;
            self.landmark_vert_count = 0;
        } else {
            self.landmark_vb = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pp_landmarks_vb"),
                contents: bytemuck::cast_slice(verts),
                usage: wgpu::BufferUsages::VERTEX,
            }));
            self.landmark_vert_count = verts.len() as u32;
        }
    }

    /// Uploads 3D terrain-clipped nested focal-length composition light cone geometry.
    pub fn upload_composition_cone(&mut self, device: &wgpu::Device, verts: &[TrailVertex]) {
        if verts.is_empty() {
            self.comp_cone_vb = None;
            self.comp_cone_vert_count = 0;
        } else {
            self.comp_cone_vb = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pp_comp_cone_vb"),
                contents: bytemuck::cast_slice(verts),
                usage: wgpu::BufferUsages::VERTEX,
            }));
            self.comp_cone_vert_count = verts.len() as u32;
        }
    }

    /// Uploads DEM heightmap, normal/cavity-AO map, nested satellite atlases, GPU shadow storage texture, and 3D conifers.
    pub fn upload_terrain_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &TerrainSceneData,
    ) {
        let res = data.height_res;
        let height_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pp_height_r32f"),
            size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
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
            wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
        );
        let height_view = height_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Storage + sampled texture for the 96-step compute terrain shadow map!
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pp_shadow_map"),
            size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let detail_view = create_rgba8_texture_view(device, queue, "pp_detail_rgba", &data.detail_rgba, res, res);
        let near_view = create_rgba8_texture_view(device, queue, "pp_near_ortho", &data.imagery.near_rgba, data.imagery.near_res, data.imagery.near_res);
        let wide_view = create_rgba8_texture_view(device, queue, "pp_wide_ortho", &data.imagery.wide_rgba, data.imagery.wide_res, data.imagery.wide_res);

        self.shadow_cs_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_shadow_cs_bg"),
            layout: &self.shadow_cs_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.shadow_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&height_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&shadow_view) },
            ],
        }));

        self.trees_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pp_trees_bg"),
            layout: &self.trees_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler_linear) },
            ],
        }));

        self.height_view = Some(height_view);
        self.detail_view = Some(detail_view);
        self.near_view = Some(near_view);
        self.wide_view = Some(wide_view);
        self.shadow_view = Some(shadow_view);
        self.rebuild_terrain_bind_group(device);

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

        self.height_res = res;
        self.span_m = data.span_m as f32;
        self.near_span_m = data.imagery.near_span_m as f32;
        self.min_elev_m = data.min_elev_m;
        self.max_elev_m = data.max_elev_m;
        self.has_imagery = if data.imagery.has_live_imagery { 1.0 } else { 0.0 };
        self.last_shadow_sun = None; // Force shadow map recompute for new terrain
    }

    /// Renders one frame into `self.color_tex` + `self.depth_tex`.
    /// Dispatches the 96-step compute shadow map ONLY when sun angle or terrain changed!
    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &SceneCamera,
        params: &FrameParams,
    ) {
        self.render_into_target(device, queue, camera, params, false);
    }

    /// Renders a clean photorealistic Camera POV (`420 × 280`, 3:2 DSLR aspect) into `self.pip_targets`
    /// without debug cones, trails, or light-ray overlays, reusing the cached 96-step compute shadow map!
    pub fn render_pip_pov(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pov_camera: &SceneCamera,
        params: &FrameParams,
    ) {
        let mut clean = params.clone();
        clean.composition_cone = None;
        clean.show_trails = false;
        clean.show_light_rays = false;
        self.render_into_target(device, queue, pov_camera, &clean, true);
    }

    fn render_into_target(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &SceneCamera,
        params: &FrameParams,
        is_pip: bool,
    ) {
        let (target_w, target_h) = if is_pip {
            (PIP_WIDTH, PIP_HEIGHT)
        } else {
            (self.width, self.height)
        };
        let aspect = target_w as f32 / target_h.max(1) as f32;
        let vp = camera.view_proj(aspect);
        let inv_vp = vp.inverse();
        let eye = camera.eye_position();

        let az = params.sun_azimuth_deg.to_radians();
        let el = params.sun_elevation_deg.to_radians();
        let sun_vec = Vec3::new(el.cos() * az.sin(), el.sin(), -el.cos() * az.cos()).normalize();
        let w = &params.weather;

        let terrain_params = [
            self.span_m,
            self.near_span_m,
            self.min_elev_m,
            self.max_elev_m,
        ];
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
            terrain_params,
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
                self.has_corridor_lut,
            ],
            ray_params: [
                if params.show_light_rays { params.light_ray_opacity.clamp(0.0, 2.0) } else { 0.0 },
                if params.show_volumetric_clouds { self.cloud_domain_m } else { 0.0 },
                self.cloud_z_base_m,
                self.cloud_z_top_m,
            ],
            cloud_params: [
                w.cloud_base_m,
                w.cloud_top_m,
                if params.show_volumetric_clouds { self.has_corridor_slab } else { 0.0 },
                self.corridor_slab_max_dist_km,
            ],
            comp_origin: params
                .composition_cone
                .map(|c| c.gpu_uniform_pack().0)
                .unwrap_or([0.0; 4]),
            comp_forward: params
                .composition_cone
                .map(|c| c.gpu_uniform_pack().1)
                .unwrap_or([0.0, 0.0, -1.0, 0.0]),
            comp_right: params
                .composition_cone
                .map(|c| c.gpu_uniform_pack().2)
                .unwrap_or([1.0, 0.0, 0.0, 0.0]),
            comp_up: params
                .composition_cone
                .map(|c| c.gpu_uniform_pack().3)
                .unwrap_or([0.0, 1.0, 0.0, 0.0]),
            comp_focals: params
                .composition_cone
                .map(|c| c.gpu_uniform_pack().4)
                .unwrap_or([20.0, 35.0, 70.0, 1.0]),
            sky_fire_color: [
                params.sky_fire_rgb[0],
                params.sky_fire_rgb[1],
                params.sky_fire_rgb[2],
                params.alpenglow_fire_boost.clamp(0.0, 1.0),
            ],
            moon_dir: [
                params.moon_dir_world[0],
                params.moon_dir_world[1],
                params.moon_dir_world[2],
                params.moon_illum_frac.clamp(0.0, 1.0),
            ],
            gal_center: [
                params.gal_center_world[0],
                params.gal_center_world[1],
                params.gal_center_world[2],
                0.0,
            ],
            gal_east: [
                params.gal_east_world[0],
                params.gal_east_world[1],
                params.gal_east_world[2],
                0.0,
            ],
            gal_north: [
                params.gal_north_world[0],
                params.gal_north_world[1],
                params.gal_north_world[2],
                0.0,
            ],
            sat_params: [
                params.sat_advect_east_m,
                params.sat_advect_north_m,
                self.sat_half_span_m,
                if params.show_satellite_overlay && self.sat_half_span_m > 1000.0 {
                    0.56
                } else {
                    0.0
                },
            ],
            light_grade: [
                params.dominant_archetype_idx as f32,
                params.archetype_confidence.clamp(0.0, 1.0),
                if self.sat_half_span_m > 1000.0 { 1.0 } else { 0.0 },
                0.0,
            ],
            dof_params: [
                params.dof_near_m.max(0.1),
                if params.dof_far_m.is_finite() {
                    params.dof_far_m.clamp(0.2, 5.0e6)
                } else {
                    1.0e7
                },
                params.dof_focus_m.max(0.2),
                if params.show_dof_band { 1.0 } else { 0.0 },
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let need_shadow_update = match self.last_shadow_sun {
            Some((prev_az, prev_el)) => {
                (prev_az - params.sun_azimuth_deg).abs() > 0.02
                    || (prev_el - params.sun_elevation_deg).abs() > 0.02
            }
            None => true,
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(if is_pip { "pp_pip_encoder" } else { "pp_frame_encoder" }),
        });

        // 0. Cached 96-step GPU Compute Shadow Map Pass (only runs when sun angle changes!)
        if need_shadow_update {
            if let Some(ref cs_bg) = self.shadow_cs_bg {
                let su = ShadowUniforms {
                    sun_dir: [sun_vec.x, sun_vec.y, sun_vec.z, params.sun_elevation_deg],
                    terrain_params,
                };
                queue.write_buffer(&self.shadow_uniform_buf, 0, bytemuck::bytes_of(&su));
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pp_shadow_compute_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.shadow_compute_pipeline);
                cpass.set_bind_group(0, cs_bg, &[]);
                let wg = self.height_res.div_ceil(16);
                cpass.dispatch_workgroups(wg, wg, 1);
                self.last_shadow_sun = Some((params.sun_azimuth_deg, params.sun_elevation_deg));
                self.shadow_dispatches += 1;
            }
        }

        let (
            hdr_view,
            color_view,
            depth_view,
            cloud_half_view,
            bloom_a_view,
            bloom_b_view,
            cloud_rm_bg,
            cloud_comp_bg,
            post_bloom_bg,
            post_blur_h_bg,
            post_blur_v_bg,
            post_comp_bg,
        ) = if is_pip {
            (
                &self.pip_targets.hdr_view,
                &self.pip_targets.color_view,
                &self.pip_targets.depth_view,
                &self.pip_targets.cloud_half_view,
                &self.pip_targets.bloom_a_view,
                &self.pip_targets.bloom_b_view,
                &self.pip_cloud_raymarch_bg,
                &self.pip_cloud_comp_bg,
                &self.pip_post_bloom_bg,
                &self.pip_post_blur_h_bg,
                &self.pip_post_blur_v_bg,
                &self.pip_post_comp_bg,
            )
        } else {
            (
                &self.hdr_view,
                &self.color_view,
                &self.depth_view,
                &self.cloud_half_view,
                &self.bloom_a_view,
                &self.bloom_b_view,
                &self.cloud_raymarch_bg,
                &self.cloud_comp_bg,
                &self.post_bloom_bg,
                &self.post_blur_h_bg,
                &self.post_blur_v_bg,
                &self.post_comp_bg,
            )
        };

        // Pass 1: Opaque Sky, Terrain, Conifer Forest, 3D City Landmarks & Ground-Draped Trail Ribbons -> HDR Rgba16Float
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if is_pip { "pp_pip_main_pass" } else { "pp_main_pass" }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.005, g: 0.01, b: 0.025, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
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

            // 1. Atmospheric Sky Dome + Infinite Curved-Earth Coastal Ocean (linear HDR)
            rpass.set_pipeline(&self.sky_pipeline);
            rpass.set_bind_group(0, &self.sky_bg, &[]);
            rpass.draw(0..3, 0..1);

            // 2. Photorealistic Mountain Terrain (O(1) shadows + LUT + Corridor Slab + triplanar PBR + GPU composition footprint)
            if let Some(ref t_bg) = self.terrain_bg {
                rpass.set_pipeline(&self.terrain_pipeline);
                rpass.set_bind_group(0, t_bg, &[]);
                rpass.set_vertex_buffer(0, self.terrain_vb.slice(..));
                rpass.set_index_buffer(self.terrain_ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.terrain_index_count, 0, 0..1);
            }

            // 3. GPU-Instanced 3D Conifer Forests (O(1) shadows!)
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

            // 3b. 3D City Features & Architectural Landmarks (Golden Gate Bridge, SF Skyline, extruded OSM buildings!)
            if params.show_landmarks && self.landmark_vert_count > 0 {
                if let (Some(ref t_bg), Some(ref l_vb)) = (&self.terrain_bg, &self.landmark_vb) {
                    rpass.set_pipeline(&self.landmarks_pipeline);
                    rpass.set_bind_group(0, t_bg, &[]);
                    rpass.set_vertex_buffer(0, l_vb.slice(..));
                    rpass.draw(0..self.landmark_vert_count, 0..1);
                }
            }

            // 4. 3D Ground-Draped Photography Trail Ribbons
            if params.show_trails && self.trail_vert_count > 0 {
                if let Some(ref tr_vb) = self.trail_vb {
                    rpass.set_pipeline(&self.trails_pipeline);
                    rpass.set_bind_group(0, &self.sky_bg, &[]);
                    rpass.set_vertex_buffer(0, tr_vb.slice(..));
                    rpass.draw(0..self.trail_vert_count, 0..1);
                }
            }
        }

        // Pass 2: Half-Resolution Depth-Aware Two-Scale Curved-Earth 3D Tropospheric Cloud Raymarch -> Rgba16Float
        let render_clouds =
            params.show_volumetric_clouds && (self.cloud_domain_m > 500.0 || self.has_corridor_slab > 0.5);
        if render_clouds {
            let mut cpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if is_pip { "pp_pip_clouds_half_pass" } else { "pp_clouds_half_pass" }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: cloud_half_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            cpass.set_pipeline(&self.clouds_raymarch_pipeline);
            cpass.set_bind_group(0, cloud_rm_bg, &[]);
            cpass.draw(0..3, 0..1);
        }

        // Pass 3: Atmospheric & Composition Overlays -> HDR Rgba16Float
        let render_rays =
            params.show_light_rays && params.light_ray_opacity > 0.01 && self.light_rays_vert_count > 0;
        let render_comp_cone = params.composition_cone.is_some() && self.comp_cone_vert_count > 0;
        let render_precip =
            params.show_precip && (w.rain_intensity > 0.03 || w.snow_intensity > 0.03);
        if render_clouds || render_rays || render_comp_cone || render_precip {
            let mut opass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if is_pip { "pp_pip_overlay_pass" } else { "pp_overlay_pass" }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // 5. Bilinear Half-Res 3D Volumetric Cloud Composite
            if render_clouds {
                opass.set_pipeline(&self.clouds_comp_pipeline);
                opass.set_bind_group(0, cloud_comp_bg, &[]);
                opass.draw(0..3, 0..1);
            }

            // 6. 3D Light-Ray Vector Field & Shadow-Boundary Grazing Curtains (100% GPU!)
            if render_rays {
                if let Some(ref t_bg) = self.terrain_bg {
                    opass.set_pipeline(&self.light_rays_pipeline);
                    opass.set_bind_group(0, t_bg, &[]);
                    opass.set_vertex_buffer(0, self.light_rays_vb.slice(..));
                    opass.draw(0..self.light_rays_vert_count, 0..1);
                }
            }

            // 6b. Open-Ended 3D Terrain-Clipped Nested Focal-Length Composition Light Cones!
            if render_comp_cone {
                if let Some(ref cc_vb) = self.comp_cone_vb {
                    opass.set_pipeline(&self.trails_pipeline);
                    opass.set_bind_group(0, &self.sky_bg, &[]);
                    opass.set_vertex_buffer(0, cc_vb.slice(..));
                    opass.draw(0..self.comp_cone_vert_count, 0..1);
                }
            }

            // 7. 3D Rain Streaks / Falling Snowflakes
            if render_precip {
                opass.set_pipeline(&self.precip_pipeline);
                opass.set_bind_group(0, &self.sky_bg, &[]);
                opass.draw(0..6, 0..PRECIP_PARTICLE_COUNT);
            }
        }

        // Pass 4a: Quarter-Res HDR Bright-Pass + Screen-Space Crepuscular God Rays -> bloom_a_view
        {
            let mut bpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if is_pip { "pp_pip_post_bloom" } else { "pp_post_bloom" }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: bloom_a_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            bpass.set_pipeline(&self.post_bloom_pipeline);
            bpass.set_bind_group(0, post_bloom_bg, &[]);
            bpass.draw(0..3, 0..1);
        }

        // Pass 4b: Quarter-Res Horizontal Gaussian Blur (bloom_a -> bloom_b)
        {
            let mut hpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if is_pip { "pp_pip_post_blur_h" } else { "pp_post_blur_h" }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: bloom_b_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            hpass.set_pipeline(&self.post_blur_h_pipeline);
            hpass.set_bind_group(0, post_blur_h_bg, &[]);
            hpass.draw(0..3, 0..1);
        }

        // Pass 4c: Quarter-Res Vertical Gaussian Blur (bloom_b -> bloom_a)
        {
            let mut vpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if is_pip { "pp_pip_post_blur_v" } else { "pp_post_blur_v" }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: bloom_a_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            vpass.set_pipeline(&self.post_blur_v_pipeline);
            vpass.set_bind_group(0, post_blur_v_bg, &[]);
            vpass.draw(0..3, 0..1);
        }

        // Pass 5: Full-Res HDR Bloom + God-Ray Composite + AgX Filmic Tonemap + Single-Pass FXAA -> color_view (Rgba8Unorm)
        {
            let mut fpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if is_pip { "pp_pip_post_composite" } else { "pp_post_composite" }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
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
            fpass.set_pipeline(&self.post_comp_pipeline);
            fpass.set_bind_group(0, post_comp_bg, &[]);
            fpass.draw(0..3, 0..1);
        }

        queue.submit(std::iter::once(encoder.finish()));
    }

    pub fn save_current_frame_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out_path: &Path,
    ) -> Result<()> {
        Self::save_texture_png(&self.color_tex, self.width, self.height, device, queue, out_path)
    }

    pub fn save_pip_frame_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out_path: &Path,
    ) -> Result<()> {
        Self::save_texture_png(
            &self.pip_targets.color_tex,
            PIP_WIDTH,
            PIP_HEIGHT,
            device,
            queue,
            out_path,
        )
    }

    fn save_texture_png(
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out_path: &Path,
    ) -> Result<()> {
        let bytes_per_pixel = 4u32;
        let unpadded_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;
        let buf_size = (padded_row * height) as u64;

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
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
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
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height as usize {
            let start = row * padded_row as usize;
            pixels.extend_from_slice(&data[start..start + unpadded_row as usize]);
        }
        drop(data);
        readback.unmap();

        if let Some(parent) = out_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        image::save_buffer(out_path, &pixels, width, height, image::ColorType::Rgba8)?;
        Ok(())
    }
}

/// Initializes and spins up a terrain-aware 3D `pp_atmosphere::FluidAtmosphere` (`64×64×48`)
/// matched to the active mountain DEM, live `WeatherVisualState`, and optional 8-level
/// tropospheric pressure sounding (`925..250 hPa`).
pub fn build_fluid_cloud_volume(
    terrain_data: &TerrainSceneData,
    weather: &WeatherVisualState,
    sun_az_deg: f32,
    sun_el_deg: f32,
) -> (pp_atmosphere::FluidAtmosphere, pp_atmosphere::AtmosphereTelemetry) {
    build_fluid_cloud_volume_with_sounding(terrain_data, weather, &[], sun_az_deg, sun_el_deg)
}

pub fn build_fluid_cloud_volume_with_sounding(
    terrain_data: &TerrainSceneData,
    weather: &WeatherVisualState,
    sounding: &[TroposphericLevel],
    sun_az_deg: f32,
    sun_el_deg: f32,
) -> (pp_atmosphere::FluidAtmosphere, pp_atmosphere::AtmosphereTelemetry) {
    let z_base_m = (terrain_data.min_elev_m - 120.0).max(0.0);
    let z_top_m = (terrain_data.max_elev_m + 9_400.0).max(pp_atmosphere::DEFAULT_Z_TOP_M);
    // Match 3D fluid core cleanly to the mountain patch span so clouds never cut off mid-valley!
    let domain_xy_m = (terrain_data.span_m as f32).clamp(24_000.0, 38_000.0);

    let precip = weather.rain_intensity.max(weather.snow_intensity);
    let has_fog = weather.fog_density > 0.12;
    let low_pct = (weather.cloud_low * 100.0
        + if has_fog { weather.fog_density * 55.0 } else { 0.0 }
        + precip * 30.0)
        .clamp(0.0, 100.0);
    let mid_pct = (weather.cloud_mid * 100.0 + precip * 25.0).clamp(0.0, 100.0);
    let high_pct = (weather.cloud_high * 100.0).clamp(0.0, 100.0);

    let surface_temp_c = ((weather.snow_line_m - z_base_m) * 0.0065).clamp(-8.0, 26.0);
    let surface_rh_pct = (44.0
        + weather.cloud_low * 36.0
        + weather.fog_density * 30.0
        + weather.rain_intensity * 26.0
        + weather.snow_intensity * 28.0)
        .clamp(28.0, 98.0);

    let inversion_base_m = if has_fog {
        weather.fog_top_m.max(z_base_m + 180.0)
    } else if precip > 0.15 {
        weather.cloud_base_m.max(z_base_m + 220.0)
    } else {
        (z_base_m + 650.0).min(terrain_data.max_elev_m + 300.0)
    };
    let inversion_strength_k = if has_fog { 7.5 } else { 2.2 };

    let wu = weather.wind_east_ms.clamp(-25.0, 25.0);
    let wv = weather.wind_north_ms.clamp(-25.0, 25.0);
    let wind_at_hpa = |target_hpa: u16, fallback: (f32, f32)| -> (f32, f32) {
        sounding
            .iter()
            .find(|l| l.pressure_hpa == target_hpa)
            .map(|l| (l.wind_east_ms.clamp(-55.0, 55.0), l.wind_north_ms.clamp(-55.0, 55.0)))
            .unwrap_or(fallback)
    };
    let (w850_u, w850_v) = wind_at_hpa(850, (wu * 1.45 + 2.0, wv * 1.35));
    let (w500_u, w500_v) = wind_at_hpa(500, (wu * 2.4 + 6.5, wv * 1.8 + 1.5));
    let (w250_u, w250_v) = wind_at_hpa(250, (wu * 3.4 + 14.0, wv * 2.2 + 4.0));

    let params = pp_atmosphere::AtmosphericParams {
        z_base_m,
        z_top_m,
        domain_xy_m,
        surface_temp_c,
        surface_rh_pct,
        low_cloud_pct: low_pct,
        mid_cloud_pct: mid_pct,
        high_cloud_pct: high_pct,
        inversion_base_m,
        inversion_thickness_m: if has_fog { 190.0 } else { 320.0 },
        inversion_strength_k,
        wind_sfc_u: wu,
        wind_sfc_v: wv,
        wind_850_u: w850_u,
        wind_850_v: w850_v,
        wind_500_u: w500_u,
        wind_500_v: w500_v,
        wind_250_u: w250_u,
        wind_250_v: w250_v,
        convective_cape: if weather.storm_darkening > 0.2 { 780.0 } else { 220.0 },
        orographic_wave_gain: 1.15,
        vorticity_confinement: 1.1,
        cirrus_ice_boost: (0.75 + weather.cloud_high * 0.95).clamp(0.5, 1.8),
        precip_intensity: precip,
        snow_intensity: weather.snow_intensity,
        cloud_base_m: weather.cloud_base_m,
        solar_elevation_deg: sun_el_deg,
        solar_azimuth_deg: sun_az_deg,
        seed: ((terrain_data.origin_lat.abs() * 1000.0) as u32)
            .wrapping_mul(31)
            .wrapping_add((terrain_data.origin_lon.abs() * 1000.0) as u32),
    };

    let mut solver = pp_atmosphere::FluidAtmosphere::new(params);
    let n = terrain_data.height_res as usize;
    let span = terrain_data.span_m as f32;
    solver.set_terrain_from_dem_patch(&terrain_data.heights_m, n, n, span, span);
    solver.initialize_fields_and_spinup(6);
    solver.pack_rgba_volume();
    let telemetry = solver.compute_telemetry();
    (solver, telemetry)
}

/// Renders a single scene frame (with optional trail ribbons, CorridorRadiativeLut, & 3D Volumetric Clouds) directly to PNG.
#[allow(clippy::too_many_arguments)]
pub fn render_headless_png(
    terrain_data: &TerrainSceneData,
    camera: &SceneCamera,
    params: &FrameParams,
    trails: &[TrailVertex],
    corridor_lut: Option<&CorridorRadiativeLut>,
    width: u32,
    height: u32,
    out_path: &Path,
) -> Result<()> {
    render_headless_scene_and_pip(
        terrain_data,
        camera,
        params,
        trails,
        corridor_lut,
        width,
        height,
        out_path,
        None,
    )
}

/// Renders the main scene frame AND (when `pip` is `Some((pov_cam, pip_path))`) also renders the
/// `420 × 280` 3:2 Camera POV Picture-in-Picture reusing the exact same cached compute shadow map!
#[allow(clippy::too_many_arguments)]
pub fn render_headless_scene_and_pip(
    terrain_data: &TerrainSceneData,
    camera: &SceneCamera,
    params: &FrameParams,
    trails: &[TrailVertex],
    corridor_lut: Option<&CorridorRadiativeLut>,
    width: u32,
    height: u32,
    out_path: &Path,
    pip: Option<(&SceneCamera, &Path)>,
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

    let mut renderer = PhotoRenderer::new(&device, &queue, width, height);
    renderer.upload_terrain_scene(&device, &queue, terrain_data);
    if params.show_landmarks {
        let landmark_verts = build_city_landmarks_mesh(terrain_data, &[]);
        if !landmark_verts.is_empty() {
            renderer.upload_landmarks(&device, &landmark_verts);
        }
    }
    if let Some(ref cone) = params.composition_cone {
        let cone_verts = build_composition_cone_mesh(cone, terrain_data);
        renderer.upload_composition_cone(&device, &cone_verts);
    }
    if !trails.is_empty() {
        renderer.upload_trails(&device, trails);
    }
    if let Some(lut) = corridor_lut {
        renderer.upload_corridor_lut(&device, &queue, lut);
    }
    if params.show_volumetric_clouds {
        let slab = TroposphericCorridorSlab::from_visual_state(
            &params.weather,
            terrain_data.center_elev_m,
            params.sun_elevation_deg,
        );
        renderer.upload_corridor_slab(&device, &queue, &slab);
        let (solver, _) = build_fluid_cloud_volume(
            terrain_data,
            &params.weather,
            params.sun_azimuth_deg,
            params.sun_elevation_deg,
        );
        renderer.upload_cloud_volume(
            &device,
            &queue,
            &solver.rgba_volume,
            pp_atmosphere::GRID_NX as u32,
            pp_atmosphere::GRID_NY as u32,
            pp_atmosphere::GRID_NZ as u32,
            solver.params.domain_xy_m,
            solver.params.z_base_m,
            solver.params.z_top_m,
        );
    }
    renderer.render_frame(&device, &queue, camera, params);
    renderer.save_current_frame_png(&device, &queue, out_path)?;
    if let Some((pov_cam, pip_path)) = pip {
        let shadows_before = renderer.shadow_dispatches;
        renderer.render_pip_pov(&device, &queue, pov_cam, params);
        debug_assert_eq!(
            renderer.shadow_dispatches, shadows_before,
            "PiP POV pass must reuse cached compute shadow map without extra dispatch"
        );
        renderer.save_pip_frame_png(&device, &queue, pip_path)?;
    }
    Ok(())
}
