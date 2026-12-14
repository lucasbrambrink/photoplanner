//! Photorealistic Pure-Rust `wgpu` 3D Mountain Terrain, Conifer Forest, Trail Ribbons,
//! GPU Compute Shadows, Sky, and Rain/Snow Precipitation Engine (`pp-render`).

pub mod camera;
pub mod canopy;
pub mod city;
pub mod composition;
pub mod imagery;
pub mod mesh;
pub mod renderer;
pub mod terrain_data;
pub mod tiles;

pub use camera::{
    compute_depth_of_field, AspectCrop, CameraMode, CompositionGuide, DepthOfFieldReport,
    SceneCamera, SensorFormat,
};
pub use canopy::{
    evaluate_canopy_horizon_for_scene, CanopyHorizonReport, CanopyStatus, ParkCanopyPack,
};
pub use city::{
    build_city_landmarks_mesh, fetch_osm_buildings_cached, LandmarkVertex, OsmBuildingFootprint,
};
pub use composition::{
    build_composition_cone_mesh, build_composition_mini_3d, CompositionCone, CompositionMini3D,
    CompositionTelemetry, LensTrioPreset, Mini3DCell, Mini3DCone, NESTED_CONE_COLORS_RGB,
};
pub use imagery::{default_imagery_cache_dir, fetch_nested_imagery, NestedImageryAtlases};
pub use mesh::{
    build_conifer_mesh, build_warped_terrain_mesh, TerrainVertex, TrailVertex, TreeInstance,
    TreeVertex,
};
pub use renderer::{
    build_fluid_cloud_volume, build_fluid_cloud_volume_with_sounding, render_headless_png,
    render_headless_scene_and_pip, FrameParams, PhotoRenderer, SurfaceStyle, PIP_HEIGHT, PIP_WIDTH,
};
pub use terrain_data::{
    build_streamed_terrain_scene_data, build_terrain_scene_data, default_3dep_cache_dir,
    default_srtm_cache_dir, open_terrain_for_location, terrain_disk_visibility, ColoredTrailInput,
    FastLosProfile, LightScriptMoment, SubjectFaceLight, SubjectLightScript, TerrainHit,
    TerrainLightCutoff, TerrainSceneData, TerrainVantageCandidate, DEFAULT_TERRAIN_SPAN_M,
    HEIGHTMAP_RES,
};
pub use tiles::{
    default_tiles_cache_dir, download_offline_region_pack, list_offline_region_packs,
    offline_packs_dir, update_offline_pack_manifest, OfflineRegionPackManifest,
    TerrariumElevationSurface, TilePyramidCache, TileSourceConfig,
};
