// Bilinear Half-Resolution Volumetric Cloud Composite Shader (`clouds_composite.wgsl`)

@group(0) @binding(0) var t_cloud_half: texture_2d<f32>;
@group(0) @binding(1) var s_linear: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.clip_pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(t_cloud_half, s_linear, in.uv);
    if (c.a < 0.004) {
        discard;
    }
    // Unpremultiply after bilinear filter -> exact alpha-weighted interpolation with ZERO dark fringe!
    return vec4<f32>(c.rgb / max(c.a, 0.004), c.a);
}
