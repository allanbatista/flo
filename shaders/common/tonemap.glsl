// Display transform after lighting. Ported from Bevy 0.19
// bevy_core_pipeline/src/tonemapping/tonemapping_shared.wgsl so the flo output
// matches whichever Tonemapping the camera selects (default TonyMcMapface).
//
// LUT-based modes (AgX / TonyMcMapface / BlenderFilmic) sample the global
// `dt_lut` sampler3D, which the including scene.frag declares (Vulkan set 0
// binding 3 / OpenGL texture unit 7) before this include. flo binds the LUT
// image matching the active mode; other modes ignore it.

#ifndef TONEMAP_GLSL
#define TONEMAP_GLSL

// Bevy Exposure::BLENDER: ev100 = 9.7 → exposure = exp2(-ev100)/1.2
float bevy_exposure_blender() {
    return exp2(-9.7) / 1.2;
}

// --- ACES fitted (mode 3) ---
vec3 rrt_and_odt_fit(vec3 v) {
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}

vec3 aces_fitted(vec3 color) {
    mat3 aces_input = mat3(
        0.59719, 0.35458, 0.04823,
        0.07600, 0.90834, 0.01566,
        0.02840, 0.13383, 0.83777
    );
    mat3 aces_output = mat3(
         1.60475, -0.53108, -0.07367,
        -0.10208,  1.10813, -0.00605,
        -0.00327, -0.07276,  1.07602
    );
    color = color * aces_input;
    color = rrt_and_odt_fit(color);
    color = color * aces_output;
    return clamp(color, 0.0, 1.0);
}

// --- Reinhard (modes 1, 2) ---
float tm_luminance(vec3 v) { return dot(v, vec3(0.2126, 0.7152, 0.0722)); }

vec3 tm_reinhard(vec3 c) { return c / (1.0 + c); }

vec3 tm_reinhard_luminance(vec3 c) {
    float l_old = tm_luminance(c);
    float l_new = l_old / (1.0 + l_old);
    return c * (l_new / max(l_old, 1e-5));
}

// --- Log2 open-domain → normalized (AgX / Blender inputs) ---
vec3 open_to_log2(vec3 color, float min_ev, float max_ev) {
    float in_midgray = 0.18;
    vec3 c = max(color, vec3(1e-10)) / in_midgray;
    c = clamp(log2(c), vec3(min_ev), vec3(max_ev));
    float total = max_ev - min_ev;
    return (c - min_ev) / total;
}

vec3 apply_agx_log(vec3 image) {
    vec3 p = max(vec3(0.0), image);
    float r = dot(p, vec3(0.84247906, 0.0784336, 0.07922375));
    float g = dot(p, vec3(0.04232824, 0.87846864, 0.07916613));
    float b = dot(p, vec3(0.04237565, 0.0784336, 0.87914297));
    p = vec3(r, g, b);
    p = open_to_log2(p, -10.0, 6.5);
    return clamp(p, vec3(0.0), vec3(1.0));
}

// --- SomewhatBoring (mode 5) ---
float tm_curve(float v) { return 1.0 - exp(-v); }
vec3 tm_curve3(vec3 v) { return vec3(tm_curve(v.r), tm_curve(v.g), tm_curve(v.b)); }

vec3 rgb_to_ycbcr(vec3 col) {
    mat3 m = mat3(
        0.2126, 0.7152, 0.0722,
        -0.1146, -0.3854, 0.5,
        0.5, -0.4542, -0.0458
    );
    return col * m;
}

vec3 somewhat_boring(vec3 col) {
    vec3 ycbcr = rgb_to_ycbcr(col);
    float bt = tm_curve(length(ycbcr.yz) * 2.4);
    float desat = max((bt - 0.7) * 0.8, 0.0);
    desat *= desat;
    vec3 desat_col = mix(col, ycbcr.xxx, desat);
    float tm_luma = tm_curve(ycbcr.x);
    vec3 tm0 = col * max(0.0, tm_luma / max(1e-5, tm_luminance(col)));
    vec3 tm1 = tm_curve3(desat_col);
    vec3 out_col = mix(tm0, tm1, bt * bt);
    return out_col * 0.97;
}

// --- PBR Neutral (mode 8) ---
vec3 pbr_neutral(vec3 color_in) {
    const float start_compression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float min_channel = min(color_in.r, min(color_in.g, color_in.b));
    float offset = (min_channel < 0.08)
        ? min_channel - 6.25 * min_channel * min_channel
        : 0.04;
    vec3 offset_color = color_in - offset;
    float max_channel = max(offset_color.r, max(offset_color.g, offset_color.b));
    if (max_channel < start_compression) {
        return offset_color;
    }
    float d = 1.0 - start_compression;
    float new_max = 1.0 - d * d / (max_channel + d - start_compression);
    vec3 color = offset_color * (new_max / max_channel);
    float g = 1.0 - 1.0 / (desaturation * (max_channel - new_max) + 1.0);
    return mix(color, vec3(new_max), g);
}

// --- 3D LUT sampling (declared `dt_lut` in scene.frag) ---
vec3 sample_lut(vec3 p, float dims) {
    vec3 uv = clamp(p, 0.0, 1.0) * ((dims - 1.0) / dims) + 0.5 / dims;
    return texture(dt_lut, uv).rgb;
}

vec3 tony_mc_mapface(vec3 stimulus, float dims) {
    vec3 uv = (stimulus / (stimulus + 1.0));
    return sample_lut(uv, dims);
}

// Dispatch by mode; `lut_dims` is the bound LUT's dimension (48/32/64).
vec3 tonemap_display(vec3 hdr, int mode, float lut_dims) {
    vec3 c = max(hdr, vec3(0.0));
    if (mode == 0) return clamp(c, 0.0, 1.0);
    if (mode == 1) return tm_reinhard(c);
    if (mode == 2) return tm_reinhard_luminance(c);
    if (mode == 3) return aces_fitted(c);
    if (mode == 4) return sample_lut(apply_agx_log(c), lut_dims);
    if (mode == 5) return somewhat_boring(c);
    if (mode == 6) return tony_mc_mapface(c, lut_dims);
    if (mode == 7) return sample_lut(open_to_log2(c, -11.0, 12.0), lut_dims);
    if (mode == 8) return pbr_neutral(c);
    return tony_mc_mapface(c, lut_dims);
}

#endif
