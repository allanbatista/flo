// Display transform after lighting.
// Shared by Flo Vulkan + OpenGL. Aligns with Bevy Tonemapping::AcesFitted
// (examples set AcesFitted on Camera3d via FloPlugin so Bevy path matches).

#ifndef TONEMAP_GLSL
#define TONEMAP_GLSL

// Bevy Exposure::BLENDER: ev100 = 9.7 → exposure = exp2(-ev100)/1.2
float bevy_exposure_blender() {
    return exp2(-9.7) / 1.2;
}

// ACES fitted (Stephen Hill / Bevy AcesFitted / BakingLab).
// GLSL mat3 is column-major. Bevy WGSL builds the same columns and does
// `color * mat` (row-vector). Literature is M * color with these as rows —
// so either transpose the ctor for M*v, or use v*M with columns = rows.
vec3 rrt_and_odt_fit(vec3 v) {
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}

vec3 aces_fitted(vec3 color) {
    // Columns = literature rows (matches Bevy mat3x3(vec3(...), ...)).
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
    // Bevy: fitted_color *= mat  →  color * mat in GLSL
    color = color * aces_input;
    color = rrt_and_odt_fit(color);
    color = color * aces_output;
    return clamp(color, 0.0, 1.0);
}

// Output is linear display-referred; sRGB encode is done by the surface
// (Vulkan B8G8R8A8_SRGB / OpenGL GL_FRAMEBUFFER_SRGB).
vec3 tonemap_display(vec3 hdr) {
    return aces_fitted(hdr);
}

vec3 apply_exposure_tonemap(vec3 hdr) {
    return tonemap_display(hdr * bevy_exposure_blender());
}

#endif
