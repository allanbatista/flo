// Per-frame data shared by scene.vert/scene.frag (Vulkan and OpenGL).
// The including file must `#define FRAME_UBO_LAYOUT` first:
//   Vulkan: layout(set = 0, binding = 0, std140)
//   OpenGL: layout(std140)   (block bound to base 0 in code)

#ifndef SCENE_FRAME_GLSL
#define SCENE_FRAME_GLSL

#define MAX_LIGHTS 16

// type in dir_type.w: 0 = directional, 1 = point, 2 = spot
struct Light {
    vec4 pos_range;    // xyz world position (point/spot), w = 1/range^2
    vec4 dir_type;     // dir: xyz = direction TO light; spot: xyz = axis light->scene; w = type
    vec4 color_shadow; // rgb premultiplied radiance, w = 1 if this light casts the shadow map
    vec4 cone;         // x = cos(outer), y = 1/(cos(inner)-cos(outer)) (spot only)
};

FRAME_UBO_LAYOUT uniform FrameData {
    mat4 view_proj;
    mat4 light_space;         // directional CSM cascade 0 (near)
    mat4 light_space_far;     // directional CSM cascade 1 (far)
    mat4 spot_light_space;    // world -> shadow clip (spot shadow)
    vec4 view_pos;            // xyz camera position, w = active light count
    vec4 ambient_exposure;    // rgb ambient radiance, w = exposure
    vec4 shadow_params;       // x = enabled, y = texel size, z = depth bias, w = normal bias
    vec4 spot_shadow_params;  // same layout, spot map
    vec4 fog_color;           // rgb linear, w = mode (0 off, 1 linear, 2 exp, 3 exp2, 4 atmospheric)
    vec4 fog_params;          // linear: x start, y end · exp/exp2: x density · atmospheric: xyz extinction
    vec4 fog_inscatter;       // atmospheric: xyz inscattering · w = directional light exponent
    vec4 fog_dir_color;       // rgb directional-light inscattering color
    vec4 tonemap;             // x = mode, y = LUT dims (48/32/64)
    vec4 csm;                 // x = cascade split (view dist), y = cascade count
    vec4 point_shadow_pos;    // xyz = point light pos, w = 1/range
    vec4 point_shadow_params; // x = enabled, y = texel, z = depth bias, w = normal bias
    mat4 point_light_space[6];// cube faces +X,-X,+Y,-Y,+Z,-Z
    Light lights[MAX_LIGHTS];
} frame;

// Bevy DistanceFog applied before tonemapping. `viewRay` = normalized
// direction camera → fragment; `dirToLight` = first directional light.
vec3 apply_distance_fog(vec3 color, vec3 worldPos, vec3 viewRay, vec3 dirToLight) {
    float mode = frame.fog_color.w;
    if (mode < 0.5) {
        return color;
    }
    float dist = length(worldPos - frame.view_pos.xyz);
    // Directional inscattering highlight around the light.
    vec3 fogc = frame.fog_color.rgb;
    if (frame.fog_inscatter.w > 0.0) {
        float amount = pow(max(dot(viewRay, dirToLight), 0.0), frame.fog_inscatter.w);
        fogc += frame.fog_dir_color.rgb * amount;
    }
    if (mode > 3.5) {
        // Atmospheric: per-channel extinction/inscattering.
        vec3 t_ext = exp(-dist * frame.fog_params.xyz);
        vec3 t_ins = exp(-dist * frame.fog_inscatter.xyz);
        return color * t_ext + fogc * (vec3(1.0) - t_ins);
    }
    float t = 1.0;
    if (mode < 1.5) {
        t = clamp(
            (frame.fog_params.y - dist) / max(frame.fog_params.y - frame.fog_params.x, 1e-4),
            0.0,
            1.0);
    } else if (mode < 2.5) {
        t = exp(-dist * frame.fog_params.x);
    } else {
        float d = dist * frame.fog_params.x;
        t = exp(-d * d);
    }
    return mix(fogc, color, t);
}

#endif
