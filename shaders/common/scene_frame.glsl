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
    mat4 light_space;         // world -> shadow clip (directional shadow)
    mat4 spot_light_space;    // world -> shadow clip (spot shadow)
    vec4 view_pos;            // xyz camera position, w = active light count
    vec4 ambient_exposure;    // rgb ambient radiance, w = exposure
    vec4 shadow_params;       // x = enabled, y = texel size, z = depth bias, w = normal bias
    vec4 spot_shadow_params;  // same layout, spot map
    Light lights[MAX_LIGHTS];
} frame;

#endif
