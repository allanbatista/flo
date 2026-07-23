#version 450

layout(binding = 0) uniform sampler2D baseMap;
layout(binding = 1) uniform sampler2D mrMap; // G=roughness, B=metallic (glTF)

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;
layout(location = 3) in vec4 fragAlbedo;
layout(location = 4) in vec4 fragLight;
layout(location = 5) in vec3 fragViewPos;
layout(location = 6) in vec3 fragAmbient;
layout(location = 7) in vec4 fragMat;

layout(location = 0) out vec4 outColor;

vec3 shade(vec3 albedo, vec3 N, vec3 L, vec3 V, float strength, vec3 ambient,
           float roughness, float metallic, float unlit) {
    if (unlit > 0.5) {
        return albedo;
    }
    N = normalize(N);
    L = normalize(L);
    V = normalize(V);
    float ndl = max(dot(N, L), 0.0) * strength;
    vec3 diffuse = albedo * (1.0 - metallic) * ndl;

    vec3 H = normalize(L + V);
    float rough = clamp(roughness, 0.04, 1.0);
    float shininess = mix(256.0, 4.0, rough * rough);
    float spec = pow(max(dot(N, H), 0.0), shininess) * strength;
    spec *= (1.0 - rough * 0.85);
    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    float fre = pow(1.0 - max(dot(N, V), 0.0), 5.0);
    vec3 F = f0 + (1.0 - f0) * fre;
    vec3 specular = F * spec;

    return ambient * albedo + diffuse + specular;
}

void main() {
    vec4 base = texture(baseMap, fragUV) * fragAlbedo;
    float roughness = fragMat.x;
    float metallic = fragMat.y;
    if (fragMat.w > 0.5) {
        vec3 mr = texture(mrMap, fragUV).rgb;
        // glTF: roughness = G, metallic = B; factors multiply
        roughness = clamp(mr.g * fragMat.x, 0.04, 1.0);
        metallic = clamp(mr.b * fragMat.y, 0.0, 1.0);
    }
    // When factors default to 1.0 with MR map, use map as-is (glTF multiplies factor*tex).
    // StandardMaterial already stores factors; we pass material.perceptual_roughness and metallic.

    vec3 color = shade(
        base.rgb,
        fragNormal,
        fragLight.xyz,
        fragViewPos - fragPos,
        fragLight.w,
        fragAmbient,
        roughness,
        metallic,
        fragMat.z
    );
    outColor = vec4(color, base.a);
}
