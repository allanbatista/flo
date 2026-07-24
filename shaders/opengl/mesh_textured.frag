#version 330 core

uniform sampler2D u_texture;

in vec3 fragNormal;
in vec3 fragPos;
in vec2 fragUV;

out vec4 outColor;

void main() {
    vec3 lightDir = normalize(vec3(0.5, 1.0, 0.8));
    vec3 normal = normalize(fragNormal);
    vec3 texColor = texture(u_texture, fragUV).rgb;

    float diff = max(dot(normal, lightDir), 0.0);
    vec3 ambient = vec3(0.3) * texColor;
    vec3 diffuse = texColor * diff;

    vec3 viewDir = normalize(-fragPos);
    vec3 reflectDir = reflect(-lightDir, normal);
    float spec = pow(max(dot(viewDir, reflectDir), 0.0), 32.0);
    vec3 specular = vec3(0.3) * spec;

    outColor = vec4(ambient + diffuse + specular, 1.0);
}
