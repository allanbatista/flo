#version 330 core

in vec3 fragNormal;
in vec3 fragPos;

out vec4 outColor;

void main() {
    vec3 lightDir = normalize(vec3(0.5, -1.0, -0.3));
    float diff = max(dot(normalize(fragNormal), -lightDir), 0.0);
    vec3 ambient = vec3(0.5, 0.5, 0.5) * 0.3;
    vec3 diffuse = vec3(0.5, 0.5, 0.5) * diff;
    outColor = vec4(ambient + diffuse, 1.0);
}
