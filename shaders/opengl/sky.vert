#version 330 core
out vec2 fragTexCoord;
out vec3 fragRayDir;
void main() {
    vec2 positions[3] = vec2[](vec2(-1.0,-1.0), vec2(3.0,-1.0), vec2(-1.0,3.0));
    vec2 pos = positions[gl_VertexID];
    gl_Position = vec4(pos, 0.999, 1.0);
    fragTexCoord = pos * 0.5 + 0.5;
    fragRayDir = normalize(vec3(pos.x, -pos.y, -2.0));
}
