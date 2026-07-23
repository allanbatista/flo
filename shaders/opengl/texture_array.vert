#version 330 core
layout(location=0) in vec3 inPosition;
layout(location=1) in vec3 inNormal;
layout(location=2) in vec2 inUV;
layout(location=3) in uint inTextureIndex;
uniform mat4 u_view_proj;
out vec3 fragNormal; out vec2 fragUV; flat out uint fragTexIndex;
void main(){
  gl_Position = u_view_proj * vec4(inPosition,1.0);
  fragNormal=inNormal; fragUV=inUV; fragTexIndex=inTextureIndex;
}
