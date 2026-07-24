#version 330 core
layout(location=0) in vec3 inPosition;
layout(location=1) in vec3 inNormal;
layout(location=2) in vec2 inUV;
uniform float u_time;
out vec3 fragNormal; out vec3 fragPos; out vec2 fragUV;
mat4 viewT(){return mat4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0.0,-6.0,-8.0,1);}
mat4 proj(){float ar=16.0/9.0;return mat4(1.0/ar,0,0,0, 0,1,0,0, 0,0,-1,-1, 0,0,-0.2,0);}
void main(){
  fragPos=inPosition; fragNormal=inNormal; fragUV=inUV;
  gl_Position = proj()*viewT()*vec4(inPosition,1.0);
}
