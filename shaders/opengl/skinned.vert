#version 330 core
layout(location=0) in vec3 inPosition;
layout(location=1) in vec3 inNormal;
layout(location=2) in vec2 inUV;
layout(location=3) in vec4 inColor;
layout(location=4) in uvec4 inJoints;
layout(location=5) in vec4 inWeights;
layout(location=6) in vec3 instancePos;
uniform mat4 u_joints[128];
uniform mat4 u_view;
uniform mat4 u_proj;
uniform int u_has_instances;
out vec3 fragNormal; out vec3 fragPos; out vec4 fragColor;
void main(){
  float tw=inWeights.x+inWeights.y+inWeights.z+inWeights.w;
  vec4 pos;
  if(tw>0.001){
    vec4 w=inWeights/tw;
    mat4 skin=u_joints[inJoints.x]*w.x+u_joints[inJoints.y]*w.y+u_joints[inJoints.z]*w.z+u_joints[inJoints.w]*w.w;
    pos=skin*vec4(inPosition,1.0);
  } else pos=vec4(inPosition,1.0);
  vec3 scaled=pos.xyz*100.0;
  if(u_has_instances==1) scaled+=instancePos;
  fragPos=scaled; fragNormal=normalize(inNormal); fragColor=inColor;
  gl_Position=u_proj*u_view*vec4(scaled,1.0);
}
