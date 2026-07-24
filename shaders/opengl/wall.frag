#version 330 core
uniform sampler2D u_texture;
uniform int u_has_texture;
in vec3 fragNormal; in vec2 fragUV;
out vec4 outColor;
void main(){
  vec3 base = u_has_texture==1 ? texture(u_texture, fragUV).rgb : vec3(0.45,0.4,0.35);
  float diff=max(dot(normalize(fragNormal),normalize(vec3(0.4,1.0,0.3))),0.0);
  outColor=vec4(base*(0.35+0.65*diff),1.0);
}
