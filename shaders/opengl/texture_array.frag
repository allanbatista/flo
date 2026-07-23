#version 330 core
uniform sampler2DArray u_texture;
in vec3 fragNormal; in vec2 fragUV; flat in uint fragTexIndex;
out vec4 outColor;
void main(){
  vec4 tex=texture(u_texture, vec3(fragUV, float(fragTexIndex)));
  float diff=max(dot(normalize(fragNormal),normalize(vec3(0.5,1.0,0.8))),0.0);
  vec3 col=tex.rgb*(0.3+0.7*diff);
  outColor=vec4(col,tex.a);
}
