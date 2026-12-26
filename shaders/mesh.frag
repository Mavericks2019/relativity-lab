in vec3 material;
flat in int id;
layout(location=0) out vec4 hit;
layout(location=1) out float face;
void main() {
    hit = vec4(material, 1.0 / gl_FragCoord.w);
    face = float(id);
}
