layout(binding=0) uniform sampler2D ui;
uniform vec2 origin;
out vec4 color;
void main() {
    vec2 uv = (gl_FragCoord.xy - origin) / viewport;
    color = texture(ui, vec2(uv.x, 1.0 - uv.y));
}
