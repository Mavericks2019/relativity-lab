layout(binding=0) uniform sampler2D ui;
out vec4 color;
void main() {
    vec2 uv = gl_FragCoord.xy / viewport;
    color = texture(ui, vec2(uv.x, 1.0 - uv.y));
}
