// Visualization only. Geometry passes never sample a color or apply lighting.
layout(binding=0) uniform sampler2D rasterData;
layout(binding=1) uniform sampler2D rasterFace;
layout(binding=2) uniform sampler2D referenceData;
layout(binding=3) uniform sampler2D referenceFace;
uniform int panel, scene;
uniform bool grid;
uniform vec4 rect;
out vec4 color;

float lines(vec2 p) {
    vec2 dist = abs(fract(p - 0.5) - 0.5);
    vec2 thickness = min(vec2(0.18), max(vec2(0.0001), fwidth(p)));
    vec2 edge = smoothstep(vec2(0.008), 0.015 + thickness * 0.7, dist);
    return 1.0 - min(edge.x, edge.y);
}

vec3 surface(vec3 q, int id, float depth) {
    if (scene == 1) {
        // Invert the cube's fixed tilt to draw a grid in material coordinates.
        vec3 p = q;
        p.yz = mat2(0.96592583, 0.25881905, -0.25881905, 0.96592583) * q.yz;
        int side = (id - 1) / 2;
        vec2 uv = side == 0 || side == 5 ? p.xy : side == 1 || side == 3 ? p.zy : p.xz;
        vec3 base = side == 0 || side == 5 ? vec3(0.20, 0.74, 0.80)
                  : side == 1 || side == 3 ? vec3(0.19, 0.39, 0.78)
                  : vec3(1.00, 0.67, 0.29);
        vec2 tiles = (uv / 2.1 + 0.5) * 8.0;
        float check = mod(floor(tiles.x) + floor(tiles.y), 2.0);
        float border = smoothstep(1.026, 1.040, max(abs(uv.x), abs(uv.y)));
        vec3 paint = base * (grid ? mix(0.88, 1.0, check) : 1.0);
        if (grid) paint = mix(paint, vec3(0.025, 0.09, 0.17), 0.63*lines(tiles));
        return mix(paint, vec3(0.89, 0.97, 1.0), 0.86 * border);
    }
    if (scene == 2) {
        vec3 paint = mix(vec3(0.10, 0.61, 0.74), vec3(0.55, 0.96, 0.78),
                         clamp(q.y / 3.1 + 0.5, 0.0, 1.0));
        return grid ? mix(paint, vec3(0.06, 0.14, 0.24), 0.6 * lines(q.xy*3.0)) : paint;
    }
    // The facing tint only emphasizes facets. No cast shadows or Doppler color.
    vec3 N = normalize(cross(dFdx(q), dFdy(q)));
    vec3 base = mix(vec3(0.24, 0.44, 0.96), vec3(0.20, 0.95, 0.81),
                    clamp(0.48 + 0.30*q.x + 0.23*q.y, 0.0, 1.0));
    base *= (0.52 + 0.48*abs(dot(N, normalize(vec3(0.38, -0.52, 0.81))))) *
            clamp(1.10 - 0.18 * (depth - 3.6), 0.60, 1.12);
    if (grid) {
        vec2 uv = abs(N.z) > 0.58 ? q.xy : abs(N.x) > abs(N.y) ? q.zy : q.xz;
        base = mix(base, vec3(0.81, 0.97, 1.00), 0.36 * lines(uv * 3.0));
    }
    return base;
}

void main() {
    vec2 uv = (gl_FragCoord.xy - rect.xy) / rect.zw;
    vec4 a = texture(rasterData, uv);
    vec4 b = texture(referenceData, uv);
    vec2 c = (uv - 0.5) * rect.zw / rect.w;
    vec3 bg = vec3(0.046, 0.076, 0.128) + 0.044*max(0.0, 1.0 - 1.9*dot(c,c));
    vec2 dots = abs(fract(c * 16.0 + 0.5) - 0.5);
    bg += 0.065 * (1.0 - smoothstep(0.015, 0.055, length(dots)));
    vec3 rgb = bg;
    if (panel == 2) {
        if (a.w > 0 && b.w > 0) {
            float error = length(a.xyz - b.xyz);
            float t = clamp((log2(max(1e-5, error)) - log2(1e-5)) / log2(1e4), 0., 1.);
            rgb = mix(vec3(0.11, 0.17, 0.24), vec3(1.0, 0.70, 0.18), t*t);
        } else if (a.w > 0) rgb = vec3(1.0, 0.24, 0.46);
        else if (b.w > 0) rgb = vec3(0.1, 0.96, 0.88);
    } else {
        vec4 sampleData = panel == 0 ? a : b;
        int id = int(panel == 0 ? texture(rasterFace, uv).x : texture(referenceFace, uv).x);
        vec3 paint = surface(sampleData.xyz, id, sampleData.w);
        if (sampleData.w > 0) rgb = paint;
    }
    color = vec4(rgb, 1.0);
}
