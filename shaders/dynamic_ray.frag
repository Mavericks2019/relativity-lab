// Traverse ray.py's static material-space BVH with a *curved* inverse ray.
layout(location = 0) out vec4 hit;
layout(location = 1) out float face;

struct Node {
    vec3 lo;
    int first;
    vec3 hi;
    int endOrEscape;
};
struct Triangle { vec4 a, b, c; }; // a.w stores the original face ID.
layout(std430, binding = 0) readonly buffer Boxes { Node nodes[]; };
layout(std430, binding = 1) readonly buffer Faces { Triangle triangles[]; };

#if MOTION == 3
// In the time interval [start, stop] bound the inverse ray by its chord
// plus an error box. This bound only rejects misses, never replaces the
// actual rotation in the triangle intersection.
struct Segment {
    vec3 a, invDir, pad;
    float start, span;
};

bool clipBox(Segment seg, vec3 lo, vec3 hi, inout vec2 range) {
    vec3 u = (lo - seg.pad - seg.a) * seg.invDir;
    vec3 v = (hi + seg.pad - seg.a) * seg.invDir;
    vec3 l = min(u, v), h = max(u, v);
    range.x = max(range.x, seg.start + seg.span * max(max(l.x, l.y), l.z));
    range.y = min(range.y, seg.start + seg.span * min(min(h.x, h.y), h.z));
    return range.x <= range.y;
}
#else
// Both translations leave YZ unchanged. In X use the monotone coordinate
// x + rate*x^2/2 for Born motion (1+rate*x > 0), and x itself otherwise.
// The inverse ray in these coordinates is exactly quadratic in s.
struct Segment {
    vec2 invYZ;
    vec3 coeff;
    float vertex, pad;
};

bool clipBox(Segment seg, vec3 lo, vec3 hi, inout vec2 range) {
    vec2 u = (center.yz + lo.yz - seg.pad) * seg.invYZ;
    vec2 v = (center.yz + hi.yz + seg.pad) * seg.invYZ;
    range.x = max(range.x, max(min(u.x, v.x), min(u.y, v.y)));
    range.y = min(range.y, min(max(u.x, v.x), max(u.y, v.y)));
    if (range.x > range.y) return false;

    vec3 s = vec3(range, clamp(seg.vertex, range.x, range.y));
    vec3 x = (seg.coeff.x * s + seg.coeff.y) * s + seg.coeff.z;
    vec2 slab = vec2(lo.x, hi.x);
#if MOTION == 2
    slab += 0.5 * rate * slab * slab;
#endif
    return min(min(x.x, x.y), x.z) <= slab.y + seg.pad &&
           max(max(x.x, x.y), x.z) >= slab.x - seg.pad;
}
#endif

void traverse(vec3 d, Segment seg, float start, float stop) {
    float closest = stop;
    int i = 0;
    while (i < nodes.length()) {
        Node node = nodes[i++];
        vec2 range = vec2(start, closest);
        if (!clipBox(seg, node.lo, node.hi, range)) {
            if (node.endOrEscape < 0) i = -node.endOrEscape;
            continue;
        }
        for (int j = node.first; j < node.endOrEscape; ++j) {
            Triangle t = triangles[j];
            vec3 a = t.a.xyz, b = t.b.xyz, c = t.c.xyz;
            vec2 times = range;
            if (!clipBox(seg, min(min(a,b),c), max(max(a,b),c), times)) continue;
            vec3 q;
            float s = hitTriangle(d, a, b, c, times.x, times.y, q);
            if (s >= 0.0 && (s < closest || (s == closest && (face == 0.0 || t.a.w < face)))) {
                closest = s;
                hit = vec4(q, s*d.z);
                face = t.a.w;
            }
        }
    }
}

void main() {
    hit = vec4(0);
    face = 0.0;
    vec3 d = motionRay();
    float start = max(lightRange.x, NEAR / d.z);
    float stop = min(lightRange.y, FAR / d.z);
    float margin = 4e-6 * (1.0 + stop + abs(reception));
    Segment seg;
#if MOTION == 3
    // Rotation preserves the mesh's bounding sphere. Clip before splitting.
    vec3 ext = max(abs(nodes[0].lo), abs(nodes[0].hi));
    vec3 offset = cross(center, d);
    float h2 = dot(ext, ext) - dot(offset, offset) + 2.0 * length(ext) * margin;
    if (h2 < 0.0) return;
    float mid = dot(center, d);
    start = max(start, mid - sqrt(h2));
    stop = min(stop, mid + sqrt(h2));
    if (start > stop) return;

    // M >= |q''| = |2*w*k x R(d) + w^2*k x (k x q)|. The distance to
    // the axis is convex along a straight ray, so endpoints suffice.
    vec3 a = materialPoint(d, start);
    float perp = 2.0 * abs(rate) * length(cross(axis, d));
    float r = length(cross(axis, a));
    float rMax = max(r, length(cross(axis, stop*d - center)));
    float M = perp + rate*rate*rMax;
    // Small triangles benefit from tighter bounds. Affects work, not accuracy.
    float target = clamp(1.3 * inversesqrt(float(triangles.length())), 0.008, 0.14);
    int pieces = max(1, int(ceil((stop-start) * sqrt(0.125*M/target))));
    vec3 transverse = sqrt(axis.yzx*axis.yzx + axis.zxy*axis.zxy);
    seg.start = start;
    for (int i = 1; i <= pieces; ++i) {
        float end = mix(start, stop, float(i)/float(pieces));
        vec3 b = materialPoint(d, end);
        float nextR = length(cross(axis, b));
        seg.a = a;
        seg.span = end - seg.start;
        vec3 chord = b - a;
        seg.invDir = mix(1.0 / chord, vec3(1e30), equal(chord, vec3(0)));
        // Chord interpolation error <= M * span^2 / 8, perpendicular to k.
        float bound = perp + rate*rate*max(r, nextR);
        seg.pad = margin + transverse * (0.125 * seg.span*seg.span * bound);
        traverse(d, seg, seg.start, end);
        if (face > 0.0) return;
        seg.start = end;
        a = b;
        r = nextR;
    }
#else
    if (start > stop) return;
    seg.invYZ = mix(1.0 / d.yz, vec2(1e30), equal(d.yz, vec2(0)));
    float k = -0.5 * rate;
#if MOTION == 2
    k *= 1.0 - d.x*d.x;
#endif
    seg.coeff = vec3(k, d.x + rate*reception, -0.5*rate*reception*reception);
    seg.vertex = k == 0.0 ? start : -0.5 * seg.coeff.y / k;
    seg.pad = margin;
    traverse(d, seg, start, stop);
#endif
}
