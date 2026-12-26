// Shared narrow phase. The bounds supplied by either traversal are inclusive.
// The closest *valid* crossing can be later than the first plane crossing.

bool inFace(vec3 a, vec3 b, vec3 c, vec3 n, vec3 q) {
    // Scale the shared-edge allowance with edge length, so it represents
    // a small distance in material coordinates even on very small faces.
    vec3 e = vec3(dot(n, cross(b-a, q-a)), dot(n, cross(c-b, q-b)),
                  dot(n, cross(a-c, q-c)));
    vec3 len = vec3(length(b-a), length(c-b), length(a-c));
    return all(greaterThanEqual(e, (-8e-7*length(n))*len));
}

#if MOTION != 3
// Return both roots in increasing order. Nonpositive slots are ignored.
// Double intermediates matter for grazing rays and the Born squaring step.
dvec2 translationRoots(dvec3 n, double h, dvec3 d) {
    double g = double(rate), T = double(reception);
    double t = dot(n.yz, d.yz);
    if (n.x == 0.0) return dvec2(t == 0.0 ? -1.0LF : h/t, -1.0LF);

    // A*s^2 - 2*B*s + C = 0, with n.x*q.x = h - t*s.
#if MOTION == 1
    double A = g*n.x;
    double B = dot(n,d) + A*T;
    double C = 2.0*h + A*T*T;
#else
    // 2*q.x + g*q.x^2 = 2*s*d.x + g*((s*d.x)^2 - (T-s)^2).
    // This form also remains well conditioned as g approaches zero.
    double A = g*(t*t + n.x*n.x*(1.0-d.x*d.x));
    double B = t*(n.x + g*h) + n.x*n.x*(d.x + g*T);
    double C = h*(2.0*n.x + g*h) + g*n.x*n.x*T*T;
#endif
    if (A == 0.0) return dvec2(B == 0.0 ? -1.0LF : 0.5*C/B, -1.0LF);
    double disc = B*B - A*C;
    if (disc < -1e-13LF*(B*B + abs(A*C))) return dvec2(-1.0);
    if (disc <= 0.0) return dvec2(B/A, -1.0LF);
    double f = B + (B >= 0.0 ? sqrt(disc) : -sqrt(disc));
    dvec2 pair = dvec2(f/A, C/f);
    return pair.x < pair.y ? pair : pair.yx;
}

float hitTriangle(vec3 d, vec3 a, vec3 b, vec3 c, float lo, float hi, out vec3 q) {
    // In (F,G) the three vertices span a triangle. A true contact has
    // G = 0 and the interpolated F is rate/2 times a nonnegative variance.
    // A variable of range r has variance <= r^2/4. This bounds even a
    // silhouette folded back over itself, without relying on winding.
    vec3 S = (vec3(a.z,b.z,c.z) + center.z)/d.z;
    vec3 G = vec3(a.y,b.y,c.y) + center.y - d.y*S;
    vec3 X = vec3(a.x,b.x,c.x);
    vec3 U = reception-S;
    vec3 F = X - d.x*S + (0.5*rate)*(U*U);
    float span = max(max(S.x,S.y),S.z)-min(min(S.x,S.y),S.z);
    float variance = span*span;
#if MOTION == 2
    F += (0.5*rate)*(X*X - (d.x*d.x)*(S*S));
    float dx = max(max(X.x,X.y),X.z)-min(min(X.x,X.y),X.z);
    variance = dx*dx + (1.0-d.x*d.x)*variance;
#endif
    // Test the short segment between 0 and rate*variance/8, with a
    // rounding allowance on both coordinates, against all three edges.
    float halfSpan = (0.0625*rate)*variance;
    F -= halfSpan;
    vec3 area = cross(F,G);
    vec3 du = abs(F.yzx-F.zxy), dv = abs(G.yzx-G.zxy);
    float farZ = max(max(abs(S.x),abs(S.y)),abs(S.z));
    float margin = max(5e-5, 1e-6*(farZ+abs(rate)*farZ*farZ));
    vec3 tol = margin*(du+dv+margin) + abs(halfSpan)*dv;
    if (any(greaterThan(area,tol)) && any(lessThan(area,-tol))) return -1.0;

    dvec3 n = cross(dvec3(b)-dvec3(a), dvec3(c)-dvec3(a));
    if (dot(n,n) == 0.0) return -1.0;
    double h = dot(n, dvec3(a)+dvec3(center));
    dvec2 roots = translationRoots(n, h, dvec3(d));
    for (int i=0; i<2; ++i) {
        double s = roots[i];
        if (s < lo || s > hi) continue;
        dvec3 p = s*dvec3(d)-dvec3(center);
        double u = double(reception)-s, g = double(rate);
#if MOTION == 1
        p.x -= 0.5*g*u*u;
#else
        double x = 1.0 + g*p.x;
        if (x <= abs(g*u)) continue; // outside the physical wedge
        // Restore the sign of the equation before it was squared.
        double rhs = n.x + g*(h-dot(n.yz,dvec2(d.yz))*s);
        if (n.x*rhs < 0.0) continue;
        double w = 2.0*p.x + g*(p.x*p.x-u*u);
        p.x = w/(1.0+sqrt(max(0.0LF,1.0+g*w)));
#endif
        q = vec3(p);
        if (inFace(a,b,c,vec3(n),q)) return float(s);
    }
    return -1.0;
}
#else

// Rotate the plane normal into the camera frame. Its first two derivatives
// give F, F' and F'' with just one sine/cosine pair.
vec3 rotationPlane(vec3 n, float h, vec3 d, float s) {
    vec3 N = spin(n, rate*(reception-s));
    vec3 N1 = -rate*cross(axis,N);
    vec3 N2 = -rate*cross(axis,N1);
    vec3 p = s*d-center;
    return vec3(dot(N,p)-h, dot(N,d)+dot(N1,p), 2.0*dot(N1,d)+dot(N2,p));
}

// Safeguarded Newton in a sign-changing bracket, for F or F'.
float bracketRoot(vec3 n, float h, vec3 d, float l, float r,
                  float fl, float fr, bool stationary) {
    if (fl == 0.0) return l;
    if (fr == 0.0) return r;
    float s = l + (r-l)*(fl/(fl-fr));
    for (int i=0; i<20; ++i) {
        vec3 f = rotationPlane(n,h,d,s);
        vec2 u = stationary ? f.yz : f.xy;
        if (u.x == 0.0) break;
        if ((u.x < 0.0) == (fl < 0.0)) l=s;
        else r=s;
        float next = s - u.x/u.y;
        if (abs(next-s) <= 1e-7*max(1.0,abs(s))) break;
        s = next > l && next < r ? next : 0.5*(l+r);
    }
    return s;
}

float hitTriangle(vec3 d, vec3 a, vec3 b, vec3 c, float lo, float hi, out vec3 q) {
    vec3 n = cross(b-a,c-a);
    if (dot(n,n) == 0.0) return -1.0;
    n = normalize(n);
    float h = dot(n,a);
    float eps = 2e-7*(1.0+hi+length(center));

    // Rotation preserves the axial coordinate. Intersecting this slab
    // substantially shortens the root search on small triangles.
    vec3 z = vec3(dot(axis,a), dot(axis,b), dot(axis,c)) + dot(axis,center);
    float slope = dot(axis,d);
    if (abs(slope) > 1e-7) {
        vec2 ends = vec2(min(min(z.x,z.y),z.z)-eps, max(max(z.x,z.y),z.z)+eps)/slope;
        lo = max(lo, min(ends.x,ends.y));
        hi = min(hi, max(ends.x,ends.y));
    }
    if (lo > hi) return -1.0;

    // Bounds for |F''| and |F'''|, using convexity of distance to the axis.
    float speed = abs(rate), dn = length(cross(axis,n));
    float v = length(cross(axis,d));
    float R = max(length(cross(axis,lo*d-center)),length(cross(axis,hi*d-center)));
    float M2 = dn*speed*(2.0*v+speed*R);
    float M3 = dn*speed*speed*(3.0*v+speed*R);
    // A constant plane equation has no isolated crossing. In particular a
    // ray lying in a rotating plane cannot use a traversal bound as a hit.
    if (M2 == 0.0 && dot(n,d) == 0.0) return -1.0;

    // Visit dyadic intervals left to right. A monotone F has at most one
    // root. A monotone F' has at most one extremum of F, allowing us to
    // isolate both sides and explicitly test a non-sign-changing contact.
    int node = 1;
    while (node != 0) {
        int depth = findMSB(node);
        int scale = 1 << depth;
        float stepS = (hi-lo)/float(scale);
        float l = lo + stepS*float(node-scale);
        float r = lo + stepS*float(node-scale+1);
        float m = 0.5*(l+r), radius = 0.5*(r-l);
        vec3 fm = rotationPlane(n,h,d,m);
        if (abs(fm.x) <= radius*(abs(fm.y)+0.5*M2*radius)+eps) {
            bool monotone = abs(fm.y) > M2*radius;
            if (!monotone && abs(fm.z) <= M3*radius && depth<18 && radius>eps &&
                M2*radius*radius > 1e-8) {
                node *= 2;
                continue;
            }
            vec2 fl = rotationPlane(n,h,d,l).xy;
            vec2 fr = rotationPlane(n,h,d,r).xy;
            bool split = !monotone && fl.y*fr.y < 0.0;
            float cut = r, fc = fr.x;
            // eps pads the *time interval*. A nearly stationary plane moves
            // much less than eps along its normal. Use the local derivative
            // to convert that padding to a residual, plus float roundoff.
            // Preserve the sign at extrema: a small value may separate two
            // nearby crossings and must not collapse both into one contact.
            float residual = 4.77e-7*max(1.0,abs(h));
            float leftTol = residual + eps*abs(fl.y);
            float rightTol = residual + eps*abs(fr.y);
            float cutTol = rightTol;
            if (split) {
                cut = bracketRoot(n,h,d,l,r,fl.y,fr.y,true);
                fc = rotationPlane(n,h,d,cut).x;
                cutTol = residual;
            }
            for (int side=0; side<2; ++side) {
                if (fl.x*fc <= 0.0 || abs(fl.x) <= leftTol || abs(fc) <= cutTol) {
                    float s;
                    if (fl.x*fc <= 0.0) s = bracketRoot(n,h,d,l,cut,fl.x,fc,false);
                    else s = abs(fl.x) <= leftTol ? l : cut;
                    q = materialPoint(d,s);
                    if (inFace(a,b,c,n,q)) return s;
                }
                if (!split) break;
                l=cut; fl.x=fc; cut=r; fc=fr.x;
                leftTol = cutTol; cutTol = rightTol;
            }
        }
        while ((node&1)==1) node >>= 1;
        if (node != 0) ++node;
    }
    return -1.0;
}
#endif
