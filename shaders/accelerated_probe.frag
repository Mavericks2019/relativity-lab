// Geometric probe only. Each material point q has L + q.x > 0.
uniform vec3 a, b, c;
uniform float L;
layout(location = 0) out vec4 result; // first s, second s, count, continuum flag

const double EPS = 1e-13LF;
dvec3 A, B, C, N, d;
double ell, nearS, farS;

// On the past ray (-s, s*d), q.yz = s*d.yz. The apparent position is
// P = q + (|q|^2 / (2L), 0, 0). Substitute n.q=h into P.x = s*d.x.
// Negative values are unused slots. Squaring can include the wrong wedge.
dvec2 roots(dvec3 n, double h) {
    double t = dot(n.yz, d.yz);
    if (n.x == 0.0) return dvec2(t == 0.0 ? -1.0LF : h/t, -1.0LF);

    // A2*s^2 - 2*B2*s + C2 = 0. Factor n.x^2 out of the
    // discriminant analytically to preserve nearly axis-parallel faces.
    double v = dot(n, d);
    double A2 = t*t + n.x*n.x*dot(d.yz, d.yz);
    double B2 = h*t + ell*n.x*v;
    double C2 = h*(h + 2.0*ell*n.x);
    double p = ell*v + h*d.x;
    double disc = p*p - C2*dot(d, d);
    double scale = abs(ell*v) + abs(h*d.x);
    double tol = EPS*(scale*scale + abs(h)*(abs(h) + 2.0*ell*abs(n.x)));
    if (disc < -tol) return dvec2(-1.0);
    if (disc <= tol) return dvec2(B2/A2, -1.0LF);
    double delta = abs(n.x)*sqrt(disc);
    double q = B2 + (B2 < 0.0 ? -delta : delta);
    return dvec2(q/A2, C2/q);
}

bool inside(double s) {
    if (!(s >= nearS && s < farS)) return false;
    // Rationalize sqrt((L+s*d.x)^2-s^2)-L for weak acceleration.
    double rho2 = (ell + s*(d.x-1.0))*(ell + s*(d.x+1.0));
    if (rho2 <= 0.0) return false;
    double x = s*(2.0*ell*d.x - s*dot(d.yz, d.yz))/(ell + sqrt(rho2));
    dvec3 q = dvec3(x, s*d.yz);
    dvec3 edges = dvec3(dot(N, cross(B-A, q-A)), dot(N, cross(C-B, q-B)),
                        dot(N, cross(A-C, q-C)));
    return all(greaterThanEqual(edges, dvec3(-1e-10LF*dot(N,N))));
}

void recordHit(double s) {
    if (result.z == 0.0) result.x = float(s);
    else if (result.z == 1.0) result.y = float(s);
    else return; // Only the two nearest isolated contacts fit in the probe.
    result.z += 1.0;
}

// The entire inverse ray lies in the material plane. Split at all edge
// crossings to distinguish an interval from an isolated tangency or miss.
void coplanar() {
    double cuts[8];
    cuts[0] = nearS;
    cuts[1] = farS;
    int count = 2;
    dvec3 v[3] = dvec3[3](A, B, C);
    for (int i = 0; i < 3; ++i) {
        dvec3 n = cross(N, v[(i+1)%3] - v[i]);
        dvec2 pair = roots(n, dot(n, v[i]));
        for (int j = 0; j < 2; ++j) {
            double s = pair[j];
            if (s <= nearS || s >= farS) continue;
            int k = count++;
            while (k > 0 && s < cuts[k-1]) {
                cuts[k] = cuts[k-1];
                --k;
            }
            cuts[k] = s;
        }
    }
    for (int i = 0; i+1 < count; ++i) {
        double l = cuts[i], r = cuts[i+1];
        if (r-l <= EPS*r) continue;
        if (inside(0.5*(l+r))) {
            result = vec4(result.z > 0.0 ? result.x : float(l), 0, 0, 1);
            return;
        }
        if (inside(l)) recordHit(l);
    }
}

void main() {
    result = vec4(0);
    A = dvec3(a); B = dvec3(b); C = dvec3(c);
    N = cross(B-A, C-A);
    if (dot(N,N) == 0.0) return;
    d = normalize(dvec3(pixelRay()));
    ell = double(L);
    double h = dot(N, A);
    // One float ulp in a grazing ray can turn a double root into two
    // distinct hits (or a miss). Recompute sensitive rays before solving.
    dvec3 axis = ell*N + dvec3(h, 0, 0);
    double p = dot(axis, d), k = h*(h + 2.0*ell*N.x);
    if (N.x == 0.0 || abs(p*p - k) <= 2e-6LF*(dot(axis,axis) + abs(k))) {
        dvec2 offset = dvec2(gl_FragCoord.xy) - 0.5*dvec2(viewport);
        d = normalize(dvec3(offset, double(focal)));
    }
    nearS = double(NEAR)/d.z;
    farS = min(double(FAR)/d.z, ell/(1.0-d.x)); // right Rindler wedge
    if (nearS >= farS) return;

    double t = dot(N.yz, d.yz);
    if (N.x == 0.0 && abs(t) <= EPS*length(N.yz)*length(d.yz)) {
        if (abs(h) <= EPS*length(N)*length(A)) coplanar();
        return;
    }
    dvec2 pair = roots(N, h);
    if (pair.x > pair.y) pair = pair.yx;
    for (int i = 0; i < 2; ++i) {
        double s = pair[i];
        // Restore the unsquared condition N.x*(L+q.x) = h+L*N.x-t*s.
        if (N.x != 0.0 && N.x*(h + ell*N.x - t*s) <= 0.0) continue;
        if (inside(s)) recordHit(s);
    }
}
