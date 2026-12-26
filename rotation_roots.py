"""Isolate roots of a ray vs. a uniformly rotating plane, in float64."""

from math import atan2, ceil, cos, floor, fsum, isfinite, pi, sin, sqrt, ulp


def _bisect(f, a, b):
    """The caller has bracketed one sign-changing root."""
    fa = f(a)
    if fa == 0 or f(b) == 0:
        return a if fa == 0 else b
    while True:
        m = a + (b - a) * 0.5
        if m == a or m == b:
            return m
        fm = f(m)
        if fm == 0:
            return m
        if (fm < 0) == (fa < 0):
            a = m
        else:
            b = m


def _curvature_knots(P, Q, w, lo, hi):
    # F''/w = U cos(ws) + V sin(ws), with U,V affine. Its phase is
    # phi = ws - arg(U+iV), with phi' = w - K/(U^2+V^2).
    u, v = 2 * Q[1] - w * P[0], -2 * P[1] - w * Q[0]
    du, dv = -w * P[1], -w * Q[1]
    k = u * dv - v * du
    norm2 = du * du + dv * dv
    dot = u * du + v * dv
    cuts = {lo, hi}
    # A rounded determinant near zero can spuriously split a multiple root.
    k_tol = 16 * ulp((2*abs(Q[1]) + abs(w*P[0])) * abs(dv)
                     + (2*abs(P[1]) + abs(w*Q[0])) * abs(du))
    if abs(k) <= k_tol:
        # Collinear coefficients: a fixed phase times an affine amplitude.
        angle = atan2(dv, du) if norm2 else atan2(v, u)
        if norm2 and lo < -dot / norm2 < hi:
            cuts.add(-dot / norm2)

        def phase(s):
            return w * s - angle
    else:
        # Rotate by -angle. The imaginary part is then constant and nonzero,
        # so atan2 stays continuous, even through the original branch cut.
        angle = atan2(dv, du)
        diff = norm2 / w - k
        rad = 0 if abs(diff) <= k_tol + 8*ulp(k) else k * diff
        if rad >= 0:
            for offset in (-sqrt(rad), sqrt(rad)):
                s = (offset - dot) / norm2
                if lo < s < hi:
                    cuts.add(s)

        def phase(s):
            return w * s - angle - atan2(-k, dot + norm2 * s)

    def level(s):
        # Snap an endpoint at a cosine zero before enumerating *interior*
        # zeros. Otherwise rounding at a phase extremum creates a false pair.
        y = phase(s) / pi - 0.5
        return round(y) if abs(y - round(y)) <= 16*ulp(max(1, abs(y))) else y

    # Keep the phase extrema themselves so a tangency cannot be missed.
    ordered = sorted(cuts)
    for a, b in zip(ordered, ordered[1:]):
        low, high = sorted((level(a), level(b)))
        for j in range(floor(low) + 1, ceil(high)):
            target = (j + 0.5) * pi
            cuts.add(_bisect(lambda s: phase(s) - target, a, b))
    return sorted(cuts)


def _monotone_roots(L, P, Q, w, knots):
    def value(s):
        return fsum((L[0], L[1]*s, (P[0]+P[1]*s)*cos(w*s), (Q[0]+Q[1]*s)*sin(w*s)))

    # Multiple roots need not change sign. Test endpoints and stationary
    # points explicitly, allowing for rounded coefficients and trig arguments.
    result = []
    for i, s in enumerate(knots):
        y = value(s)
        p, q = abs(P[0]) + abs(P[1]*s), abs(Q[0]) + abs(Q[1]*s)
        co, si = abs(cos(w*s)), abs(sin(w*s))
        scale = abs(L[0]) + abs(L[1]*s) + p*co + q*si
        tol = 16 * ulp(scale) + (p*si + q*co) * ulp(w*s)
        if abs(y) <= tol:
            y = 0.0
            result.append(s)
        elif i and prev and (prev < 0) != (y < 0):
            result.append(_bisect(value, knots[i-1], s))
        prev = y
    return result


def roots(L, P, Q, omega, lo, hi):
    """Distinct roots of L + P cos(omega*s) + Q sin(omega*s) on [lo,hi].

    L, P, Q are (intercept, slope). A zero function requires a separate
    coplanar test. Roots at extrema closer than roundoff may be unresolved.
    """
    if lo > hi or not all(map(isfinite, (*L, *P, *Q, omega, lo, hi))):
        raise ValueError("expected finite coefficients and lo <= hi")
    if not omega or not any((*P, *Q)):
        a, b = L if omega else (L[0]+P[0], L[1]+P[1])
        if not b:
            if not a:
                raise ValueError("identically zero: handle the coplanar case separately")
            return []
        s = -a / b
        return [s] if lo <= s <= hi else []
    w = omega
    cuts = _curvature_knots(P, Q, w, lo, hi)
    stationary = _monotone_roots((L[1], 0), (P[1]+w*Q[0], w*Q[1]),
                                 (Q[1]-w*P[0], -w*P[1]), w, cuts)
    return _monotone_roots(L, P, Q, w, sorted({lo, hi, *stationary}))
