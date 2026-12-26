// One two-sided face rotating about a fixed axis through center. Test harness
// only: x,y are the nearest two light times, z counts isolated hits, w flags
// unresolved intervals for a higher precision CPU check.
uniform vec3 a, b, c, axis;
uniform float omega;
uniform vec2 timeRange;
layout(location=0) out vec4 result;

vec3 ray, N;
float h;

vec3 turn(vec3 p, float sn, float cs) {
    return cs*p + sn*cross(axis,p) + (1.0-cs)*dot(axis,p)*axis;
}

vec2 plane(float s) {
    float sn=sin(omega*s), cs=cos(omega*s);
    vec3 q=turn(s*ray-center,sn,cs);
    vec3 tangent=turn(ray,sn,cs)+omega*cross(axis,q);
    return vec2(dot(N,q)-h, dot(N,tangent));
}

void accept(float s) {
    vec3 q=turn(s*ray-center,sin(omega*s),cos(omega*s));
    if (dot(N,cross(b-a,q-a)) < 0.0 ||
        dot(N,cross(c-b,q-b)) < 0.0 ||
        dot(N,cross(a-c,q-c)) < 0.0) return;
    if (result.z==0.0) result.x=s;
    if (result.z==1.0) result.y=s;
    result.z+=1.0;
}

void main() {
    result=vec4(0);
    ray=pixelRay();
    N=normalize(cross(b-a,c-a));
    h=dot(N,a);
    float start=max(timeRange.x,NEAR/ray.z);
    float end=min(timeRange.y,FAR/ray.z);
    if (start>=end) return;

    // A uniform bound on |F''|. Distance to the axis is convex along a line,
    // so the larger of the two endpoint radii bounds the complete interval.
    float r=max(length(cross(axis,start*ray-center)),length(cross(axis,end*ray-center)));
    float M=length(cross(axis,N))*(2.0*abs(omega)*length(cross(axis,ray))+omega*omega*r);
    float eps=3e-6*(1.0+end+length(center));
    // Depth-first traversal of a dyadic interval tree in increasing s.
    int node=1;
    for (int visit=0;visit<512;++visit) {
        int depth=findMSB(node);
        int scale=1<<depth;
        float size=(end-start)/float(scale);
        float lo=start+size*float(node-scale);
        float hi=start+size*float(node-scale+1);
        float mid=0.5*(lo+hi), radius=0.5*size;
        vec2 f=plane(mid);
        // Taylor bound. Discard only intervals that cannot contain a root.
        if (abs(f.x)<=radius*(abs(f.y)+0.5*M*radius)+eps) {
            if (abs(f.y)>M*radius+eps) {
                // Monotone: at most one root. Assign shared endpoints to
                // the interval on their right.
                float flo=plane(lo).x, fhi=plane(hi).x;
                if (flo==0.0) accept(lo);
                else if (fhi==0.0 && node==2*scale-1) accept(hi);
                else if (flo*fhi<0.0) {
                    for (int i=0;i<23;++i) {
                        mid=0.5*(lo+hi);
                        if (mid==lo || mid==hi) break;
                        float fm=plane(mid).x;
                        if (fm==0.0) {lo=hi=mid;break;}
                        if (flo*fm>0.0) lo=mid;
                        else hi=mid;
                    }
                    accept(0.5*(lo+hi));
                }
            } else if (depth<17) {
                node*=2;
                continue;
            } else {
                // No silent assumption that equal endpoint signs imply a miss.
                result.w=1.0;
                return;
            }
        }
        while ((node&1)==1) node>>=1;
        if (node==0) return;
        ++node;
    }
    result.w=1.0;
}
