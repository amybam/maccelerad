/*
 *  ox9_geometry.cuh - what the hit and intersection programs compute, for
 *  every backend: the closest hit's object, normal, perturbation and (u,v)
 *  (ox9HitTriangle(), ox9HitCustom()) and the intersection of a ray with a
 *  sphere, ring or cone (ox9IntersectCustom()).
 *
 *  OptiX calls these from its hit and intersection programs
 *  (ox9_rtrace.cu); Metal from the intersection query loop
 *  (ox9_rtrace.metal). Each backend gives ox9WorldNormal() the hit's
 *  object-to-world transform its own way.
 */

#pragma once

#include "ox9_radiance.cuh"

/* An object-space normal in world space, as Radiance's multv3(ron, f.xfm)
 * followed by normalize(); the placement transforms are rotations, uniform
 * scales and mirrors, for which that equals the normal transform. */
static __forceinline__ __device__ float3 ox9WorldNormal(float3 n, int inst)
{
	if (!params.instances[inst].placed)
		return n;	/* untouched: renormalizing a unit vector with fast math can lengthen it */
#if defined(__METAL_VERSION__)
	n = ox9MetalObjectToWorld(n);	/* ox9_rtrace.metal: the committed hit's transform */
#else
	n = optixTransformNormalFromObjectToWorldSpace(n);
#endif
	normalizeLen(n);
	return n;
}

/* The fields every hit sets; obj is the geometric object. */
static __forceinline__ __device__ void ox9HitCommon(OX9_THREAD Ox9Hit &hit, float t, int inst, int obj)
{
	hit.t = t;
	hit.inst = inst;
	const int ovr = params.instances[hit.inst].obj;
	hit.obj = ovr >= 0 ? ovr : obj;	/* an instance with a modifier shades its contents */
	hit.pert = make_float3(0.0f, 0.0f, 0.0f);
	hit.u = hit.v = 0.0f;
}

/* Closest hit on triangle prim (global index) at distance t, barycentrics b. */
static __forceinline__ __device__ void ox9HitTriangle(OX9_THREAD Ox9Hit &hit, float t, int inst, unsigned int prim, float2 b)
{
	const int obj = params.tri_obj[prim];
	ox9HitCommon(hit, t, inst, obj);
	OX9_GLOBAL const Ox9Object &o = params.objects[obj];
	if (!(o.flags & OX9_OF_MESH)) {
		hit.n = ox9WorldNormal(o.normal, hit.inst);
		return;
	}
	/* o_mesh(): normal from the vertex order, then vertex normals and (u,v) */
	const uint3 tv = params.indices[prim];
	const float3 v0 = params.vertices[tv.x], v1 = params.vertices[tv.y], v2 = params.vertices[tv.z];
	hit.n = cross(v0 - v2, v1 - v0);
	normalizeLen(hit.n);
	hit.n = ox9WorldNormal(hit.n, hit.inst);
	OX9_GLOBAL const Ox9VertAttr &a0 = params.vattr[tv.x], &a1 = params.vattr[tv.y], &a2 = params.vattr[tv.z];
	const int fl = a0.fl & a1.fl & a2.fl;
	if (!(fl & 06))		/* MT_N | MT_UV */
		return;
	const float w0 = 1.0f - b.x - b.y, w1 = b.x, w2 = b.y;
	if (fl & 02) {		/* MT_N */
		float3 pn = a0.n * w0 + a1.n * w1 + a2.n * w2;
		normalizeLen(pn);
		pn = ox9WorldNormal(pn, hit.inst);
		if (dot(pn, pn) > 0.0f)
			hit.pert = pn - hit.n;
	}
	if (fl & 04) {		/* MT_UV */
		hit.u = a0.u * w0 + a1.u * w1 + a2.u * w2;
		hit.v = a0.v * w0 + a1.v * w1 + a2.v * w2;
	}
}

/* Closest hit on custom primitive prim (global index): n is the
 * object-space normal ox9IntersectCustom() found. */
static __forceinline__ __device__ void ox9HitCustom(OX9_THREAD Ox9Hit &hit, float t, int inst, unsigned int prim, float3 n)
{
	ox9HitCommon(hit, t, inst, params.custom_obj[prim]);
	hit.n = ox9WorldNormal(n, hit.inst);
}

/* ---- Custom primitive intersection ---- */

struct D3 { double x, y, z; };
#if defined(__METAL_VERSION__)
#define OX9_OPERATOR friend inline	/* the code is inside struct Ox9Dev (ox9_rtrace.metal) */
#else
#define OX9_OPERATOR static __forceinline__ __device__
#endif
static __forceinline__ __device__ D3 d3(float3 a) { D3 r; r.x = a.x; r.y = a.y; r.z = a.z; return r; }
OX9_OPERATOR D3 operator-(D3 a, D3 b) { D3 r; r.x = a.x - b.x; r.y = a.y - b.y; r.z = a.z - b.z; return r; }
OX9_OPERATOR D3 operator+(D3 a, D3 b) { D3 r; r.x = a.x + b.x; r.y = a.y + b.y; r.z = a.z + b.z; return r; }
OX9_OPERATOR D3 operator*(D3 a, double s) { D3 r; r.x = a.x * s; r.y = a.y * s; r.z = a.z * s; return r; }
static __forceinline__ __device__ double ddot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

/* The normal to report, unit length, flipped for inward-facing surfaces; false if degenerate. */
static __forceinline__ __device__ bool ox9CustomNormal(D3 n, bool inward, OX9_THREAD float3 &out)
{
	double len = sqrt(ddot(n, n));
	if (len <= 0.0)
		return false;
	if (inward)
		len = -len;
	out = make_float3((float)(n.x / len), (float)(n.y / len), (float)(n.z / len));
	return true;
}

/* Real roots of a t^2 + b t + c, smaller first; false if none. */
static __forceinline__ __device__ bool quadratic(double a, double b, double c, OX9_THREAD double &t0, OX9_THREAD double &t1)
{
#if defined(__METAL_VERSION__)
	if (fabs(a) < 1e-30f)	/* double is float here: 1e-300 would be 0 */
		return false;
#else
	if (fabs(a) < 1e-300)
		return false;
#endif
	const double disc = b * b - 4.0 * a * c;
	if (disc < 0.0)
		return false;
	const double sq = sqrt(disc);
	const double q = b < 0.0 ? -0.5 * (b - sq) : -0.5 * (b + sq);
	t0 = q / a;
	t1 = q != 0.0 ? c / q : t0;
	if (t0 > t1) {
		const double tmp = t0; t0 = t1; t1 = tmp;
	}
	return true;
}

/* Intersect object o (sphere, bubble, ring, cone, cup, cylinder, tube) with
 * the object-space ray org + t dir for tmin < t < tmax: the nearest t and
 * its object-space normal. */
static __forceinline__ __device__ bool ox9IntersectCustom(OX9_GLOBAL const Ox9Object &o, float3 forg, float3 fdir,
	float ftmin, float ftmax, OX9_THREAD float &tout, OX9_THREAD float3 &nout)
{
	const D3 dir = d3(fdir);
#if defined(__METAL_VERSION__)
	/* No double on Metal: far from the primitive the quadratics cancel
	 * most of float's digits, so start the ray at its closest approach to
	 * the primitive's center and add that distance back. */
	const D3 center = o.otype == OX9_OBJ_SPHERE || o.otype == OX9_OBJ_BUBBLE || o.otype == OX9_OBJ_RING ?
		d3(o.p0) : d3(o.p0) + d3(o.normal) * (0.5 * o.length);
	const double tshift = ddot(center - d3(forg), dir) / ddot(dir, dir);
#else
	const double tshift = 0.0;
#endif
	const D3 org = d3(forg) + dir * tshift;
	const double tmin = ftmin - tshift, tmax = ftmax - tshift;

	switch (o.otype) {
	case OX9_OBJ_SPHERE:
	case OX9_OBJ_BUBBLE: {
		const D3 oc = org - d3(o.p0);
		const double r = o.r0;
		double t0, t1;
		if (!quadratic(ddot(dir, dir), 2.0 * ddot(oc, dir), ddot(oc, oc) - r * r, t0, t1))
			return false;
		const double t = t0 > tmin ? t0 : t1;
		if (t <= tmin || t >= tmax)
			return false;
		tout = (float)(t + tshift);
		return ox9CustomNormal(oc + dir * t, o.otype == OX9_OBJ_BUBBLE, nout);
	}
	case OX9_OBJ_RING: {
		const D3 n = d3(o.normal);
		const double denom = ddot(dir, n);
		if (fabs(denom) < 1e-12)
			return false;
		const double t = ddot(d3(o.p0) - org, n) / denom;
		if (t <= tmin || t >= tmax)
			return false;
		const D3 v = org + dir * t - d3(o.p0);
		const double r2 = ddot(v, v);
		if (r2 < (double)o.r0 * o.r0 || r2 > (double)o.r1 * o.r1)
			return false;
		tout = (float)(t + tshift);
		return ox9CustomNormal(n, false, nout);
	}
	default: {	/* cone, cup, cylinder, tube: radius r0 at p0 to r1 at p1 */
		const D3 a = d3(o.normal);	/* unit axis */
		const double len = o.length;
		const double k = ((double)o.r1 - o.r0) / len;
		const D3 w = org - d3(o.p0);
		const double ho = ddot(w, a), hd = ddot(dir, a);
		const D3 q = w - a * ho, e = dir - a * hd;
		const double rr = o.r0 + k * ho;
		double t[2];
		if (!quadratic(ddot(e, e) - k * k * hd * hd, 2.0 * (ddot(q, e) - k * hd * rr), ddot(q, q) - rr * rr, t[0], t[1]))
			return false;
		for (int i = 0; i < 2; i++) {
			if (t[i] <= tmin || t[i] >= tmax)
				continue;
			const double h = ho + t[i] * hd;
			if (h < 0.0 || h > len || o.r0 + k * h < 0.0)
				continue;
			const D3 radial = q + e * t[i];
			const double rl = sqrt(ddot(radial, radial));
			if (rl <= 0.0)
				continue;
			const D3 n = radial * (1.0 / rl) - a * k;
			tout = (float)(t[i] + tshift);
			return ox9CustomNormal(n, o.otype == OX9_OBJ_CUP || o.otype == OX9_OBJ_TUBE, nout);
		}
		return false;
	}
	}
}
