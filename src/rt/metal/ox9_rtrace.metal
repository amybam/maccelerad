/*
 *  ox9_rtrace.metal - the GPU program of rtrace, rpict and rcontrib on
 *  Metal: the device code of src/rt/optix9 (ox9_radiance.cuh, ox9_bsdf.cuh,
 *  ox9_geometry.cuh, ox9_main.cuh), compiled as Metal Shading Language.
 *
 *  ox9_metal.m reads this file from RAYPATH when a program starts, puts the
 *  files it includes in its place and compiles the result.
 *
 *  The CUDA code reads the launch parameters from a global (params) and
 *  launch state from OptiX built-ins. Metal has neither, so the code is
 *  compiled inside struct Ox9Dev, whose members hold them: its functions
 *  become member functions (static is defined away) and params is *pp.
 *  Rays are traced with intersection queries (ox9MetalTraceScene(),
 *  ox9MetalTraceRecords()): triangles are intersected by Metal, spheres,
 *  cones and rings and irradiance cache records by the code that OptiX
 *  runs in intersection programs.
 */

#include "ox9_metal_prelude.h"

/* The structs shared with the host, with CUDA's 12-byte vectors */
#define float3 packed_float3
#define uint3 packed_uint3
#include "ox9_params.h"
#undef float3
#undef uint3

#include "ox9_tables.h"

/* Layouts must match the host's (sizes passed by ox9_metal.m) */
#ifdef OX9_HOST_PARAMS_SIZE
static_assert(sizeof(Ox9LaunchParams) == OX9_HOST_PARAMS_SIZE, "Ox9LaunchParams differs from the host's");
static_assert(sizeof(Ox9RayData) == OX9_HOST_RAYDATA_SIZE, "Ox9RayData differs from the host's");
static_assert(sizeof(Ox9Object) == OX9_HOST_OBJECT_SIZE, "Ox9Object differs from the host's");
static_assert(sizeof(Ox9Material) == OX9_HOST_MATERIAL_SIZE, "Ox9Material differs from the host's");
static_assert(sizeof(Ox9Source) == OX9_HOST_SOURCE_SIZE, "Ox9Source differs from the host's");
static_assert(sizeof(Ox9Function) == OX9_HOST_FUNCTION_SIZE, "Ox9Function differs from the host's");
static_assert(sizeof(Ox9Op) == OX9_HOST_OP_SIZE, "Ox9Op differs from the host's");
static_assert(sizeof(Ox9AmbRecord) == OX9_HOST_AMBRECORD_SIZE, "Ox9AmbRecord differs from the host's");
static_assert(sizeof(Ox9AmbRow) == OX9_HOST_AMBROW_SIZE, "Ox9AmbRow differs from the host's");
static_assert(sizeof(Ox9Data) == OX9_HOST_DATA_SIZE, "Ox9Data differs from the host's");
static_assert(sizeof(Ox9Mod) == OX9_HOST_MOD_SIZE, "Ox9Mod differs from the host's");
static_assert(sizeof(Ox9Instance) == OX9_HOST_INSTANCE_SIZE, "Ox9Instance differs from the host's");
#endif

#define double float	/* MSL has no double */

struct Ox9Dev {
	device const Ox9LaunchParams *pp;
	uint3 launch_index;
	float3x3 hit_xfm;	/* object to world of the hit being reported */

#define static
#include "ox9_main.cuh"
#include "ox9_geometry.cuh"
#undef static

	/* Metal's dot(), cross() and length() are templates, which take no
	 * packed_float3 from a buffer; these convert. */
	float dot(float3 a, float3 b) { return metal::dot(a, b); }
	float3 cross(float3 a, float3 b) { return metal::cross(a, b); }
	float length(float3 a) { return metal::length(a); }

	/* The normal of the committed hit in world space. */
	float3 ox9MetalObjectToWorld(float3 n) { return hit_xfm * n; }

	/* Closest hit of the scene (optixTrace() on params.top with the hit programs of ox9_rtrace.cu). */
	void ox9MetalTraceScene(float3 org, float3 dir, float tmin, float tmax, thread Ox9Hit &hit)
	{
		intersection_params ip;
		ip.assume_geometry_type(geometry_type::triangle | geometry_type::bounding_box);
		ip.set_triangle_cull_mode(triangle_cull_mode::none);
		intersection_query<triangle_data, instancing> q(ray(org, dir, tmin, tmax), params.top, 0xffu, ip);
		float3 n = float3(0.0f);
		while (q.next()) {
			if (q.get_candidate_intersection_type() != intersection_type::bounding_box)
				continue;
			const unsigned int prim = q.get_candidate_primitive_id() + params.top_prim_first[q.get_candidate_instance_id()];
			const float tcur = q.get_committed_intersection_type() == intersection_type::none ? tmax : q.get_committed_distance();
			float t;
			float3 cn;
			if (ox9IntersectCustom(params.objects[params.custom_obj[prim]], q.get_candidate_ray_origin(),
					q.get_candidate_ray_direction(), tmin, tcur, t, cn)) {
				q.commit_bounding_box_intersection(t);
				n = cn;
			}
		}
		const intersection_type type = q.get_committed_intersection_type();
		if (type == intersection_type::none)
			return;
		const float4x3 m = q.get_committed_object_to_world_transform();
		hit_xfm = float3x3(m[0], m[1], m[2]);
		const unsigned int prim = q.get_committed_primitive_id() + params.top_prim_first[q.get_committed_instance_id()];
		const int inst = (int)q.get_committed_user_instance_id();
		if (type == intersection_type::triangle)
			ox9HitTriangle(hit, q.get_committed_distance(), inst, prim, q.get_committed_triangle_barycentric_coord());
		else
			ox9HitCustom(hit, q.get_committed_distance(), inst, prim, n);
	}

	/* Every irradiance cache record whose bounds hold pos adds itself to the
	 * lookup (optixTrace() on params.amb_top with __intersection__ambient). */
	void ox9MetalTraceRecords(thread Ox9AmbLookup &l, float3 pos, float3 nrm)
	{
		intersection_params ip;
		ip.assume_geometry_type(geometry_type::bounding_box);
		intersection_query<instancing> q(ray(pos, nrm, 0.0f, 1e-6f), params.amb_top, 0xffu, ip);
		while (q.next())
			if (q.get_candidate_intersection_type() == intersection_type::bounding_box)
				ox9AmbIntersect(l, q.get_candidate_primitive_id());
	}
};

/* One launch index per thread; launches are split into slices of rows
 * (origin), dims is the whole launch. */
kernel void ox9_rtrace(device const Ox9LaunchParams *pp [[buffer(0)]],
	constant uint4 &origin [[buffer(1)]],
	constant uint4 &dims [[buffer(2)]],
	uint2 gid [[thread_position_in_grid]],
	threadgroup uint *tgmem [[threadgroup(0)]])
{
	if (gid.x == 0xffffffffu)	/* never: keeps tgmem, which only limits occupancy (ox9_metal.m) */
		tgmem[0] = 0u;
	const uint3 idx = uint3(origin.x + gid.x, origin.y + gid.y, origin.z);
	if (idx.x >= dims.x || idx.y >= dims.y)
		return;
	Ox9Dev d;
	d.pp = pp;
	d.launch_index = idx;
	d.hit_xfm = float3x3(1.0f);
	d.ox9LaunchIndex(idx, dims.xyz);
}
