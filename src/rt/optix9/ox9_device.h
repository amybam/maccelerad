/*
 *  ox9_device.h - device-side helpers shared by the GPU programs.
 *
 *  ox9_radiance.cuh and ox9_bsdf.cuh are compiled by CUDA (OptiX) and by
 *  Metal. This header gives both what they need: the launch parameters
 *  (params), the launch index, atomics and exception records. On Metal it
 *  is ox9_device_metal.h, which ox9_rtrace.metal includes first.
 */

#pragma once

#if defined(__METAL_VERSION__)

#include "ox9_device_metal.h"

#else

#include <optix.h>
#include "ox9_params.h"

/* Each OptiX module is compiled separately and must define the launch
 * parameters itself (the braced form is a definition, not a declaration). */
extern "C" {
__constant__ Ox9LaunchParams params;
}

/* Values of .cal expressions (Metal: a double-float pair, ox9_real_metal.h) */
typedef double Ox9Real;

/* A function kept out of line on every backend (Metal ignores __noinline__) */
#define OX9_OUTLINE	__noinline__
#define OX9_REAL_E		2.71828182845904
#define OX9_REAL_PI_4	.785398163397447

/* Per-ray data travels as a 64-bit pointer split over payload registers 0 and 1. */
static __forceinline__ __device__ void ox9PackPointer(void *ptr, unsigned int &p0, unsigned int &p1)
{
	const unsigned long long u = reinterpret_cast<unsigned long long>(ptr);
	p0 = static_cast<unsigned int>(u >> 32);
	p1 = static_cast<unsigned int>(u & 0xffffffffull);
}

template <typename T>
static __forceinline__ __device__ T *ox9GetPrd()
{
	const unsigned long long u = (static_cast<unsigned long long>(optixGetPayload_0()) << 32) | optixGetPayload_1();
	return reinterpret_cast<T *>(u);
}

/* Safe ray start distance for an origin (legacy ray_start()). */
static __forceinline__ __device__ float ox9RayStart(const float3 &origin)
{
	const float len = sqrtf(origin.x * origin.x + origin.y * origin.y + origin.z * origin.z);
	return OX9_RAY_START * fmaxf(1.0f, len);
}

/* Is there a scene (params.top), are there irradiance cache records (params.amb_top)? */
static __forceinline__ __device__ bool ox9HasTop() { return params.top != 0ull; }
static __forceinline__ __device__ bool ox9HasAmbTop() { return params.amb_top != 0ull; }

/* ---- Atomics (the old value is returned) ---- */

static __forceinline__ __device__ unsigned int ox9AtomicAdd(unsigned int *p, unsigned int v) { return atomicAdd(p, v); }
static __forceinline__ __device__ int ox9AtomicAdd(int *p, int v) { return atomicAdd(p, v); }
static __forceinline__ __device__ unsigned int ox9AtomicOr(unsigned int *p, unsigned int v) { return atomicOr(p, v); }

/* Add a nonzero key to the open-addressing hash table keys (mask + 1
 * slots, zero when empty): true if this call added it, false if it was
 * there or the table is full. */
static __forceinline__ __device__ bool ox9InsertKey(ox9_u64 *keys, unsigned int mask, ox9_u64 key)
{
	unsigned int slot = (unsigned int)(key ^ (key >> 32)) & mask;
	for (int k = 0; k < 64; k++) {
		const unsigned long long old = atomicCAS(&keys[slot], 0ull, key);
		if (old == 0ull)
			return true;
		if (old == key)
			return false;
		slot = (slot + 1u) & mask;
	}
	return false;
}

/* ---- Exceptions ---- */

/* Record the first exception of a launch without its launch index: for
 * code outside the inlined trace path (non-inlined functions may not call
 * optixGetLaunchIndex(), and OptiX would inline them again). */
static __forceinline__ __device__ void ox9RecordExceptionAnywhere(int code)
{
	if (atomicAdd(&params.error->count, 1) == 0) {
		params.error->code = code;
		params.error->index[0] = params.error->index[1] = params.error->index[2] = 0xffffffffu;
	}
}

/* Record the first exception of a launch for the host to report. */
static __forceinline__ __device__ void ox9RecordException(int code)
{
	if (atomicAdd(&params.error->count, 1) == 0) {
		const uint3 idx = optixGetLaunchIndex();
		params.error->code = code;
		params.error->index[0] = idx.x;
		params.error->index[1] = idx.y;
		params.error->index[2] = idx.z;
	}
}

#endif
