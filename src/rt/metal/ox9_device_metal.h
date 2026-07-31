/*
 *  ox9_device_metal.h - what ox9_device.h gives the GPU programs, on Metal.
 *
 *  ox9_rtrace.metal compiles the CUDA device code of src/rt/optix9 as
 *  Metal Shading Language. This header is included inside struct Ox9Dev
 *  (see ox9_rtrace.metal), whose members are the launch parameters (pp,
 *  read through the params macro), the launch index and the transform of
 *  the hit being reported, so the code reads them as it reads OptiX
 *  built-ins. The file-scope part (types, math, double emulation) is in
 *  ox9_metal_prelude.h.
 */

#pragma once

/* Constants of l_rand(), exact as the CPU's doubles */
#define OX9_REAL_E		ox9_ratio(271828182845904l, 100000000000000l)
#define OX9_REAL_PI_4	ox9_ratio(785398163397447l, 1000000000000000l)

/* ---- Launch parameters and index ---- */

#define params (*pp)

static __forceinline__ __device__ bool ox9HasTop() { return !is_null_instance_acceleration_structure(params.top); }
static __forceinline__ __device__ bool ox9HasAmbTop() { return !is_null_instance_acceleration_structure(params.amb_top); }

/* Safe ray start distance for an origin (legacy ray_start()). */
static __forceinline__ __device__ float ox9RayStart(const OX9_THREAD float3 &origin)
{
	const float len = sqrtf(origin.x * origin.x + origin.y * origin.y + origin.z * origin.z);
	return OX9_RAY_START * fmaxf(1.0f, len);
}

/* ---- Atomics (the old value is returned) ---- */

static __forceinline__ __device__ unsigned int ox9AtomicAdd(device unsigned int *p, unsigned int v)
{
	return atomic_fetch_add_explicit((device atomic_uint *)p, v, memory_order_relaxed);
}
static __forceinline__ __device__ int ox9AtomicAdd(device int *p, int v)
{
	return atomic_fetch_add_explicit((device atomic_int *)p, v, memory_order_relaxed);
}
static __forceinline__ __device__ unsigned int ox9AtomicOr(device unsigned int *p, unsigned int v)
{
	return atomic_fetch_or_explicit((device atomic_uint *)p, v, memory_order_relaxed);
}

/* Add a nonzero key to the open-addressing hash table keys (mask + 1
 * slots, zero when empty): true if this call added it, false if it was
 * there or the table is full.
 *
 * Metal has no 64-bit compare-and-swap, so a slot is claimed by its high
 * word and then given its low word, each with a 32-bit atomic. Both words
 * get one bit set so that neither is zero once written (62 bits of key
 * remain). A lookup that finds the high word claimed but the low word not
 * yet written takes the slot for another key and goes on: the cell may
 * then be asked for twice, which makes one more request, never one less. */
static __forceinline__ __device__ bool ox9InsertKey(device ox9_u64 *keys, unsigned int mask, ox9_u64 key)
{
	unsigned int slot = (unsigned int)(key ^ (key >> 32)) & mask;
	const unsigned int lo = (unsigned int)key | 1u, hi = (unsigned int)(key >> 32) | 0x80000000u;
	for (int k = 0; k < 64; k++) {
		device atomic_uint *w = (device atomic_uint *)&keys[slot];	/* w[0] low word, w[1] high */
		unsigned int expected = 0u;
		if (atomic_compare_exchange_weak_explicit(&w[1], &expected, hi, memory_order_relaxed, memory_order_relaxed)) {
			atomic_store_explicit(&w[0], lo, memory_order_relaxed);
			return true;
		}
		if (expected == 0u) {	/* spurious failure: try the slot again */
			k--;
			continue;
		}
		if (expected == hi && atomic_load_explicit(&w[0], memory_order_relaxed) == lo)
			return false;
		slot = (slot + 1u) & mask;
	}
	return false;
}

/* ---- Exceptions ---- */

/* Record the first exception of a launch without its launch index. */
static __forceinline__ __device__ void ox9RecordExceptionAnywhere(int code)
{
	if (ox9AtomicAdd(&params.error->count, 1) == 0) {
		params.error->code = code;
		params.error->index[0] = params.error->index[1] = params.error->index[2] = 0xffffffffu;
	}
}

/* Record the first exception of a launch for the host to report. */
static __forceinline__ __device__ void ox9RecordException(int code)
{
	if (ox9AtomicAdd(&params.error->count, 1) == 0) {
		params.error->code = code;
		params.error->index[0] = launch_index.x;
		params.error->index[1] = launch_index.y;
		params.error->index[2] = launch_index.z;
	}
}
