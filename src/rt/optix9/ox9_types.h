/*
 *  ox9_types.h - types shared by the host code and the device code of
 *  every GPU backend (OptiX: C and CUDA; Metal: C, Objective-C and the
 *  Metal Shading Language).
 *
 *  The structs in ox9_params.h must have one layout in all of them:
 *    float3, uint3	12 bytes, 4-byte aligned (CUDA's vector types; on Metal
 *    				devices packed_float3 and packed_uint3, since MSL's
 *    				float3 is 16 bytes)
 *    Ox9Handle		64-bit: OptixTraversableHandle, or a Metal
 *    				acceleration structure's gpuResourceID
 *    OX9_GLOBAL	address space of pointers into GPU buffers (device on
 *    				Metal, nothing elsewhere)
 *    OX9_THREAD	address space of references and pointers to a thread's
 *    				own variables (thread on Metal, nothing elsewhere)
 *    ox9_u64, ox9_i64	64-bit integers
 *    ox9_f64		double (MSL has none: a 64-bit struct that converts the
 *    				bits to and from float)
 */

#pragma once

#if defined(__METAL_VERSION__)

/* Metal Shading Language: included by the .metal device code, which
 * defines float3 and uint3 as packed_float3 and packed_uint3 around this
 * header (see ox9_rtrace.metal). */
#define OX9_GLOBAL device
#define OX9_THREAD thread
/* ox9_u64, ox9_i64 and ox9_f64 (a struct that reads and writes the bits of
 * a double) are in ox9_metal_prelude.h */
typedef metal::raytracing::instance_acceleration_structure Ox9Handle;

#elif defined(ACCELERAD_METAL)

/* Host side of the Metal backend: plain C structs with CUDA's layout. */
#define OX9_GLOBAL
#define OX9_THREAD
typedef unsigned long long ox9_u64;
typedef long long ox9_i64;
typedef double ox9_f64;
typedef unsigned long long Ox9Handle;
typedef struct { float x, y, z; } float3;
typedef struct { unsigned int x, y, z; } uint3;

#else

/* OptiX: CUDA's vector types on the host and the device. */
#include <vector_types.h>	/* float3, uint3 */
#define OX9_GLOBAL
#define OX9_THREAD
typedef unsigned long long ox9_u64;
typedef long long ox9_i64;
typedef double ox9_f64;
typedef unsigned long long Ox9Handle;	/* OptixTraversableHandle */

#endif

/* A float3 in a GPU buffer, for references to one (packed on Metal). */
#if defined(__METAL_VERSION__)
typedef packed_float3 Ox9BufFloat3;
#else
typedef float3 Ox9BufFloat3;
#endif

/* Bounds of a custom primitive (OptixAabb's layout). */
typedef struct {
	float minX, minY, minZ;
	float maxX, maxY, maxZ;
} Ox9Aabb;

/* A GPU address as an integer (CUdeviceptr; a Metal buffer's gpuAddress). */
typedef ox9_u64 Ox9DevPtr;
