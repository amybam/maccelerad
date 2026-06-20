/*
 *  ox9.h - the GPU backend interface: context, device buffers,
 *  acceleration structures, the ray-tracing pipeline and launches.
 *
 *  The host code of the GPU tools (ox9_scene.c, ox9_ambient.c and the
 *  drivers ox9_rtrace.c, ox9_rpict.c, ox9_rcontrib.c) uses only this
 *  interface. Each backend implements it:
 *    OptiX 7+	ox9_context.c (ACCELERAD_GPU=OPTIX9)
 *    Metal		../metal/ox9_metal.m (ACCELERAD_GPU=METAL)
 *
 *  All errors go through Radiance's error(), so a failed GPU call stops the
 *  program with a message instead of producing silent wrong output.
 */

#pragma once

#include <stddef.h>
#include <time.h>

#include "ox9_params.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Context ---- */

typedef struct {
	char device_name[256];
	char api_name[64];			/* "OptiX 9.0.0", "Metal" */
	unsigned int max_trace_depth;	/* the backend's recursion limit (OptiX); ray trees are
								 * walked iteratively, so only ox9TraceDepth() reads it */
	double t_create;			/* wall-clock seconds, reported with -gv 1 */
	double t_start;				/* when context creation began */
	double t_modules;			/* GPU program compile/load and pipeline link */
	double t_launches;			/* launches until the results are back */
	unsigned int launches;
	void *impl;					/* backend state */
} Ox9Context;

double ox9Seconds(void);

void ox9CreateContext(Ox9Context *ctx);
void ox9DestroyContext(Ox9Context *ctx);
void ox9PrintDeviceInfo(const Ox9Context *ctx);

/* ---- Device buffers ----
 * ptr is the buffer's GPU address, for the pointers in Ox9LaunchParams
 * (CUdeviceptr; a Metal buffer's gpuAddress). It may be offset like a
 * pointer. Every buffer is created from the one context. */

typedef struct {
	Ox9DevPtr ptr;
	size_t elem_size;
	size_t count;
	void *impl;					/* backend state */
} Ox9Buffer;

void ox9BufferCreate(Ox9Buffer *buf, size_t elem_size, size_t count);
void ox9BufferUpload(Ox9Buffer *buf, const void *host);	/* the whole buffer */
void ox9BufferDownload(const Ox9Buffer *buf, void *host);
void ox9BufferClear(Ox9Buffer *buf);
void ox9BufferFree(Ox9Buffer *buf);
/* Part of a buffer: bytes at byte offset off. */
void ox9BufferWrite(Ox9Buffer *buf, size_t off, const void *host, size_t bytes);
void ox9BufferRead(const Ox9Buffer *buf, size_t off, void *host, size_t bytes);
/* GPU to GPU. */
void ox9BufferCopy(Ox9Buffer *dst, size_t dst_off, const Ox9Buffer *src, size_t src_off, size_t bytes);

/* ---- Acceleration structures ----
 * Geometry structures hold triangles or custom primitives (bounding boxes)
 * of one geometry set; an instance structure places them. Primitive
 * indices seen by the device code are global: the index in the whole
 * index or bounding box buffer (first + local index). */

typedef struct {
	Ox9Handle handle;			/* for Ox9LaunchParams (top, amb_top); 0 for none */
	void *impl;					/* backend state */
} Ox9Accel;

/* Triangles count triangles of indices (uint3), from triangle first on, over vertices (float3). */
void ox9AccelTriangles(Ox9Context *ctx, Ox9Accel *out, const Ox9Buffer *vertices,
	const Ox9Buffer *indices, size_t first, size_t count);
/* Custom primitives: count boxes of aabbs (Ox9Aabb), from box first on. */
void ox9AccelCustom(Ox9Context *ctx, Ox9Accel *out, const Ox9Buffer *aabbs, size_t first, size_t count);

/* Kinds of geometry, the hit group record (OptiX) or intersection function
 * (Metal) of an instance. */
#define OX9_KIND_TRIANGLES	0
#define OX9_KIND_CUSTOM		1
/* Irradiance cache records are custom primitives traced on their own with
 * OX9_SBT_AMBIENT (ox9_params.h): their instance has kind OX9_KIND_CUSTOM. */

typedef struct {
	float transform[12];		/* local to world, row-major 3x4 (OptixInstance.transform) */
	unsigned int id;			/* instance ID: index into Ox9LaunchParams.instances */
	unsigned int kind;			/* OX9_KIND_* */
	const Ox9Accel *child;		/* geometry structure */
} Ox9InstanceDesc;

void ox9AccelInstances(Ox9Context *ctx, Ox9Accel *out, const Ox9InstanceDesc *inst, unsigned int count);
/* Ox9LaunchParams.top_prim_first for an instance structure: 0 where the
 * backend applies each geometry's first primitive itself (OptiX). */
Ox9DevPtr ox9AccelPrimFirst(const Ox9Accel *ias);
void ox9AccelFree(Ox9Accel *accel);

/* ---- The ray-tracing pipeline ----
 * One pipeline (ox9_rtrace.cu, ox9_rtrace.metal) serves rtrace, rpict
 * and rcontrib; Ox9LaunchParams says what each launch does. */

typedef struct {
	Ox9Context *ctx;
	void *impl;					/* backend state */
} Ox9Pipeline;

void ox9TracePipeline(Ox9Context *ctx, Ox9Pipeline *pipe);
void ox9PipelineDestroy(Ox9Pipeline *pipe);

/* Upload params, launch width x height x depth threads, wait, and report
 * any device exception as an error. */
void ox9Launch(Ox9Pipeline *pipe, Ox9LaunchParams *params, unsigned int width, unsigned int height, unsigned int depth);

/* Name of an exception code (Ox9ErrorRecord.code): OX9_EXC_* (ox9_util.c)
 * or else the backend's own (ox9BackendExceptionName(), NULL if unknown). */
const char *ox9ExceptionName(int code);
const char *ox9BackendExceptionName(int code);

/* ---- Misc (ox9_util.c) ---- */

/* Convert a Radiance double[3] (NULL gives zero) to a float3. */
float3 make_float3_host(const double *v);

/* Trace depth for Radiance's -lr setting: |lr| + 1 for the primary ray,
 * or the backend limit when lr is 0 (no limit). */
unsigned int ox9TraceDepth(const Ox9Context *ctx, int lr);

/* Report the first exception of a launch (an Ox9ErrorRecord read back from
 * the device) as an error; does nothing if there was none. */
void ox9ReportExceptions(const Ox9ErrorRecord *err);

#ifdef __cplusplus
}
#endif
