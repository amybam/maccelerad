/*
 *  ox9_metal.m - the Metal backend of ox9.h (Apple silicon): context,
 *  buffers, acceleration structures, the compute pipeline and launches.
 *
 *  The device code is the same ox9_radiance.cuh and ox9_bsdf.cuh that the
 *  OptiX backend compiles with CUDA, compiled by Metal from source when a
 *  program starts (ox9_rtrace.metal; see ox9_device_metal.h). Rays are
 *  traced with intersection queries, so the custom primitive and irradiance
 *  cache intersection code runs inside the kernel: there are no intersection
 *  function tables. Buffers live in unified memory (shared storage), so
 *  uploads and downloads are memcpy() after the GPU is idle.
 *
 *  Compiled with ARC (-fobjc-arc). Metal objects kept in the C structs of
 *  ox9.h are retained with CFBridgingRetain() and released with
 *  CFBridgingRelease().
 */

#include "accelerad_copyright.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rtio.h"
#include "paths.h"		/* R_OK for getpath() */
#include "rterror.h"

#include "ox9.h"

extern int optix_verbosity;	/* -gv, defined in renderopts.c */

static char ox9_msg[4096];

/* ---- Context ---- */

typedef struct {
	CFTypeRef device;			/* id<MTLDevice> */
	CFTypeRef queue;			/* id<MTLCommandQueue> */
	CFTypeRef resources;		/* NSMutableSet of every live buffer and acceleration structure */
	Ox9Buffer error;			/* Ox9ErrorRecord, cleared before each launch */
	int hw_raytracing;			/* Apple GPU family 9 (M3 and later): ray tracing in hardware */
} Ox9MetalContext;

/* Buffers and acceleration structures have no context argument in ox9.h:
 * there is one context at a time. */
static Ox9Context *current;

static Ox9MetalContext *mctx(void)
{
	if (!current || !current->impl)
		error(INTERNAL, "GPU buffer used without a GPU context");
	return (Ox9MetalContext *)current->impl;
}

static id<MTLDevice> mdevice(void) { return (__bridge id<MTLDevice>)mctx()->device; }
static id<MTLCommandQueue> mqueue(void) { return (__bridge id<MTLCommandQueue>)mctx()->queue; }
static NSMutableSet *mresources(void) { return (__bridge NSMutableSet *)mctx()->resources; }

static void checkCommandBuffer(id<MTLCommandBuffer> cb, const char *what)
{
	if (cb.status == MTLCommandBufferStatusError) {
		snprintf(ox9_msg, sizeof(ox9_msg), "Metal %s failed: %s", what,
			cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
		error(INTERNAL, ox9_msg);
	}
}

void ox9CreateContext(Ox9Context *ctx)
{
	Ox9MetalContext *x;
	id<MTLDevice> device;

	if (current)
		error(INTERNAL, "only one GPU context at a time");
	memset(ctx, 0, sizeof(*ctx));
	ctx->t_start = ox9Seconds();
	@autoreleasepool {
		device = MTLCreateSystemDefaultDevice();
		if (!device)
			error(USER, "no Metal GPU found (use -g- to run on the CPU)");
		if (!device.supportsRaytracing)
			error(USER, "this GPU has no Metal ray tracing support (use -g- to run on the CPU)");
		if (![device supportsFamily:MTLGPUFamilyMetal3])
			error(USER, "this GPU does not support Metal 3 (use -g- to run on the CPU)");
		if ((x = (Ox9MetalContext *)calloc(1, sizeof(Ox9MetalContext))) == NULL)
			error(SYSTEM, "out of memory creating the GPU context");
		x->device = CFBridgingRetain(device);
		x->queue = CFBridgingRetain([device newCommandQueue]);
		x->resources = CFBridgingRetain([NSMutableSet set]);
		x->hw_raytracing = [device supportsFamily:MTLGPUFamilyApple9];
		ctx->impl = x;
		current = ctx;
		strncpy(ctx->device_name, device.name.UTF8String, sizeof(ctx->device_name) - 1);
		snprintf(ctx->api_name, sizeof(ctx->api_name), "Metal");
		ctx->max_trace_depth = 31u;	/* ray trees are walked iteratively: no recursion limit */
		ox9BufferCreate(&x->error, sizeof(Ox9ErrorRecord), 1u);
	}
	ctx->t_create = ox9Seconds() - ctx->t_start;
	if (optix_verbosity > 0)
		ox9PrintDeviceInfo(ctx);
}

void ox9DestroyContext(Ox9Context *ctx)
{
	Ox9MetalContext *x = (Ox9MetalContext *)ctx->impl;
	if (optix_verbosity > 0 && ctx->t_start > 0.0) {
		const double total = ox9Seconds() - ctx->t_start;
		snprintf(ox9_msg, sizeof(ox9_msg),
			"GPU time: %.3f s = context %.3f s + GPU programs %.3f s + %u launch(es) %.3f s + scene, transfers and host %.3f s\n",
			total, ctx->t_create, ctx->t_modules, ctx->launches, ctx->t_launches,
			total - ctx->t_create - ctx->t_modules - ctx->t_launches);
		if (erract[WARNING].pf)
			(*erract[WARNING].pf)(ox9_msg);
	}
	if (x) {
		@autoreleasepool {
			ox9BufferFree(&x->error);
			if (x->resources) CFBridgingRelease(x->resources);
			if (x->queue) CFBridgingRelease(x->queue);
			if (x->device) CFBridgingRelease(x->device);
		}
		free(x);
	}
	if (current == ctx)
		current = NULL;
	memset(ctx, 0, sizeof(*ctx));
}

void ox9PrintDeviceInfo(const Ox9Context *ctx)
{
	const Ox9MetalContext *x = (const Ox9MetalContext *)ctx->impl;
	if (!erract[WARNING].pf)
		return;
	snprintf(ox9_msg, sizeof(ox9_msg), "Metal on %s, ray tracing in %s\n", ctx->device_name,
		x->hw_raytracing ? "hardware" : "GPU compute (no ray tracing hardware)");
	(*erract[WARNING].pf)(ox9_msg);
}

/* ---- Buffers ---- */

void ox9BufferCreate(Ox9Buffer *buf, size_t elem_size, size_t count)
{
	memset(buf, 0, sizeof(*buf));
	buf->elem_size = elem_size;
	buf->count = count;
	if (!(elem_size * count))
		return;
	@autoreleasepool {
		id<MTLBuffer> b = [mdevice() newBufferWithLength:elem_size * count
			options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
		if (!b) {
			snprintf(ox9_msg, sizeof(ox9_msg), "cannot allocate %lu bytes of GPU memory",
				(unsigned long)(elem_size * count));
			error(SYSTEM, ox9_msg);
		}
		[mresources() addObject:b];
		buf->ptr = b.gpuAddress;
		buf->impl = (void *)CFBridgingRetain(b);
	}
}

static void *contents(const Ox9Buffer *buf)
{
	return buf->impl ? ((__bridge id<MTLBuffer>)buf->impl).contents : NULL;
}

void ox9BufferUpload(Ox9Buffer *buf, const void *host)
{
	if (buf->elem_size * buf->count)
		memcpy(contents(buf), host, buf->elem_size * buf->count);
}

void ox9BufferDownload(const Ox9Buffer *buf, void *host)
{
	if (buf->elem_size * buf->count)
		memcpy(host, contents(buf), buf->elem_size * buf->count);
}

void ox9BufferClear(Ox9Buffer *buf)
{
	if (buf->elem_size * buf->count)
		memset(contents(buf), 0, buf->elem_size * buf->count);
}

void ox9BufferWrite(Ox9Buffer *buf, size_t off, const void *host, size_t bytes)
{
	if (off + bytes > buf->elem_size * buf->count)
		error(INTERNAL, "write past the end of a GPU buffer");
	if (bytes)
		memcpy((char *)contents(buf) + off, host, bytes);
}

void ox9BufferRead(const Ox9Buffer *buf, size_t off, void *host, size_t bytes)
{
	if (off + bytes > buf->elem_size * buf->count)
		error(INTERNAL, "read past the end of a GPU buffer");
	if (bytes)
		memcpy(host, (const char *)contents(buf) + off, bytes);
}

void ox9BufferCopy(Ox9Buffer *dst, size_t dst_off, const Ox9Buffer *src, size_t src_off, size_t bytes)
{
	if (dst_off + bytes > dst->elem_size * dst->count || src_off + bytes > src->elem_size * src->count)
		error(INTERNAL, "copy past the end of a GPU buffer");
	if (bytes)
		memmove((char *)contents(dst) + dst_off, (const char *)contents(src) + src_off, bytes);
}

void ox9BufferFree(Ox9Buffer *buf)
{
	if (buf->impl) {
		@autoreleasepool {
			id<MTLBuffer> b = (id<MTLBuffer>)CFBridgingRelease(buf->impl);
			if (current && current->impl)
				[mresources() removeObject:b];
		}
	}
	memset(buf, 0, sizeof(*buf));
}

/* ---- Acceleration structures ---- */

typedef struct {
	CFTypeRef accel;			/* id<MTLAccelerationStructure> */
	unsigned int first;			/* geometry: global index of its first primitive */
	Ox9Buffer prim_first;		/* instances: first of each instance's geometry, by instance index */
	CFTypeRef children;			/* instances: NSArray of the geometry structures */
} Ox9MetalAccel;

static void buildAccel(MTLAccelerationStructureDescriptor *desc, Ox9Accel *out, Ox9MetalAccel *a)
{
	id<MTLDevice> device = mdevice();
	MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:desc];
	id<MTLAccelerationStructure> accel = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
	id<MTLBuffer> scratch = [device newBufferWithLength:sizes.buildScratchBufferSize ? sizes.buildScratchBufferSize : 16
		options:MTLResourceStorageModePrivate];
	id<MTLCommandBuffer> cb;
	id<MTLAccelerationStructureCommandEncoder> enc;

	if (!accel || !scratch)
		error(SYSTEM, "cannot allocate GPU memory for an acceleration structure");
	cb = [mqueue() commandBuffer];
	enc = [cb accelerationStructureCommandEncoder];
	[enc buildAccelerationStructure:accel descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
	[enc endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	checkCommandBuffer(cb, "acceleration structure build");
	[mresources() addObject:accel];
	a->accel = CFBridgingRetain(accel);
	out->handle = accel.gpuResourceID._impl;
	out->impl = a;
}

static Ox9MetalAccel *newAccel(void)
{
	Ox9MetalAccel *a = (Ox9MetalAccel *)calloc(1, sizeof(Ox9MetalAccel));
	if (!a)
		error(SYSTEM, "out of memory building an acceleration structure");
	return a;
}

/* Metal's triangle test is not watertight: a ray through an edge shared by
 * two triangles can miss both, and Radiance aims shadow rays at the centers
 * of polygon sources, which lie on the diagonal of their triangles. So the
 * acceleration structure is built from copies of the triangles enlarged
 * about their centroids by this fraction, which overlap their neighbours;
 * the shaders keep reading the exact vertices (params.vertices). Set
 * ACCELERAD_METAL_DILATE to try another value. */
#define OX9_DILATE	1e-6

void ox9AccelTriangles(Ox9Context *ctx, Ox9Accel *out, const Ox9Buffer *vertices,
	const Ox9Buffer *indices, size_t first, size_t count)
{
	(void)ctx;
	memset(out, 0, sizeof(*out));
	if (!count)
		return;
	@autoreleasepool {
		MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
		MTLPrimitiveAccelerationStructureDescriptor *desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
		Ox9MetalAccel *a = newAccel();
		const float3 *v = (const float3 *)contents(vertices);
		const unsigned int *ix = (const unsigned int *)contents(indices) + 3 * first;
		const char *env = getenv("ACCELERAD_METAL_DILATE");
		const double grow = 1.0 + (env ? atof(env) : OX9_DILATE);
		id<MTLBuffer> tri = [mdevice() newBufferWithLength:count * 3 * sizeof(float3) options:MTLResourceStorageModeShared];
		float3 *w = (float3 *)tri.contents;
		size_t i;
		int k;
		if (!tri)
			error(SYSTEM, "out of memory building an acceleration structure");
		for (i = 0; i < count; i++) {
			const float3 *p[3] = { &v[ix[3 * i]], &v[ix[3 * i + 1]], &v[ix[3 * i + 2]] };
			const double cx = ((double)p[0]->x + p[1]->x + p[2]->x) / 3.0;
			const double cy = ((double)p[0]->y + p[1]->y + p[2]->y) / 3.0;
			const double cz = ((double)p[0]->z + p[1]->z + p[2]->z) / 3.0;
			for (k = 0; k < 3; k++) {
				w[3 * i + k].x = (float)(cx + (p[k]->x - cx) * grow);
				w[3 * i + k].y = (float)(cy + (p[k]->y - cy) * grow);
				w[3 * i + k].z = (float)(cz + (p[k]->z - cz) * grow);
			}
		}
		g.vertexBuffer = tri;	/* read by the build only */
		g.vertexBufferOffset = 0;
		g.vertexStride = sizeof(float3);
		g.vertexFormat = MTLAttributeFormatFloat3;
		g.indexBuffer = nil;
		g.triangleCount = count;
		g.opaque = YES;
		g.intersectionFunctionTableOffset = 0;
		desc.geometryDescriptors = @[ g ];
		desc.usage = MTLAccelerationStructureUsageNone;	/* fast trace */
		a->first = (unsigned int)first;
		buildAccel(desc, out, a);
	}
}

void ox9AccelCustom(Ox9Context *ctx, Ox9Accel *out, const Ox9Buffer *aabbs, size_t first, size_t count)
{
	(void)ctx;
	memset(out, 0, sizeof(*out));
	if (!count)
		return;
	@autoreleasepool {
		MTLAccelerationStructureBoundingBoxGeometryDescriptor *g = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
		MTLPrimitiveAccelerationStructureDescriptor *desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
		Ox9MetalAccel *a = newAccel();
		g.boundingBoxBuffer = (__bridge id<MTLBuffer>)aabbs->impl;
		g.boundingBoxBufferOffset = first * sizeof(Ox9Aabb);
		g.boundingBoxStride = sizeof(Ox9Aabb);	/* MTLAxisAlignedBoundingBox: min then max, packed floats */
		g.boundingBoxCount = count;
		g.opaque = NO;
		g.intersectionFunctionTableOffset = 0;
		desc.geometryDescriptors = @[ g ];
		a->first = (unsigned int)first;
		buildAccel(desc, out, a);
	}
}

void ox9AccelInstances(Ox9Context *ctx, Ox9Accel *out, const Ox9InstanceDesc *inst, unsigned int count)
{
	(void)ctx;
	memset(out, 0, sizeof(*out));
	@autoreleasepool {
		NSMutableArray *children = [NSMutableArray array];
		NSMapTable *index = [NSMapTable strongToStrongObjectsMapTable];
		MTLAccelerationStructureUserIDInstanceDescriptor *descs;
		unsigned int *firsts;
		unsigned int i, n = 0u;

		descs = (MTLAccelerationStructureUserIDInstanceDescriptor *)calloc(count + 1u, sizeof(*descs));
		firsts = (unsigned int *)calloc(count + 1u, sizeof(unsigned int));
		if (!descs || !firsts)
			error(SYSTEM, "out of memory building an acceleration structure");
		for (i = 0u; i < count; i++) {
			const Ox9MetalAccel *c = inst[i].child ? (const Ox9MetalAccel *)inst[i].child->impl : NULL;
			MTLAccelerationStructureUserIDInstanceDescriptor *d;
			id<MTLAccelerationStructure> child;
			NSNumber *k;
			int col;
			if (!c || !c->accel)
				continue;
			child = (__bridge id<MTLAccelerationStructure>)c->accel;
			if ((k = [index objectForKey:child]) == nil) {
				k = @(children.count);
				[index setObject:k forKey:child];
				[children addObject:child];
			}
			d = &descs[n];
			for (col = 0; col < 4; col++) {	/* row-major 3x4 to columns */
				d->transformationMatrix.columns[col].elements[0] = inst[i].transform[col];
				d->transformationMatrix.columns[col].elements[1] = inst[i].transform[4 + col];
				d->transformationMatrix.columns[col].elements[2] = inst[i].transform[8 + col];
			}
			d->options = MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
			if (inst[i].kind == OX9_KIND_TRIANGLES)
				d->options |= MTLAccelerationStructureInstanceOptionOpaque;
			else
				d->options |= MTLAccelerationStructureInstanceOptionNonOpaque;
			d->mask = 0xffu;
			d->intersectionFunctionTableOffset = inst[i].kind;
			d->accelerationStructureIndex = k.unsignedIntValue;
			d->userID = inst[i].id;
			firsts[n] = c->first;
			n++;
		}
		if (n) {
			MTLInstanceAccelerationStructureDescriptor *desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
			Ox9MetalAccel *a = newAccel();
			id<MTLBuffer> db = [mdevice() newBufferWithBytes:descs length:n * sizeof(*descs)
				options:MTLResourceStorageModeShared];
			desc.instancedAccelerationStructures = children;
			desc.instanceCount = n;
			desc.instanceDescriptorBuffer = db;
			desc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
			ox9BufferCreate(&a->prim_first, sizeof(unsigned int), n);
			ox9BufferUpload(&a->prim_first, firsts);
			a->children = CFBridgingRetain(children);
			buildAccel(desc, out, a);
		}
		free(descs);
		free(firsts);
	}
}

Ox9DevPtr ox9AccelPrimFirst(const Ox9Accel *ias)
{
	const Ox9MetalAccel *a = (const Ox9MetalAccel *)ias->impl;
	return a ? a->prim_first.ptr : 0;
}

void ox9AccelFree(Ox9Accel *accel)
{
	Ox9MetalAccel *a = (Ox9MetalAccel *)accel->impl;
	if (a) {
		@autoreleasepool {
			if (a->accel) {
				id<MTLAccelerationStructure> s = (id<MTLAccelerationStructure>)CFBridgingRelease(a->accel);
				if (current && current->impl)
					[mresources() removeObject:s];
			}
			if (a->children)
				CFBridgingRelease(a->children);
			ox9BufferFree(&a->prim_first);
		}
		free(a);
	}
	memset(accel, 0, sizeof(*accel));
}

/* ---- Pipeline ---- */

typedef struct {
	CFTypeRef state;			/* id<MTLComputePipelineState> */
} Ox9MetalPipeline;

/* Read a device source file from RAYPATH with its #include "..." lines
 * replaced by the files they name (the runtime compiler has no include
 * path). Files with #pragma once are included once. */
static void appendSource(NSMutableString *out, NSMutableSet *done, const char *name, int depth)
{
	char *fp, path[1024];
	NSString *text;
	NSError *err = nil;

	if (depth > 16)
		error(INTERNAL, "GPU program includes nested too deeply");
	fp = getpath((char *)name, getenv("RAYPATH"), R_OK);
	if (!fp) {
		snprintf(ox9_msg, sizeof(ox9_msg), "GPU program %s not found in RAYPATH (add Accelerad's lib folder to RAYPATH)", name);
		error(SYSTEM, ox9_msg);
	}
	strncpy(path, fp, sizeof(path) - 1);
	path[sizeof(path) - 1] = '\0';
	text = [NSString stringWithContentsOfFile:@(path) encoding:NSUTF8StringEncoding error:&err];
	if (!text) {
		snprintf(ox9_msg, sizeof(ox9_msg), "cannot read GPU program %s", path);
		error(SYSTEM, ox9_msg);
	}
	if ([text rangeOfString:@"#pragma once"].location != NSNotFound) {
		if ([done containsObject:@(name)])
			return;
		[done addObject:@(name)];
	}
	[out appendFormat:@"#line 1 \"%s\"\n", name];
	__block unsigned int line = 0;
	[text enumerateLinesUsingBlock:^(NSString *l, BOOL *stop) {
		NSString *t = [l stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
		line++;
		if ([t isEqualToString:@"#pragma once"])
			return;		/* handled here; a warning in the flattened source */
		if ([t hasPrefix:@"#include \""]) {
			NSRange q = [t rangeOfString:@"\"" options:0 range:NSMakeRange(10, t.length - 10)];
			if (q.location != NSNotFound) {
				NSString *inc = [t substringWithRange:NSMakeRange(10, q.location - 10)];
				appendSource(out, done, inc.UTF8String, depth + 1);
				[out appendFormat:@"#line %u \"%s\"\n", line + 1, name];
				return;
			}
		}
		[out appendString:l];
		[out appendString:@"\n"];
	}];
}

void ox9TracePipeline(Ox9Context *ctx, Ox9Pipeline *pipe)
{
	Ox9MetalPipeline *p;
	const double t = ox9Seconds();

	if ((p = (Ox9MetalPipeline *)calloc(1, sizeof(Ox9MetalPipeline))) == NULL)
		error(SYSTEM, "out of memory creating the GPU pipeline");
	pipe->ctx = ctx;
	pipe->impl = p;
	@autoreleasepool {
		NSMutableString *source = [NSMutableString string];
		MTLCompileOptions *options = [MTLCompileOptions new];
		id<MTLComputePipelineState> state;
		const char *dump = getenv("ACCELERAD_METAL_DUMP");	/* write the flattened source here */

		appendSource(source, [NSMutableSet set], "ox9_rtrace.metal", 0);
		if (dump && *dump)
			[source writeToFile:@(dump) atomically:NO encoding:NSUTF8StringEncoding error:nil];
		options.languageVersion = MTLLanguageVersion3_1;
		if (@available(macOS 15.0, *))
			options.mathMode = MTLMathModeFast;
		else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
			options.fastMathEnabled = YES;	/* macOS 14 */
#pragma clang diagnostic pop
		}
		options.preprocessorMacros = @{	/* layout checks */
			@"OX9_HOST_PARAMS_SIZE" : @(sizeof(Ox9LaunchParams)),
			@"OX9_HOST_RAYDATA_SIZE" : @(sizeof(Ox9RayData)),
			@"OX9_HOST_OBJECT_SIZE" : @(sizeof(Ox9Object)),
			@"OX9_HOST_MATERIAL_SIZE" : @(sizeof(Ox9Material)),
			@"OX9_HOST_SOURCE_SIZE" : @(sizeof(Ox9Source)),
			@"OX9_HOST_FUNCTION_SIZE" : @(sizeof(Ox9Function)),
			@"OX9_HOST_OP_SIZE" : @(sizeof(Ox9Op)),
			@"OX9_HOST_AMBRECORD_SIZE" : @(sizeof(Ox9AmbRecord)),
			@"OX9_HOST_AMBROW_SIZE" : @(sizeof(Ox9AmbRow)),
			@"OX9_HOST_DATA_SIZE" : @(sizeof(Ox9Data)),
			@"OX9_HOST_MOD_SIZE" : @(sizeof(Ox9Mod)),
			@"OX9_HOST_INSTANCE_SIZE" : @(sizeof(Ox9Instance)),
		};
		{	/* compile on another thread, to say so if it takes long */
			__block id<MTLLibrary> blib = nil;
			__block id<MTLComputePipelineState> bstate = nil;
			__block NSString *why = nil;
			dispatch_semaphore_t done = dispatch_semaphore_create(0);
			id<MTLDevice> dev = mdevice();
			dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
				NSError *e = nil;
				blib = [dev newLibraryWithSource:source options:options error:&e];
				if (!blib)
					why = [NSString stringWithFormat:@"cannot compile GPU program ox9_rtrace.metal:\n%@",
						e ? e.localizedDescription : @"unknown error"];
				else {
					id<MTLFunction> f = [blib newFunctionWithName:@"ox9_rtrace"];
					if (!f)
						why = @"GPU program ox9_rtrace.metal has no kernel ox9_rtrace";
					else if (!(bstate = [dev newComputePipelineStateWithFunction:f error:&e]))
						why = [NSString stringWithFormat:@"cannot create the GPU pipeline: %@",
							e ? e.localizedDescription : @"unknown error"];
				}
				dispatch_semaphore_signal(done);
			});
			if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC))) {
				if (erract[WARNING].pf)
					(*erract[WARNING].pf)("compiling GPU programs for this GPU; this happens once after an"
						" install or update and takes about a minute\n");
				dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
			}
			if (why) {
				snprintf(ox9_msg, sizeof(ox9_msg), "%s", why.UTF8String);
				error(INTERNAL, ox9_msg);
			}
			(void)blib;
			state = bstate;
		}
		p->state = CFBridgingRetain(state);
	}
	ctx->t_modules += ox9Seconds() - t;
}

void ox9PipelineDestroy(Ox9Pipeline *pipe)
{
	Ox9MetalPipeline *p = (Ox9MetalPipeline *)pipe->impl;
	if (p) {
		if (p->state) CFBridgingRelease(p->state);
		free(p);
	}
	memset(pipe, 0, sizeof(*pipe));
}

const char *ox9BackendExceptionName(int code)
{
	(void)code;
	return NULL;
}

/* Threads per launch command: macOS may stop a command buffer that keeps
 * the GPU busy for long, so launches are split into slices of rows, or of
 * columns for long rows, each waited for before the next (committing them
 * all at once ran 30% slower). ACCELERAD_METAL_SLICE sets another size. */
#define OX9_LAUNCH_SLICE	(1u << 20)

/* Threadgroup memory reserved per threadgroup (32 threads) that the kernel
 * does not use: it limits how many threads a GPU core runs at once. Each
 * thread spills its ray stack (Ox9Tracer, several KB), and with fewer
 * threads in flight those spills stay in the core's caches. Measured on an
 * M5 (rtrace -I, lights room): -ab 2 -aa 0 -ad 1024 on 10,000 sensors
 * 10.0 s without it, 10.4 s with 8 KB, 7.2 s with 12 KB, 6.1 s with 16 KB,
 * 8.0 s with 32 KB; -ab 3 -aa .1 on 100,000 sensors 32.7, 16.6, 18.9 and
 * 19.9 s. ACCELERAD_METAL_TGMEM sets another size, 0 none. */
#define OX9_TG_MEMORY	16384u

void ox9Launch(Ox9Pipeline *pipe, Ox9LaunchParams *params, unsigned int width, unsigned int height, unsigned int depth)
{
	Ox9MetalPipeline *p = (Ox9MetalPipeline *)pipe->impl;
	Ox9MetalContext *x = mctx();
	Ox9ErrorRecord err;
	double t;

	if (!p || !p->state)
		error(INTERNAL, "launch before the pipeline was created");
	if (!width || !height || !depth)
		return;

	t = ox9Seconds();
	params->error = (OX9_GLOBAL Ox9ErrorRecord *)x->error.ptr;
	ox9BufferClear(&x->error);
	@autoreleasepool {
		id<MTLComputePipelineState> state = (__bridge id<MTLComputePipelineState>)p->state;
		NSArray *resources = mresources().allObjects;
		const NSUInteger tg = state.threadExecutionWidth;
		const char *env = getenv("ACCELERAD_METAL_SLICE");
		const unsigned int slice = env && atoi(env) > 0 ? (unsigned int)atoi(env) : OX9_LAUNCH_SLICE;
		const char *tenv = getenv("ACCELERAD_METAL_TGMEM");
		NSUInteger tgmem = tenv ? (NSUInteger)(atoi(tenv) > 0 ? atoi(tenv) : 0) : OX9_TG_MEMORY;
		const unsigned int cols = width < slice ? width : slice;		/* threads per row of a slice */
		const unsigned int rows = width < slice ? slice / width : 1u;	/* rows per slice */
		unsigned int x0, y0, z;
		NSUInteger i, nres = resources.count;
		__unsafe_unretained id<MTLResource> *res =
			(__unsafe_unretained id<MTLResource> *)calloc(nres + 1, sizeof(id<MTLResource>));
		if (!res)
			error(SYSTEM, "out of memory in a GPU launch");
		for (i = 0; i < nres; i++)
			res[i] = resources[i];
		if (tgmem > mdevice().maxThreadgroupMemoryLength - state.staticThreadgroupMemoryLength)
			tgmem = mdevice().maxThreadgroupMemoryLength - state.staticThreadgroupMemoryLength;
		tgmem &= ~(NSUInteger)15;	/* a multiple of 16 bytes */
		for (z = 0u; z < depth; z++)
			for (y0 = 0u; y0 < height; y0 += rows)
				for (x0 = 0u; x0 < width; x0 += cols) {
					const unsigned int h = height - y0 < rows ? height - y0 : rows;
					const unsigned int w = width - x0 < cols ? width - x0 : cols;
					unsigned int origin[4] = { x0, y0, z, 0u };
					unsigned int dims[4] = { width, height, depth, 0u };
					id<MTLCommandBuffer> cb = [mqueue() commandBufferWithUnretainedReferences];	/* the context holds them */
					id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
					[enc setComputePipelineState:state];
					[enc setBytes:params length:sizeof(Ox9LaunchParams) atIndex:0];
					[enc setBytes:origin length:sizeof(origin) atIndex:1];
					[enc setBytes:dims length:sizeof(dims) atIndex:2];
					[enc useResources:res count:nres usage:MTLResourceUsageRead | MTLResourceUsageWrite];
					if (tgmem)
						[enc setThreadgroupMemoryLength:tgmem atIndex:0];
					[enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
					[enc endEncoding];
					[cb commit];
					[cb waitUntilCompleted];
					checkCommandBuffer(cb, "launch");
				}
		free(res);
	}
	pipe->ctx->t_launches += ox9Seconds() - t;
	pipe->ctx->launches++;

	ox9BufferDownload(&x->error, &err);
	ox9ReportExceptions(&err);
}
