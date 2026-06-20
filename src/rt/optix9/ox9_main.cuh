/*
 *  ox9_main.cuh - the work of one launch index, for every backend: OptiX
 *  calls ox9LaunchIndex() from its ray generation program (ox9_rtrace.cu),
 *  Metal from its kernel (ox9_rtrace.metal).
 */

#pragma once

#include "ox9_radiance.cuh"

/* ---- Ray generation ---- */

/* Everything launch index idx of a launch of size dim does, for every
 * launch mode (params.amb_mode). */
static __device__ void ox9LaunchIndex(const uint3 idx, const uint3 dim)
{
	if (params.amb_mode == OX9_AMB_ROWS) {	/* row idx.x of record idx.y */
		if (idx.y < params.amb_todo_count)
			ox9AmbRowSums(idx.x, idx.y);
		return;
	}
	if (params.amb_mode == OX9_AMB_SSPLAN) {	/* -as: where record idx.x takes more samples */
		if (idx.x < params.amb_todo_count)
			ox9AmbSuperPlan(idx.x);
		return;
	}
	if (params.amb_mode == OX9_AMB_REDUCE) {	/* records from the row sums */
		if (idx.x < params.amb_todo_count)
			ox9AmbReduce(idx.x);
		return;
	}

	Ox9Tracer T;
	Ox9Ray root;
	OX9_GLOBAL Ox9RayData *ray = NULL;
	OX9_GLOBAL Ox9AmbSample *sample = NULL;
	unsigned int done = 0xffffffffu;	/* collect: bit index in params.amb_done */
	int reps = 0;		/* -as: more samples of this division, averaged into it */
	if (params.amb_mode == OX9_AMB_SSAMPLE) {
		if (idx.y >= params.amb_todo_count)
			return;
		const unsigned int ns2 = (unsigned int)(params.amb_ns * params.amb_ns);
		if (idx.x >= ns2)
			return;
		sample = &params.amb_samples[(size_t)idx.y * ns2 + idx.x];
		if ((reps = sample->nss) <= 0)
			return;
		T.rng.init(idx.y * ns2 + idx.x, params.seed ^ 0x5bd1e995u);	/* not the first sample's sequence */
		T.index = idx.y * ns2 + idx.x;
	} else if (params.amb_mode == OX9_AMB_SAMPLE) {	/* sample idx.x of record idx.y */
		if (idx.y >= params.amb_todo_count)
			return;
		const unsigned int ns2 = (unsigned int)(params.amb_ns * params.amb_ns);
		if (params.amb_collect && params.amb_done) {
			done = params.amb_done_base + idx.y * ns2 + idx.x;
			if (params.amb_done[done >> 5] & (1u << (done & 31u)))
				return;		/* found its records in an earlier round */
		}
		T.rng.init(idx.y * ns2 + idx.x, params.seed);
		T.index = idx.y * ns2 + idx.x;
		bool ok;
		if (!ox9AmbSampleRay(T, idx.y, idx.x, root, ok))
			return;
		sample = params.amb_collect ? NULL : &params.amb_samples[(size_t)idx.y * ns2 + idx.x];
		if (!ok) {
			if (sample) {
				sample->ok = 0;
				sample->v = make_float3(0.0f, 0.0f, 0.0f);
				sample->d = 0.0f;
				sample->p = params.amb_todo[idx.y].pos;
			}
			return;
		}
	} else {
		const unsigned int index = idx.y * dim.x + idx.x;
		if (index >= params.ray_count)
			return;
		if (params.amb_collect && params.amb_done) {
			done = index;
			if (params.amb_done[done >> 5] & (1u << (done & 31u)))
				return;		/* found its records in an earlier round */
		}
		ray = &params.rays[index];
		if (ray->dir.x == 0.0f && ray->dir.y == 0.0f && ray->dir.z == 0.0f) {	/* bogus ray: empty record */
			if (!params.amb_collect) {
				ray->val = make_float3(0.0f, 0.0f, 0.0f);
				ray->mirror = ray->val;
				ray->length = ray->mirrored_length = 0.0f;
				ray->hit_p = ray->hit_n = ray->hit_pert = ray->val;
				ray->hit_t = OX9_FHUGE;
				ray->hit_rod = ray->hit_u = ray->hit_v = 0.0f;
				ray->hit_obj = -1;
				ray->hit_flips = 0;
			}
			return;
		}
		T.rng.init(index, params.seed);
		T.index = index;
		root = ox9PrimaryRay(ray->origin, ray->dir, ray->max > OX9_FTINY ? ray->max : 0.0f, params.imm_irrad != 0);
	}

	for (int rep = 1; ; rep++) {	/* once, but for -as */
		if (reps) {			/* ambsample() with n = rep: no collision test */
			bool ok;
			if (!ox9AmbSampleRay(T, idx.y, idx.x, root, ok) || !ok)
				return;
		}
		ox9TraceRoot(T, root);
		if (params.amb_collect) {
			/* The tree does not depend on the records (a lookup ends its branch
			 * in collect launches) and records are only added, so a tree whose
			 * lookups all found records finds them in every later round. */
			if (!T.missed && !T.overflow && done != 0xffffffffu)
				ox9AtomicOr(&params.amb_done[done >> 5], 1u << (done & 31u));
			return;
		}

		if (reps) {		/* update the recorded value */
			const float zd = T.length;
			if (zd <= OX9_FTINY)
				return;
			if (zd * sample->d < 1.0f)	/* new/closer distance? */
				sample->d = 1.0f / zd;
			const float w = 1.0f / (rep + 1);
			sample->v = sample->v * (rep * w) + T.value * w;
			if (rep >= reps)
				return;
			continue;
		}
		if (sample) {	/* ambsample() */
			float zd = T.length;
			if (zd <= OX9_FTINY) {
				sample->ok = 0;
				sample->v = make_float3(0.0f, 0.0f, 0.0f);
				sample->d = 0.0f;
				sample->p = root.org;
				return;
			}
			sample->ok = 1;
			sample->v = T.value;
			sample->d = 1.0f / zd;
			const float zmax = 10.0f * params.cusize + 1000.0f;
			if (zd > zmax)
				zd = zmax;
			sample->p = root.org + root.dir * zd;
			return;
		}
		ray->val = T.value;
		ray->mirror = T.mirror;
		ray->length = T.length;
		ray->mirrored_length = T.length;	/* -oR: approximated by -oX (see OPTIX9_PORT.md) */
		ray->hit_p = T.hit_p;
		ray->hit_n = T.hit_n;
		ray->hit_pert = T.hit_pert;
		ray->hit_t = T.hit_t;
		ray->hit_rod = T.hit_rod;
		ray->hit_u = T.hit_u;
		ray->hit_v = T.hit_v;
		ray->hit_obj = T.hit_obj;
		ray->hit_flips = T.hit_flips;
		return;
	}
}
