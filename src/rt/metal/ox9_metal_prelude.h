/*
 *  ox9_metal_prelude.h - the CUDA vocabulary of the GPU programs in Metal
 *  Shading Language, at program scope: qualifiers, math function names,
 *  vector constructors, erf() and erfc(), and ox9_f64, the bits of a
 *  double in a buffer shared with the host.
 *
 *  MSL has no double, so the device code computes in float where the CUDA
 *  build uses double (ox9_rtrace.metal defines double as float). Buffers
 *  shared with the host keep their doubles; ox9_f64 converts.
 */

#pragma once

#include <metal_stdlib>
#include <metal_raytracing>

using namespace metal;
using namespace metal::raytracing;

/* ---- CUDA qualifiers ---- */

#define __device__
#define __forceinline__	__attribute__((always_inline))
/* __noinline__ keeps OptiX's compile time down (OPTIX9_PORT.md); on Metal
 * every call that stays a call slows the whole kernel (spills, a call
 * stack), so it is ignored here: everything is inlined except the .cal
 * interpreter (OX9_OUTLINE), whose many call sites would make the
 * first-run compile take minutes. Measured on an M5, rtrace -ab 2 -aa 0:
 * all calls kept 6.8 s and a 2.5 s compile; all inlined 3.6 s and 119 s;
 * the interpreter kept 3.2 s and 34 s. */
#define __noinline__
#define OX9_OUTLINE	__attribute__((noinline))

#ifndef NULL
#define NULL	nullptr
#endif

/* ---- Math: the CUDA single precision names ---- */

#define sqrtf	sqrt
#define fmaxf	fmax
#define fminf	fmin
#define fabsf	fabs
#define expf	exp
#define logf	log
#define powf	pow
#define sinf	sin
#define cosf	cos
#define tanf	tan
#define acosf	acos
#define asinf	asin
#define atanf	atan
#define atan2f	atan2
#define floorf	floor
#define ceilf	ceil

#define make_float2(a, b)		float2((a), (b))
#define make_float3(a, b, c)	float3((a), (b), (c))
#define make_uint3(a, b, c)		uint3((a), (b), (c))
#define __uint_as_float(u)		as_type<float>((uint)(u))
#define __float_as_uint(f)		as_type<uint>((float)(f))
#define __int_as_float(i)		as_type<float>((int)(i))

/* erf() and erfc() (Abramowitz and Stegun 7.1.26 has too little accuracy
 * in the tails; this is W. J. Cody's rational form as in Numerical
 * Recipes' erfcc(), relative error below 1.2e-7 everywhere). */
static inline float ox9_erfc(float x)
{
	const float z = fabs(x);
	const float t = 1.0f / (1.0f + 0.5f * z);
	const float r = t * exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
		t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
		t * (-0.82215223f + t * 0.17087277f)))))))));
	return x >= 0.0f ? r : 2.0f - r;
}
#define erfc(x)	ox9_erfc((float)(x))
#define erf(x)	(1.0f - ox9_erfc((float)(x)))

/* ---- 64-bit values shared with the host ---- */

typedef ulong ox9_u64;
typedef long ox9_i64;

/* A double in a buffer the host reads or writes, converted to and from
 * float (denormals become zero). One ulong, for a double's size and
 * alignment. */
struct ox9_f64 {
	ulong bits;

	static float decode(ulong b)
	{
		const uint lo = (uint)b, hi = (uint)(b >> 32);
		const uint sign = hi & 0x80000000u;
		const int e = (int)((hi >> 20) & 0x7ffu);
		if (e == 0)
			return as_type<float>(sign);
		if (e == 0x7ff)
			return as_type<float>(sign | 0x7f800000u | ((hi & 0xfffffu) || lo ? 0x400000u : 0u));
		const int eb = e - 1023 + 127;
		if (eb >= 255)
			return as_type<float>(sign | 0x7f800000u);
		if (eb <= 0)
			return as_type<float>(sign);
		/* 23 mantissa bits from the 52, rounded to nearest; a carry raises the exponent */
		const uint m = ((hi & 0xfffffu) << 3) | (lo >> 29);
		const uint bits = (((uint)eb << 23) | m) + ((lo >> 28) & 1u);
		return as_type<float>(sign | min(bits, 0x7f800000u));
	}
	static ulong encode(float f)
	{
		const uint u = as_type<uint>(f);
		const uint sign = u & 0x80000000u, e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
		uint hi;
		if (e == 0u)
			return (ulong)sign << 32;
		if (e == 0xffu)
			hi = sign | 0x7ff00000u | (m >> 3);
		else
			hi = sign | ((e - 127u + 1023u) << 20) | (m >> 3);
		return ((ulong)hi << 32) | (ulong)(m << 29);
	}

	operator float() const thread { return decode(bits); }
	operator float() const device { return decode(bits); }
	operator float() const constant { return decode(bits); }
	thread ox9_f64 &operator=(float f) thread { bits = encode(f); return *this; }
	device ox9_f64 &operator=(float f) device { bits = encode(f); return *this; }
	thread ox9_f64 &operator+=(float f) thread { bits = encode(decode(bits) + f); return *this; }
	device ox9_f64 &operator+=(float f) device { bits = encode(decode(bits) + f); return *this; }
};

#include "ox9_real_metal.h"	/* Ox9Real: double-float for .cal expressions */
