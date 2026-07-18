/*
 *  ox9_real_metal.h - Ox9Real on Metal: double-float ("double-single")
 *  arithmetic, a pair of floats hi + lo with about 44 bits of precision.
 *
 *  The CUDA device code evaluates .cal expressions in double, as the CPU
 *  does, and some functions need it: rand() keeps the fraction of 1e5/x,
 *  noise3x() divides a difference by .0005, fnoise3() takes integer parts
 *  of 2000 x. MSL has no double, so the expression evaluator uses Ox9Real,
 *  which is double on CUDA and this type on Metal. Addition, subtraction,
 *  multiplication, division, sqrt(), floor() and integer powers are exact
 *  to about 1e-13; other library functions are computed in float.
 *
 *  The error-free transformations need IEEE arithmetic: Metal's fast math
 *  may reassociate (a + b) - a into b, so this file is compiled in safe
 *  mode, and the program's fast mode is restored at its end. Algorithms
 *  from Hida, Li and Bailey's QD library and Joldes, Muller and Popescu
 *  (2017).
 */

#pragma once

#pragma METAL fp math_mode(safe)

struct Ox9Real {
	float hi, lo;

	Ox9Real() {}
	Ox9Real(float f) : hi(f), lo(0.0f) {}
	Ox9Real(int i) : hi((float)i), lo((float)(i - (int)(float)i)) {}
	Ox9Real(long i) : hi((float)i), lo((float)(i - (long)(float)i)) {}
	Ox9Real(uint i) : hi((float)i), lo((float)((long)i - (long)(float)i)) {}
	Ox9Real(ulong i) : hi((float)i), lo((float)((long)i - (long)(float)i)) {}
	Ox9Real(float h, float l) : hi(h), lo(l) {}

	/* The bits of a double from the host, exactly: hi is the double
	 * rounded to float, lo the rest (zero below float's range). */
	Ox9Real(ox9_f64 d) thread
	{
		const ulong b = d.bits;
		const int e = (int)((b >> 52) & 0x7ffu);
		const bool neg = (b >> 63) != 0ul;
		if (e == 0) {
			hi = lo = neg ? -0.0f : 0.0f;
			return;
		}
		if (e == 0x7ff) {
			hi = ox9_f64::decode(b);
			lo = 0.0f;
			return;
		}
		const ulong m = (b & 0xfffffffffffffull) | 0x10000000000000ull;	/* 53 bits */
		const ulong mh = (m + (1ul << 28)) >> 29;		/* top 24 bits, rounded */
		const long ml = (long)m - (long)(mh << 29);	/* |ml| <= 2^28 */
		const int x = e - 1075;						/* value = m 2^x */
		const float h = ldexp((float)mh, x + 29), l = ldexp((float)ml, x);
		hi = neg ? -h : h;
		lo = neg ? -l : l;
	}

	explicit operator float() const thread { return hi + lo; }
	explicit operator int() const thread;
	explicit operator long() const thread;
};

static inline Ox9Real ox9_fast_two_sum(float a, float b)	/* |a| >= |b| */
{
	const float s = a + b;
	return Ox9Real(s, b - (s - a));
}

static inline Ox9Real ox9_two_sum(float a, float b)
{
	const float s = a + b;
	const float bb = s - a;
	return Ox9Real(s, (a - (s - bb)) + (b - bb));
}

static inline Ox9Real ox9_two_prod(float a, float b)
{
	const float p = a * b;
	return Ox9Real(p, fma(a, b, -p));
}

static inline Ox9Real operator+(Ox9Real a, Ox9Real b)
{
	Ox9Real s = ox9_two_sum(a.hi, b.hi);
	const Ox9Real t = ox9_two_sum(a.lo, b.lo);
	s.lo += t.hi;
	s = ox9_fast_two_sum(s.hi, s.lo);
	s.lo += t.lo;
	return ox9_fast_two_sum(s.hi, s.lo);
}
static inline Ox9Real operator-(Ox9Real a) { return Ox9Real(-a.hi, -a.lo); }
static inline Ox9Real operator-(Ox9Real a, Ox9Real b) { return a + (-b); }
static inline Ox9Real operator*(Ox9Real a, Ox9Real b)
{
	Ox9Real p = ox9_two_prod(a.hi, b.hi);
	p.lo += a.hi * b.lo + a.lo * b.hi;
	return ox9_fast_two_sum(p.hi, p.lo);
}
static inline Ox9Real operator/(Ox9Real a, Ox9Real b)
{
	const float q1 = a.hi / b.hi;
	Ox9Real r = a - b * Ox9Real(q1);
	const float q2 = r.hi / b.hi;
	r = r - b * Ox9Real(q2);
	const float q3 = r.hi / b.hi;
	return ox9_fast_two_sum(q1, q2) + Ox9Real(q3);
}
static inline thread Ox9Real &operator+=(thread Ox9Real &a, Ox9Real b) { return a = a + b; }
static inline thread Ox9Real &operator-=(thread Ox9Real &a, Ox9Real b) { return a = a - b; }
static inline thread Ox9Real &operator*=(thread Ox9Real &a, Ox9Real b) { return a = a * b; }
static inline thread Ox9Real &operator/=(thread Ox9Real &a, Ox9Real b) { return a = a / b; }

static inline bool operator<(Ox9Real a, Ox9Real b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
static inline bool operator>(Ox9Real a, Ox9Real b) { return b < a; }
static inline bool operator<=(Ox9Real a, Ox9Real b) { return !(b < a); }
static inline bool operator>=(Ox9Real a, Ox9Real b) { return !(a < b); }
static inline bool operator==(Ox9Real a, Ox9Real b) { return a.hi == b.hi && a.lo == b.lo; }
static inline bool operator!=(Ox9Real a, Ox9Real b) { return !(a == b); }

static inline Ox9Real floor(Ox9Real a)
{
	const float f = metal::floor(a.hi);
	if (f != a.hi)
		return Ox9Real(f);
	return ox9_fast_two_sum(f, metal::floor(a.lo));
}
static inline Ox9Real ceil(Ox9Real a) { return -floor(-a); }
static inline Ox9Real fabs(Ox9Real a) { return a.hi < 0.0f ? -a : a; }
static inline Ox9Real sqrt(Ox9Real a)
{
	if (a.hi <= 0.0f)
		return Ox9Real(metal::sqrt(a.hi));
	const float x = metal::sqrt(a.hi);
	const Ox9Real r = a - ox9_two_prod(x, x);
	return ox9_fast_two_sum(x, r.hi / (2.0f * x));
}
static inline Ox9Real fmin(Ox9Real a, Ox9Real b) { return b < a ? b : a; }
static inline Ox9Real fmax(Ox9Real a, Ox9Real b) { return a < b ? b : a; }
static inline bool isfinite(Ox9Real a) { return metal::isfinite(a.hi) && metal::isfinite(a.lo); }

/* Integer part, toward zero, as C's (long) of a double. */
static inline Ox9Real ox9_trunc(Ox9Real a) { return a.hi < 0.0f ? -floor(-a) : floor(a); }
inline Ox9Real::operator long() const thread
{
	const Ox9Real t = ox9_trunc(*this);
	return (long)t.hi + (long)t.lo;
}
inline Ox9Real::operator int() const thread { return (int)(long)*this; }

/* n / d for integers that are exact in Ox9Real: decimal constants. */
static inline Ox9Real ox9_ratio(long n, long d) { return Ox9Real(n) / Ox9Real(d); }

/* x^y: exact products for small integer y (as the C library's pow() is
 * for such powers), float otherwise. */
static inline Ox9Real pow(Ox9Real x, Ox9Real y)
{
	if (y.lo == 0.0f && metal::fabs(y.hi) <= 64.0f && metal::floor(y.hi) == y.hi) {
		int n = (int)metal::fabs(y.hi);
		Ox9Real r(1.0f), b = x;
		for (; n; n >>= 1) {
			if (n & 1)
				r = r * b;
			b = b * b;
		}
		return y.hi < 0.0f ? Ox9Real(1.0f) / r : r;
	}
	return Ox9Real(metal::pow((float)x, (float)y));
}

/* The rest in float. */
#define OX9_REAL_FLOAT1(f)	static inline Ox9Real f(Ox9Real a) { return Ox9Real(metal::f((float)a)); }
OX9_REAL_FLOAT1(exp)
OX9_REAL_FLOAT1(log)
OX9_REAL_FLOAT1(log10)
OX9_REAL_FLOAT1(asin)
OX9_REAL_FLOAT1(acos)
OX9_REAL_FLOAT1(atan)
OX9_REAL_FLOAT1(sinpi)
OX9_REAL_FLOAT1(cospi)
#undef OX9_REAL_FLOAT1
static inline Ox9Real atan2(Ox9Real y, Ox9Real x) { return Ox9Real(metal::atan2((float)y, (float)x)); }

#pragma METAL fp math_mode(fast)
