# Accelerad on Metal (Apple Silicon)

Accelerad's OptiX 9 port runs its GPU code on Apple GPUs through Metal. The
host code (scene translation, `.cal` compiler, irradiance cache rounds,
rtrace/rpict/rcontrib drivers, in `src/rt/optix9`) and the device code
(`ox9_radiance.cuh`, `ox9_bsdf.cuh`, `ox9_main.cuh`, `ox9_geometry.cuh`) are
shared with the OptiX backend; the Metal backend adds a host layer in
Objective-C and a compute kernel that replaces OptiX's programs. This
repository holds only what the Mac build needs: Radiance, the shared GPU
code and the Metal backend.

## Status

Feature parity with Accelerad's OptiX 9 backend, checked with a regression
suite (not included here) of 137 tests that run every input on the GPU, on
the CPU (`-g-`, the same algorithms in double precision) and in stock
Radiance 6.0a:

- rtrace direct lighting, every material, primitive and light source type,
  partitioned sources, the sun and Perez sky;
- brute-force ambient, rcontrib (light coefficients, sky bins, bounces),
  rpict (perspective, fisheye, sampling, ambient);
- the irradiance cache, `.cal` patterns and textures, meshes and instances;
- BSDFs (Klems, tensor trees, proxies), participating media, prisms,
  photon maps (global and caustic final gather; contribution, volume and
  direct photon maps stay on the CPU, as on OptiX).

GPU and CPU agree within 0.1% value by value (float against double), and
statistically for sampled results; the fork's CPU agrees with stock
Radiance within 2% (Radiance 6.0 changed some specular models).

A cross-engine comparison of 21 cases, recorded on an M5 and on Windows 11
with an RTX 5070, passed all 291 pairwise checks: Metal and OptiX agree
within 8.2e-6 on every deterministic case, and the CPU builds of the two
machines agree to seven digits.

## Building

Requirements: macOS 14 or later on Apple Silicon, the Xcode command line
tools (the full Xcode is not needed: device code is compiled at run time),
CMake 3.20+.

```sh
cmake -S . -B build-metal -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal -j
export RAYPATH=.:$PWD/build-metal/lib
```

`-DACCELERAD_GPU=NONE` builds plain CPU-only Radiance tools instead.

The device sources are copied to `build-metal/lib`; keep that folder on
`RAYPATH`. The first run after a
build compiles them for the GPU (about 35 s on an M5); macOS keeps the
result in its shader cache, so later runs take a few milliseconds ("GPU
programs" in the `-gv 1` timing line).

The GPU needs Metal 3 ray tracing (`supportsRaytracing`): every Apple
Silicon Mac. M3 and later trace in hardware, M1 and M2 in GPU code; `-gv 1`
says which. Tested on an M5 only.

## Packaging

```sh
cmake --install build-metal --component accelerad --prefix ~/Accelerad-metal
```

writes `bin/accelerad_rtrace`, `accelerad_rpict`, `accelerad_rcontrib`,
`accelerad_rfluxmtx`, `accelerad_genBSDF.pl`, and `lib/` with the Metal
sources and Radiance's `.cal` files, in the layout pyaccelerad expects
(`ACCELERAD_DIR`). The executables need only macOS; Metal and Foundation are
system frameworks. `cmake --install build-metal` installs every Radiance
tool of the build.

## Layout

| Path | What |
|---|---|
| `src/rt/metal/ox9_metal.m` | host layer: implements `ox9.h` (context, buffers, acceleration structures, program compile, launches) with Metal |
| `src/rt/metal/ox9_rtrace.metal` | the compute kernel: `Ox9Dev` holds the shared device code as members; ray queries replace `optixTrace()` |
| `src/rt/metal/ox9_device_metal.h` | Metal versions of `ox9_device.h`'s functions: atomics, key insertion, exceptions |
| `src/rt/metal/ox9_metal_prelude.h` | CUDA names (`__device__`, `make_float3`, `sqrtf`, ...) for MSL, `ox9_f64` (host doubles in buffers) |
| `src/rt/metal/ox9_real_metal.h` | `Ox9Real` on Metal: double-float arithmetic for `.cal` expressions |
| `src/rt/optix9/ox9_main.cuh`, `ox9_geometry.cuh` | the former ray-generation body and hit/intersection code, shared by both backends |
| `src/rt/optix9/ox9_tables.h` | constant tables (Perlin permutation) |

## Design notes

- One compute kernel, one thread per ray or pixel, runs what the OptiX
  ray-generation program runs (`ox9LaunchIndex()` in `ox9_main.cuh`).
  `ox9TraceClosest()` and the cache lookups call Metal's
  `intersection_query` instead of `optixTrace()`; triangles are committed by
  the hardware, custom primitives (spheres, cones, rings) and irradiance
  cache records by the same intersection code the OptiX programs call.
  Instances carry their first primitive in a per-instance table, since
  Metal's bounding-box primitive ids start at zero in each acceleration
  structure.
- MSL has no `double`. The device code's `double` becomes `float`, except
  where it matters:
  - Host structures that hold doubles keep their layout through `ox9_f64`
    (the 64 bits, converted when read). `static_assert`s compare every
    shared structure's size with the host's when the kernel compiles.
  - `.cal` expressions run in `Ox9Real`, a pair of floats with about 44
    bits, computed in Metal's safe math mode (fast math would discard the
    rounding errors that the pair keeps). Arithmetic, `floor()`, `sqrt()`
    and integer powers are exact to about 1e-13, so `rand()`, `noise3()`
    and its gradients, and bin expressions with `floor()` give the CPU's
    values; other library functions run in float.
  - Sphere and cone intersections move the ray origin to its closest
    approach to the primitive's center first, which removes the
    cancellation that float otherwise suffers when the ray starts far away
    (1e-3 relative errors before, 1e-5 after).
- Metal's ray-triangle test is not watertight: a ray through the diagonal
  shared by a quad's two triangles can miss both, and Radiance aims shadow
  rays (`-ds 0`) at polygon centers, which lie on that diagonal. The
  acceleration structure is built from triangles grown by 1e-6 about their
  centroids (`ACCELERAD_METAL_DILATE` to change it); shading uses the exact
  vertices.
- MSL has no 64-bit compare-and-swap. The irradiance cache's request table
  stores 62-bit keys as two 32-bit words, claiming a slot by its high word;
  a race can store a key twice, which asks for one extra record, never
  loses one.
- Launches run in slices of 2^20 threads, each waited for, and reserve
  unused threadgroup memory to limit occupancy (see Performance).
- Metal compiles the kernel at run time from source (`newLibraryWithSource`),
  after the host joins the `#include`d files: no Xcode `metal` compiler is
  needed to build. `ACCELERAD_METAL_DUMP=file` writes the joined source.

## Performance

Measured on an M5 (macOS 26) with a room lit by the sun, a Perez sky and
five electric sources, the benchmark cases of Accelerad's OptiX 9 port;
"GPU time" from `-gv 1`, warm shader cache. The RTX 5070 column is that
port's measurement (driver 610.88). Stock Radiance 6.0a (pyradiance) ran on
the M5's CPU, wall-clock time, with the same octree and inputs; rpict with
`-ps 1` (every pixel, as on the GPU); `-n 10` uses all ten cores (rpict
has no `-n`). Single-core times marked * are extrapolated from a 1% slice
(rtrace), a 1/16 picture (rpict) or 5% (rcontrib); brute-force cost is
linear in rays.

| Case | Stock, 1 core | Stock, 10 cores | M5 Metal, first version | M5 Metal | RTX 5070 |
|---|---|---|---|---|---|
| rtrace, 100,000 `-I` sensors, `-ab 2 -aa 0 -ad 1024` | 282 s* | 50 s | 176 s | 60 s | 1.6 s |
| rtrace, 100,000 `-I` sensors, `-ab 3 -aa .1 -ad 1024` (33,000 records) | | 50 s | 34 s | 30 s | 2.5 s |
| rpict 1920 x 1280, `-ab 0` | 4.1 s | | 0.9 s | 0.5 s | 0.9 s |
| rpict 1920 x 1280, `-ab 2 -aa 0 -ad 256` | 617 s* | | 128 s | 64 s | 4.3 s |
| rpict 1920 x 1280, `-ab 3 -aa .1 -ad 1024` (33,000 records) | 25 s | | 16 s | 7.7 s | 2.0 s |
| rcontrib, 20,000 `-I` sensors, Reinhart MF:1 sky, `-ab 2 -ad 1024`, `-faf` | 36 s* | 5.9 s | 12 s | 5.5 s | 2.4 s |

Against one CPU core, Metal is 3 to 10 times faster; against all ten
cores of the M5 it is about even for brute-force ambient (rtrace `-ab 2`:
60 s against 50 s) and 1.7 times faster with the irradiance cache. The RTX
5070 is 20 to 30 times faster than the M5's ten cores on rtrace.

The irradiance cache cases vary by about 30% from run to run (the record
count does too). Creating the Metal context takes 0.02 s, against 0.3 s
for CUDA.

What changed from the first version:

- Inlining. `__noinline__` (needed on OptiX for compile time) is ignored
  on Metal except for the `.cal` interpreter (`OX9_OUTLINE`): every call
  that stays a call slows the whole kernel. rtrace `-ab 2` on 10,000
  sensors: all calls kept 6.8 s, all inlined 3.6 s (but a 119 s first
  compile), only the interpreter kept 3.2 s with a 34 s first compile.
  macOS caches the compiled kernel, so the 34 s are paid once per install
  (and after each change to the device code).
- Occupancy. Each thread spills its ray stack (`Ox9Tracer`, several KB);
  with every core full of threads those spills miss the caches. The
  launch reserves 16 KB of threadgroup memory per 32-thread threadgroup
  that the kernel never uses, which limits the threads per core: rtrace
  `-ab 2` on 10,000 sensors went from 10.0 s to 6.1 s, the cache case from
  33 s to 20 s. `ACCELERAD_METAL_TGMEM` sets the size (0: none); the best
  value may differ on other Apple GPUs.
- Slicing. Launches run in slices of 2^20 threads, each waited for;
  committing them all at once was 30% slower.

The remaining gap to the RTX 5070 is about 10 to 40 times for ambient
work. As on OptiX (measured there with Nsight), the kernel is bound
by the per-thread ray stack; a wavefront design with ray queues per
bounce would be the next step, a rewrite of the device code rather than
tuning.
