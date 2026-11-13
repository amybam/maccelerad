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
