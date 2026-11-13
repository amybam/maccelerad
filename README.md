# Maccelerad

Accelerad's GPU-accelerated Radiance tools on Apple silicon. `rtrace`,
`rpict` and `rcontrib` trace rays on the GPU with Metal ray tracing, using
the device code of Accelerad's OptiX 9 port; every other Radiance tool
builds and runs as usual.

## Requirements

- An Apple silicon Mac with macOS 14 or later (M3 and later trace rays in
  hardware; M1 and M2 in GPU code)
- The Xcode command line tools (the full Xcode is not needed: the GPU code
  is compiled when a program first runs)
- CMake 3.20 or later

## Build

```sh
cmake -S . -B build-metal -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal -j
export PATH=$PWD/build-metal/bin:$PATH
export RAYPATH=.:$PWD/build-metal/lib
```

The first GPU run after a build compiles the kernel (about 35 s on an M5,
with a notice); macOS caches the result, so later runs start in
milliseconds.

## Use

The GPU is on by default; `-g-` runs the CPU code, `-gv 1` prints the GPU
and timing:

```sh
oconv scene.rad > scene.oct
rtrace -h -I -ab 2 -ad 1024 -gv 1 scene.oct < sensors.txt > irradiance.txt
rpict -vf view.vf -x 1920 -y 1280 -ab 2 scene.oct > picture.hdr
```

To install the GPU tools under Accelerad's names (`accelerad_rtrace`,
`accelerad_rpict`, `accelerad_rcontrib`, ...) with their `lib`:

```sh
cmake --install build-metal --component accelerad --prefix ~/Accelerad-metal
```

`cmake --install build-metal` installs every Radiance tool and the manual
pages. `-DACCELERAD_GPU=NONE` builds CPU-only tools.

[METAL_PORT.md](METAL_PORT.md) describes the port: what is verified, the
layout of the code, design notes and performance.

## Credits and license

This product includes Radiance software (http://radsite.lbl.gov/)
developed by the Lawrence Berkeley National Laboratory
(http://www.lbl.gov/).

Accelerad, the GPU version of Radiance, is by Nathaniel L. Jones. The GPU
code here builds on Accelerad's OptiX 9 port; Maccelerad adds the Metal
backend (`src/rt/metal`) and the changes the shared code needed for it.

Distributed under the Radiance Software License, Version 1.0
([License.txt](License.txt)).
