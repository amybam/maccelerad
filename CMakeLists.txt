cmake_minimum_required(VERSION 3.20)
cmake_policy(SET CMP0048 NEW)
cmake_policy(SET CMP0054 NEW)

# Maccelerad: Radiance with Accelerad's GPU-accelerated rtrace, rpict and
# rcontrib on Apple silicon, using Metal ray tracing.
if(NOT CMAKE_HOST_APPLE)
  message(FATAL_ERROR "Maccelerad builds on macOS only")
endif()
# Metal ray tracing in compute kernels needs macOS 14 (Metal Shading Language 3.1).
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET AND NOT DEFINED ENV{MACOSX_DEPLOYMENT_TARGET})
  set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS version")
endif()

project(radiance VERSION 5.2.0)

set(PROJECT_VERSION_TWEAK "Unknown" CACHE STRING "Commit Hash")
find_package(Git)
if(GIT_FOUND)
  execute_process(COMMAND "${GIT_EXECUTABLE}" "rev-parse" "--short=10" "HEAD"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    TIMEOUT 10
    RESULT_VARIABLE RESULT
    OUTPUT_VARIABLE GIT_VERSION
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(${RESULT} EQUAL 0 AND NOT "${GIT_VERSION}" EQUAL "${PROJECT_VERSION_TWEAK}")
    set(PROJECT_VERSION_TWEAK ${GIT_VERSION} CACHE STRING "Commit Hash" FORCE)
  endif()
endif()

option(BUILD_SHARED_LIBS "Build radiance using shared libraries?" OFF)
option(BUILD_HEADLESS "Build without the X11 tools (rvu, ximage, ...), which need XQuartz?" OFF)
option(BUILD_PABOPTO_UTILS "Build PABOpto Utilities?" OFF)

add_definitions(-Dlinux -D_FILE_OFFSET_BITS=64 -DNOSTEREO)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c11 -std=c++11 -stdlib=libc++")
add_definitions(-DBSD -DNOSTEREO -Dfreebsd)

if(NOT BUILD_HEADLESS)
  find_package(X11)
  include_directories(${X11_INCLUDE_DIR})
endif()

set(EXECUTABLE_OUTPUT_PATH ${PROJECT_BINARY_DIR}/bin)

add_subdirectory("src")

file(COPY resources/fonts/helvet.fnt DESTINATION "${CMAKE_BINARY_DIR}/lib")

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/doc/man/" DESTINATION man)
install(DIRECTORY "${CMAKE_BINARY_DIR}/lib/"
  DESTINATION "lib"
  PATTERN "CMakeLists.txt" EXCLUDE
)
if(ACCELERAD_OX9)
  # The Accelerad package (cmake --install <build> --component accelerad):
  # the Metal device sources and Radiance's .cal files. Users put this lib
  # first on RAYPATH.
  install(DIRECTORY "${CMAKE_BINARY_DIR}/lib/"
    DESTINATION "lib"
    COMPONENT accelerad
    PATTERN "CMakeLists.txt" EXCLUDE
  )
  install(FILES License.txt README.md METAL_PORT.md DESTINATION "." COMPONENT accelerad)
endif()
