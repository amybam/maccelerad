set(VERSION_FILE "${radiance_BINARY_DIR}/src/rt/Version.c")
create_version_file("${VERSION_FILE}")

# Special instructions for rtrace_dc and rtrace_dc_2305:
# To compile rtrace_dc, uncomment only the definition "DAYSIM" below, and rename the resulting rtrace program to rtrace_dc.
# to compile rtrace_dc_2305, uncomment the definitions "DAYSIM" and "DDS" below, and rename the resulting rtrace program to rtrace_dc_2305.
#add_definitions(-DDAYSIM)
#add_definitions(-DDDS)

# GPU backend selection.
#   METAL: Apple silicon (Metal ray tracing), the default.
#   NONE:  CPU only (plain Radiance tools).
set(ACCELERAD_GPU "METAL" CACHE STRING "GPU backend: METAL or NONE (CPU only)")
set_property(CACHE ACCELERAD_GPU PROPERTY STRINGS METAL NONE)
if(NOT ACCELERAD_GPU MATCHES "^(METAL|NONE)$")
  message(FATAL_ERROR "ACCELERAD_GPU must be METAL or NONE (got '${ACCELERAD_GPU}')")
endif()
# The GPU host code (src/rt/optix9) behind the backend interface ox9.h
if(ACCELERAD_GPU STREQUAL "METAL")
  set(ACCELERAD_OX9 ON CACHE INTERNAL "")
else()
  set(ACCELERAD_OX9 OFF CACHE INTERNAL "")
endif()
message(STATUS "Accelerad GPU backend: ${ACCELERAD_GPU}")

add_library(radiance
  "${VERSION_FILE}"
  ../common/paths.c
  ../common/platform.h
  ../common/random.h
  ambcomp.c
  ambient.c
  ambio.c
  aniso.c
  ashikhmin.c
  data.c
  daysim.c
  dielectric.c
  fprism.c
  freeobjmem.c
  func.c
  glass.c
  initotypes.c
  m_alias.c
  m_brdf.c
  m_bsdf.c
  m_clip.c
  m_direct.c
  m_mirror.c
  m_mist.c
  mx_data.c
  mx_func.c
  noise3.c
  normal.c
  o_cone.c
  o_face.c
  o_instance.c
  o_mesh.c
  p_data.c
  p_func.c
  pmap.c
  pmapamb.c
  pmapbias.c
  pmapcontrib.c
  pmapdata.c
  pmapdiag.c
  pmapio.c
  pmapmat.c
  pmapopt.c
  pmapparm.c
  pmaprand.c
  pmapray.c
  pmapsrc.c
  pmaptype.c
  pmcontrib2.c
  pmutil.c
  preload.c
  raytrace.c
  renderopts.c
  source.c
  sphere.c
  srcobstr.c
  srcsamp.c
  srcsupp.c
  t_data.c
  t_func.c
  text.c
  virtuals.c
)


add_library(raycalls raycalls.c raypcalls.c rayfifo.c)

if(ACCELERAD_GPU STREQUAL "NONE")
  add_definitions(-DACCELERAD_NO_OPTIX)
endif()

# Metal backend (src/rt/metal): the GPU host code of src/rt/optix9 with
# ox9_metal.m as the backend. The device code (ox9_rtrace.metal,
# which includes the .cuh files of optix9) is compiled by Metal when a
# program starts, from the copies in <build>/lib.
if(ACCELERAD_GPU STREQUAL "METAL")
  enable_language(OBJC)
  add_definitions(-DACCELERAD_OX9 -DACCELERAD_METAL)
  set(OX9_DIR "${CMAKE_CURRENT_SOURCE_DIR}/optix9")
  set(MTL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/metal")
  set(OX9_METAL_DEVICE_FILES
    "${MTL_DIR}/ox9_rtrace.metal" "${MTL_DIR}/ox9_device_metal.h" "${MTL_DIR}/ox9_metal_prelude.h" "${MTL_DIR}/ox9_real_metal.h"
    "${OX9_DIR}/ox9_device.h" "${OX9_DIR}/ox9_main.cuh" "${OX9_DIR}/ox9_params.h" "${OX9_DIR}/ox9_types.h"
    "${OX9_DIR}/ox9_radiance.cuh" "${OX9_DIR}/ox9_bsdf.cuh" "${OX9_DIR}/ox9_geometry.cuh" "${OX9_DIR}/ox9_tables.h"
  )
  set(OX9_METAL_LIB_FILES)
  foreach(f ${OX9_METAL_DEVICE_FILES})
    get_filename_component(n "${f}" NAME)
    add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/lib/${n}"
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${f}" "${CMAKE_BINARY_DIR}/lib/${n}"
      DEPENDS "${f}"
      COMMENT "Copying Metal device source ${n}"
      VERBATIM
    )
    list(APPEND OX9_METAL_LIB_FILES "${CMAKE_BINARY_DIR}/lib/${n}")
  endforeach()
  add_custom_target(accelerad_device ALL DEPENDS ${OX9_METAL_LIB_FILES})

  set(ACCELERAD_LIBRARY accelerad)
  add_library(${ACCELERAD_LIBRARY} metal/ox9_metal.m optix9/ox9_scene.c optix9/ox9_ambient.c optix9/ox9_util.c
    optix9/ox9_calc.c optix9/ox9_bsdf.c optix9/ox9.h optix9/ox9_params.h optix9/ox9_types.h optix9/ox9_scene.h
    optix9/ox9_calc.h optix9/ox9_bsdf.h)
  set_source_files_properties(metal/ox9_metal.m PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  target_include_directories(${ACCELERAD_LIBRARY} PUBLIC "${OX9_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(${ACCELERAD_LIBRARY} PUBLIC "-framework Metal" "-framework Foundation")
  add_dependencies(${ACCELERAD_LIBRARY} accelerad_device)

  set(ACCELERAD_rtrace_files optix9/ox9_rtrace.c)
  set(ACCELERAD_rpict_files optix9/ox9_rpict.c)
  set(ACCELERAD_rcontrib_files optix9/ox9_rcontrib.c)
endif()

add_executable(rtrace rtmain.c rtrace.c duphead.c persist.c ${ACCELERAD_rtrace_files})
target_link_libraries(rtrace ${ACCELERAD_LIBRARY} raycalls radiance rtrad)

add_executable(rpict rpmain.c rpict.c srcdraw.c duphead.c persist.c ${ACCELERAD_rpict_files})
target_link_libraries(rpict ${ACCELERAD_LIBRARY} radiance rtrad)

add_executable(lookamb lookamb.c ambio.c)
target_link_libraries(lookamb rtrad)

add_executable(rcontrib rcmain.c rcontrib.c rc2.c rc3.c ${ACCELERAD_rcontrib_files})
target_link_libraries(rcontrib ${ACCELERAD_LIBRARY} radiance rtrad)

add_executable(mkpmap mkpmap.c)
target_link_libraries(mkpmap radiance rtrad)
add_executable(pmapdump pmapdump.c pmaptype.c pmapparm.c)
target_link_libraries(pmapdump raycalls radiance rtrad)

set(targets_to_install
  lookamb
  mkpmap
  pmapdump
  radiance
  raycalls
  rcontrib
  rpict
  rtrace
)

if(X11_FOUND)
  set(X11_SOURCES x11.c x11twind.c)
  add_definitions(-DHAS_X11)
endif()
if(NOT BUILD_HEADLESS AND X11_FOUND)
  add_executable(rvu
    colortab.c
    devcomm.c
    devtable.c
    editline.c
    rv2.c
    rv3.c
    rview.c
    rvmain.c
    ${X11_SOURCES}
  )
  target_link_libraries(rvu raycalls radiance rtrad ${X11_LIBRARIES})
  if(ACCELERAD_OX9)
    target_compile_definitions(rvu PRIVATE ACCELERAD_NO_OPTIX) # rvu has no GPU port; CPU only
  endif()
  list(APPEND targets_to_install rvu)
endif()

install(TARGETS ${targets_to_install}
  RUNTIME DESTINATION "bin"
  LIBRARY DESTINATION "bin"
  ARCHIVE DESTINATION "bin"
)

# Accelerad package (cmake --install <build> --component accelerad): the GPU
# tools under the accelerad_ names that Accelerad installs, next to the
# stock Radiance tools of the same build.
if(ACCELERAD_OX9)
  foreach(tool rtrace rpict rcontrib)
    install(PROGRAMS "$<TARGET_FILE:${tool}>"
      DESTINATION "bin"
      RENAME "accelerad_${tool}${CMAKE_EXECUTABLE_SUFFIX}"
      COMPONENT accelerad
    )
  endforeach()
endif()
file(COPY rayinit.cal
  DESTINATION "${CMAKE_BINARY_DIR}/lib"
)
