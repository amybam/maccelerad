set(VERSION_FILE "${radiance_BINARY_DIR}/src/rt/Version.c")
create_version_file("${VERSION_FILE}")

# Special instructions for rtrace_dc and rtrace_dc_2305:
# To compile rtrace_dc, uncomment only the definition "DAYSIM" below, and rename the resulting rtrace program to rtrace_dc.
# to compile rtrace_dc_2305, uncomment the definitions "DAYSIM" and "DDS" below, and rename the resulting rtrace program to rtrace_dc_2305.
#add_definitions(-DDAYSIM)
#add_definitions(-DDDS)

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

# CPU only: Accelerad's GPU code needs a backend for this platform.
add_definitions(-DACCELERAD_NO_OPTIX)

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

file(COPY rayinit.cal
  DESTINATION "${CMAKE_BINARY_DIR}/lib"
)
