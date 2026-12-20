cmake_minimum_required(VERSION 3.20)
# Keep the static core and Gemmi compatible with the macOS app target
# even when the SDK installed on the build host is newer.
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET AND NOT DEFINED ENV{MACOSX_DEPLOYMENT_TARGET})
    set(CMAKE_OSX_DEPLOYMENT_TARGET "26.0" CACHE STRING "Minimum macOS version" FORCE)
endif()
project(druse_core LANGUAGES C CXX OBJCXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OSX_ARCHITECTURES "arm64")

# Xcode links the app with Apple's libLTO. If CMake builds static archives
# with a newer non-Apple LLVM and ThinLTO enabled, the final app link can fail
# with "could not parse bitcode object file". Keep the C++ core and vendored
# gemmi as plain object code.
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE OFF CACHE BOOL "" FORCE)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO OFF CACHE BOOL "" FORCE)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL OFF CACHE BOOL "" FORCE)

# RDKit (Homebrew)
set(RDKIT_ROOT "/opt/homebrew" CACHE PATH "RDKit root directory")
set(BOOST_ROOT "/opt/homebrew/opt/boost" CACHE PATH "Boost root directory")

include_directories(${RDKIT_ROOT}/include/rdkit)
include_directories(${BOOST_ROOT}/include)
link_directories(${RDKIT_ROOT}/lib)

# Eigen3 (header-only, Homebrew) — Eigen 5 is backwards-compatible
include_directories(/opt/homebrew/include/eigen3)

# Parallelism uses native Apple GCD (dispatch_apply_f via druse_parallel.h) — zero TBB dependency

include(FetchContent)

# gemmi — fetched at configure time, built as static lib
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_GEMMI_PROGRAM OFF CACHE BOOL "" FORCE)
set(INSTALL_DEV_FILES OFF CACHE BOOL "" FORCE)
set(USE_PYTHON OFF CACHE BOOL "" FORCE)
set(INTERNAL_ZLIB ON CACHE BOOL "" FORCE)

FetchContent_Declare(gemmi
    GIT_REPOSITORY https://github.com/project-gemmi/gemmi.git
    GIT_TAG        v0.7.0
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(gemmi)

set_target_properties(gemmi_cpp PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    INTERPROCEDURAL_OPTIMIZATION FALSE
)
target_compile_options(gemmi_cpp PRIVATE
    $<$<COMPILE_LANGUAGE:C>:-fno-lto>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-lto>
)

# OpenMM (optional — auto-fetched and built at configure time)
option(DRUSE_ENABLE_OPENMM "Build with OpenMM refinement support" ON)

set(OPENMM_SRC_DIR    "${FETCHCONTENT_BASE_DIR}/openmm-src")
set(OPENMM_BUILD_DIR  "${FETCHCONTENT_BASE_DIR}/openmm-build")
set(OPENMM_INSTALL_DIR "${FETCHCONTENT_BASE_DIR}/openmm-install")

if(DRUSE_ENABLE_OPENMM)
    if(NOT EXISTS "${OPENMM_INSTALL_DIR}/lib/libOpenMM.dylib")
        message(STATUS "OpenMM not found — fetching and building (first time only, may take a few minutes)...")

        # Clone source via FetchContent
        FetchContent_Declare(openmm
            GIT_REPOSITORY https://github.com/openmm/openmm.git
            GIT_TAG        8.5.0
            GIT_SHALLOW    TRUE
        )
        FetchContent_Populate(openmm)

        # Configure, build, and install as a standalone project
        execute_process(
            COMMAND ${CMAKE_COMMAND}
                -G "${CMAKE_GENERATOR}"
                -S "${OPENMM_SRC_DIR}"
                -B "${OPENMM_BUILD_DIR}"
                -DCMAKE_INSTALL_PREFIX=${OPENMM_INSTALL_DIR}
                -DCMAKE_BUILD_TYPE=Release
                -DCMAKE_OSX_ARCHITECTURES=arm64
                -DBUILD_TESTING=OFF
                -DOPENMM_BUILD_PYTHON_WRAPPERS=OFF
                -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF
                -DOPENMM_BUILD_EXAMPLES=OFF
                -DCMAKE_C_FLAGS=-w
                -DCMAKE_CXX_FLAGS=-w
            RESULT_VARIABLE _openmm_cfg_result
        )
        if(_openmm_cfg_result EQUAL 0)
            execute_process(
                COMMAND ${CMAKE_COMMAND} --build "${OPENMM_BUILD_DIR}" --config Release -j8
                RESULT_VARIABLE _openmm_build_result
            )
        endif()
        if(_openmm_cfg_result EQUAL 0 AND _openmm_build_result EQUAL 0)
            execute_process(
                COMMAND ${CMAKE_COMMAND} --install "${OPENMM_BUILD_DIR}" --config Release
            )
        else()
            message(WARNING "OpenMM build failed — building without OpenMM refinement")
        endif()
    endif()
endif()

if(DRUSE_ENABLE_OPENMM AND EXISTS "${OPENMM_INSTALL_DIR}/lib/libOpenMM.dylib")
    set(DRUSE_HAS_OPENMM ON)
    message(STATUS "OpenMM found at ${OPENMM_INSTALL_DIR}")
else()
    set(DRUSE_HAS_OPENMM OFF)
    message(STATUS "OpenMM not available — building without OpenMM refinement")
endif()

# cchem (vendored pure-C11 core + 3,824 molecular descriptors + Murcko scaffold splitter + 2D depictor)
file(GLOB CCHEM_CANON_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cchem/src/canonicalizer/*.c")
file(GLOB CCHEM_DESC_SOURCES  CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cchem/src/descriptors/*.c")
file(GLOB CCHEM_DEPICT2D_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cchem/src/depictor/*.c")
set(CCHEM_CORE_SOURCES
    ${CCHEM_CANON_SOURCES}
    ${CCHEM_DESC_SOURCES}
    ${CCHEM_DEPICT2D_SOURCES}
    third_party/cchem/src/splitter/splitter.c
    third_party/cchem/src/utils/memory.c
    third_party/cchem/src/utils/csv.c
    third_party/cchem/src/utils/output.c
    third_party/cchem/src/utils/threading.c
    third_party/cchem/src/utils/progress.c
)

add_library(cchem_core STATIC ${CCHEM_CORE_SOURCES})
set_target_properties(cchem_core PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    INTERPROCEDURAL_OPTIMIZATION FALSE
)
target_include_directories(cchem_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cchem/include"
)
target_compile_definitions(cchem_core PRIVATE
    CCHEM_BUILDING_EXTENSION=1
    _DARWIN_C_SOURCE
)
target_compile_options(cchem_core PRIVATE -fno-lto -O3 -w)

# Build static library
add_library(druse_core STATIC
    druse_core.cpp
    druse_core_ionization.cpp
    druse_core_variants.cpp
    druse_core_io.cpp
    druse_core_geometry.cpp
    druse_mmff_metal.mm
    druse_dg_metal.mm
    druse_core_analysis.cpp
    druse_core_protonation_tools.cpp
    druse_core_pka_featurize.cpp
    druse_2d.cpp
    druse_cchem_2d.c
    druse_gemmi.cpp
    druse_openmm.cpp
    druse_xtb.cpp
    druse_cchem_bridge.c
    druse_neon_render.c
    druse_neon_docking_analysis.c
    druse_neon_docking_search.c
    druse_neon_faspr.c
    druse_neon_chemistry.c
    druse_qsar.cpp
    druse_qsar_metal.mm
)
set_source_files_properties(druse_cchem_bridge.c druse_cchem_2d.c PROPERTIES
    COMPILE_DEFINITIONS "CCHEM_BUILDING_EXTENSION=1;_DARWIN_C_SOURCE"
    COMPILE_OPTIONS "-fno-lto;-O3"
)
set_source_files_properties(
    druse_neon_render.c
    druse_neon_docking_analysis.c
    druse_neon_docking_search.c
    druse_neon_faspr.c
    druse_neon_chemistry.c
    PROPERTIES COMPILE_OPTIONS "-fno-lto;-O3"
)
set_source_files_properties(druse_qsar_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
set_target_properties(druse_core PROPERTIES
    INTERPROCEDURAL_OPTIMIZATION FALSE
)
target_compile_options(druse_core PRIVATE -fno-lto)
set_source_files_properties(druse_mmff_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
set_source_files_properties(druse_dg_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_compile_definitions(druse_core PRIVATE ACCELERATE_NEW_LAPACK)

if(DRUSE_HAS_OPENMM)
    target_compile_definitions(druse_core PRIVATE DRUSE_HAS_OPENMM)
    target_include_directories(druse_core SYSTEM PRIVATE "${OPENMM_INSTALL_DIR}/include")
    target_link_directories(druse_core PRIVATE "${OPENMM_INSTALL_DIR}/lib")
    target_link_libraries(druse_core OpenMM)
endif()

target_link_libraries(druse_core
    "-framework Accelerate"
    "-framework Foundation"
    "-framework Metal"
    cchem_core
    gemmi_cpp
    RDKitChemicalFeatures
    RDKitSmilesParse
    RDKitGraphMol
    RDKitRDGeneral
    RDKitDistGeomHelpers
    RDKitDistGeometry
    RDKitForceFieldHelpers
    RDKitForceField
    RDKitMMPA
    RDKitPartialCharges
    RDKitDescriptors
    RDKitMolTransforms
    RDKitSubstructMatch
    RDKitEigenSolvers
    RDKitAlignment
    RDKitRDGeometryLib
    RDKitDataStructs
    RDKitDepictor
    RDKitcoordgen
    RDKitMolDraw2D
    RDKitFileParsers
    RDKitChemTransforms
    RDKitMolStandardize
    RDKitFingerprints
    RDKitGenericGroups
    RDKitMolChemicalFeatures
    RDKitRingDecomposerLib
    RDKitFMCS
    RDKitEnumerateStereoisomers
    RDKitFilterCatalog
)

install(TARGETS druse_core ARCHIVE DESTINATION lib)
install(FILES druse_core.h DESTINATION include)
