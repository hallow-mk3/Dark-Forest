cmake_minimum_required(VERSION 3.16)
project(darkforest_qec VERSION 1.5.0 LANGUAGES C)

# Expose prebuilt Dark Forest C99 shared library as `darkforest::qec`.
# Override DARKFOREST_LIB_DIR if linking directly from a Cargo target directory.
if(NOT DEFINED DARKFOREST_LIB_DIR)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib")
        set(DARKFOREST_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/lib")
    else()
        set(DARKFOREST_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../target/release")
    endif()
endif()

if(NOT DEFINED DARKFOREST_INCLUDE_DIR)
    set(DARKFOREST_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
endif()

add_library(darkforest_qec SHARED IMPORTED GLOBAL)
add_library(darkforest::qec ALIAS darkforest_qec)

if(WIN32)
    set_target_properties(darkforest_qec PROPERTIES
        IMPORTED_LOCATION "${DARKFOREST_LIB_DIR}/darkforest_core.dll"
        IMPORTED_IMPLIB "${DARKFOREST_LIB_DIR}/darkforest_core.dll.lib"
        INTERFACE_INCLUDE_DIRECTORIES "${DARKFOREST_INCLUDE_DIR}"
    )
elseif(APPLE)
    set_target_properties(darkforest_qec PROPERTIES
        IMPORTED_LOCATION "${DARKFOREST_LIB_DIR}/libdarkforest_core.dylib"
        INTERFACE_INCLUDE_DIRECTORIES "${DARKFOREST_INCLUDE_DIR}"
    )
else()
    set_target_properties(darkforest_qec PROPERTIES
        IMPORTED_LOCATION "${DARKFOREST_LIB_DIR}/libdarkforest_core.so"
        INTERFACE_INCLUDE_DIRECTORIES "${DARKFOREST_INCLUDE_DIR}"
    )
endif()

option(DARKFOREST_BUILD_C_EXAMPLE "Build C99 FFI smoke test" OFF)
if(DARKFOREST_BUILD_C_EXAMPLE)
    add_executable(c_qec_smoke examples/c_qec_smoke.c)
    target_link_libraries(c_qec_smoke PRIVATE darkforest::qec)
    set_target_properties(c_qec_smoke PROPERTIES C_STANDARD 99)
endif()
