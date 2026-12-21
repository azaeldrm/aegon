cmake_minimum_required(VERSION 3.22.1)
project(aegon_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(AEGON_PREBUILT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/jniLibs/${ANDROID_ABI}/libaegon.so")
if(NOT EXISTS "${AEGON_PREBUILT_LIB}")
    message(FATAL_ERROR
        "Missing prebuilt ${AEGON_PREBUILT_LIB}.\n"
        "Run 'bindings/expo-aegon/scripts/sync-libs.sh' to build and sync "
        "libaegon.so, aegon.h, and libaegon_dsp_skel.so before building Android."
    )
endif()

get_filename_component(AEGON_PREBUILT_DIR "${AEGON_PREBUILT_LIB}" DIRECTORY)
get_filename_component(AEGON_PREBUILT_NAME "${AEGON_PREBUILT_LIB}" NAME)

add_library(aegon_jni SHARED
    cpp/aegon_jni.cpp
)

set(AEGON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include")
if(NOT EXISTS "${AEGON_INCLUDE_DIR}/aegon.h")
    set(AEGON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../include")
endif()

target_include_directories(aegon_jni PRIVATE
    "${AEGON_INCLUDE_DIR}"
)

target_compile_options(aegon_jni PRIVATE
    -Wall
    -Wextra
    -Wno-unused-parameter
    -fvisibility=hidden
)

# Android 15+ 16KB page-size alignment compatibility.
# Link libaegon.so via -L/-l:libaegon.so so DT_NEEDED records the bare soname "libaegon.so"
# rather than the build host's absolute path.
target_link_directories(aegon_jni PRIVATE
    "${AEGON_PREBUILT_DIR}"
)

target_link_options(aegon_jni PRIVATE
    -Wl,-z,max-page-size=16384
)

find_library(ANDROID_LOG_LIB log)

target_link_libraries(aegon_jni PRIVATE
    "-l:${AEGON_PREBUILT_NAME}"
    ${ANDROID_LOG_LIB}
)

set_property(TARGET aegon_jni APPEND PROPERTY LINK_DEPENDS "${AEGON_PREBUILT_LIB}")
