cmake_minimum_required(VERSION 3.22.1)
project(aegon_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED AEGON_PREBUILT_LIB OR "${AEGON_PREBUILT_LIB}" STREQUAL "")
    set(AEGON_PREBUILT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}/libaegon.so")
endif()

if(NOT EXISTS "${AEGON_PREBUILT_LIB}")
    message(FATAL_ERROR
        "Missing prebuilt ${AEGON_PREBUILT_LIB}.\n"
        "Run 'scripts/build-aar.sh' to sync libaegon.so, libaegon_dsp_skel.so, and aegon.h "
        "into android/aegon-sdk/aegon-android/ before building."
    )
endif()

if(NOT DEFINED AEGON_INCLUDE_DIR OR "${AEGON_INCLUDE_DIR}" STREQUAL "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/prebuilt/include/aegon.h")
        set(AEGON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/prebuilt/include")
    else()
        set(AEGON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../../include")
    endif()
endif()

if(NOT EXISTS "${AEGON_INCLUDE_DIR}/aegon.h")
    message(FATAL_ERROR
        "Missing aegon.h under ${AEGON_INCLUDE_DIR}."
    )
endif()

get_filename_component(AEGON_PREBUILT_DIR "${AEGON_PREBUILT_LIB}" DIRECTORY)
get_filename_component(AEGON_PREBUILT_NAME "${AEGON_PREBUILT_LIB}" NAME)

add_library(aegon_jni SHARED
    aegon_jni.cpp
)

target_include_directories(aegon_jni PRIVATE
    "${AEGON_INCLUDE_DIR}"
)

target_compile_options(aegon_jni PRIVATE
    -Wall
    -Wextra
    -Werror
    -fvisibility=hidden
)

# Android 15+ 16KB page-size alignment compatibility.
# Link libaegon.so via -L/-l:libaegon.so so DT_NEEDED records the bare soname "libaegon.so"
# rather than the build host's absolute path (Rust cdylibs omit DT_SONAME by default).
target_link_directories(aegon_jni PRIVATE
    "${AEGON_PREBUILT_DIR}"
)

target_link_options(aegon_jni PRIVATE
    -Wl,-z,max-page-size=16384
    -Wl,--exclude-libs,ALL
)

find_library(ANDROID_LOG_LIB log)

target_link_libraries(aegon_jni PRIVATE
    "-l:${AEGON_PREBUILT_NAME}"
    ${ANDROID_LOG_LIB}
)

set_property(TARGET aegon_jni APPEND PROPERTY LINK_DEPENDS "${AEGON_PREBUILT_LIB}")
