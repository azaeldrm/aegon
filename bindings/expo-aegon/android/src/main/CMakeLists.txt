cmake_minimum_required(VERSION 3.22.1)
project(aegon_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED AEGON_PREBUILT_LIB OR "${AEGON_PREBUILT_LIB}" STREQUAL "")
    if(DEFINED AEGON_STAGED_LIB_DIR AND NOT "${AEGON_STAGED_LIB_DIR}" STREQUAL "")
        set(AEGON_PREBUILT_LIB "${AEGON_STAGED_LIB_DIR}/${ANDROID_ABI}/libaegon.so")
    else()
        set(AEGON_PREBUILT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/../../prebuilt/lib/${ANDROID_ABI}/libaegon.so")
    endif()
endif()

if(NOT EXISTS "${AEGON_PREBUILT_LIB}")
    message(FATAL_ERROR
        "Missing staged ${AEGON_PREBUILT_LIB}.\n"
        "Install a prebuilt expo-aegon release tarball, pass -PaegonPrebuiltDir=<dir>, "
        "or run 'bindings/expo-aegon/scripts/sync-libs.sh' to populate android/prebuilt/."
    )
endif()

if(NOT DEFINED AEGON_INCLUDE_DIR OR "${AEGON_INCLUDE_DIR}" STREQUAL "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../prebuilt/include/aegon.h")
        set(AEGON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../prebuilt/include")
    else()
        set(AEGON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include")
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
    cpp/aegon_jni.cpp
)

target_include_directories(aegon_jni PRIVATE
    "${AEGON_INCLUDE_DIR}"
)

set(AEGON_PREFIX_MAP_FLAGS
    "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=/aegon-expo"
    "-ffile-prefix-map=${AEGON_INCLUDE_DIR}=/aegon-include"
    "-ffile-prefix-map=${CMAKE_BINARY_DIR}=/aegon-build"
)
if(DEFINED ANDROID_NDK AND NOT "${ANDROID_NDK}" STREQUAL "")
    list(APPEND AEGON_PREFIX_MAP_FLAGS "-ffile-prefix-map=${ANDROID_NDK}=/android-ndk")
endif()

target_compile_options(aegon_jni PRIVATE
    -Wall
    -Wextra
    -Wno-unused-parameter
    -fvisibility=hidden
    ${AEGON_PREFIX_MAP_FLAGS}
)

# Android 15+ 16 KB LOAD alignment and zero host-path / STL leakage.
# Link libaegon.so via -L/-l:libaegon.so so DT_NEEDED records the bare soname "libaegon.so".
# -Wl,--exclude-libs,ALL keeps statically linked libc++_static symbols private to libaegon_jni.so.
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
