cmake_minimum_required(VERSION 3.21)
project(FaceStitcheCppDemo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The repository carries the OpenCV files needed by this demo in Env/opencv.
# The cache variables remain overridable for users who have another OpenCV
# installation, but a fresh configure starts from the bundled copy.
get_filename_component(FACESTITCHE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(FACESTITCHE_OPENCV_ROOT "${FACESTITCHE_ROOT}/Env/opencv")
set(_bundled_include_dir "${FACESTITCHE_OPENCV_ROOT}/include")
set(_bundled_library_dir "${FACESTITCHE_OPENCV_ROOT}/lib")
set(_bundled_runtime_dir "${FACESTITCHE_OPENCV_ROOT}/bin")

set(OPENCV_INCLUDE_DIR "${_bundled_include_dir}" CACHE PATH "OpenCV include directory")
set(OPENCV_LIBRARY_DIR "${_bundled_library_dir}" CACHE PATH "OpenCV library directory")
set(OPENCV_LIBRARY "opencv_world450" CACHE STRING "OpenCV library name or full path")

# Replace stale cache values whose directories are no longer available while
# preserving an explicitly selected non-bundled installation.
if(NOT EXISTS "${OPENCV_INCLUDE_DIR}")
    set(OPENCV_INCLUDE_DIR "${_bundled_include_dir}" CACHE PATH "OpenCV include directory" FORCE)
endif()
if(NOT EXISTS "${OPENCV_LIBRARY_DIR}")
    set(OPENCV_LIBRARY_DIR "${_bundled_library_dir}" CACHE PATH "OpenCV library directory" FORCE)
endif()

set(OPENCV_RUNTIME_DIR "")
if(EXISTS "${OPENCV_INCLUDE_DIR}" AND EXISTS "${OPENCV_LIBRARY_DIR}")
    # Do not retain a library discovered by an earlier configure after the
    # include/library directories have been changed.
    unset(OPENCV_LIBRARY_FILE CACHE)
    if(IS_ABSOLUTE "${OPENCV_LIBRARY}" AND EXISTS "${OPENCV_LIBRARY}")
        set(OPENCV_LIBRARY_FILE "${OPENCV_LIBRARY}")
    else()
        find_library(OPENCV_LIBRARY_FILE
            NAMES "${OPENCV_LIBRARY}" opencv_world450
            PATHS "${OPENCV_LIBRARY_DIR}"
            NO_DEFAULT_PATH)
    endif()
    if(NOT OPENCV_LIBRARY_FILE)
        message(FATAL_ERROR "OpenCV library not found in ${OPENCV_LIBRARY_DIR}")
    endif()
    set(OPENCV_INCLUDE_DIRS "${OPENCV_INCLUDE_DIR}")
    set(OPENCV_LIBS "${OPENCV_LIBRARY_FILE}")
    if(OPENCV_INCLUDE_DIR STREQUAL "${_bundled_include_dir}" AND
       OPENCV_LIBRARY_DIR STREQUAL "${_bundled_library_dir}" AND
       IS_DIRECTORY "${_bundled_runtime_dir}")
        set(OPENCV_RUNTIME_DIR "${_bundled_runtime_dir}")
    endif()
else()
    find_package(OpenCV REQUIRED)
    set(OPENCV_INCLUDE_DIRS ${OpenCV_INCLUDE_DIRS})
    set(OPENCV_LIBS ${OpenCV_LIBS})
endif()

add_executable(facestitche_demo demo.cpp)
target_link_libraries(facestitche_demo PRIVATE ${OPENCV_LIBS})
target_include_directories(facestitche_demo PRIVATE ${OPENCV_INCLUDE_DIRS})
if(MSVC)
    target_compile_options(facestitche_demo PRIVATE /utf-8)
endif()

# GitHub carries the runtime as a ZIP. The standalone archive can also
# carry the uncompressed DLL. Copy just the runtime beside the executable.
if(OPENCV_RUNTIME_DIR)
    set(runtime_dll "${OPENCV_RUNTIME_DIR}/opencv_world450.dll")
    if(NOT EXISTS "${runtime_dll}")
        set(runtime_zip "${OPENCV_RUNTIME_DIR}/opencv_world450.dll.zip")
        if(NOT EXISTS "${runtime_zip}")
            message(FATAL_ERROR "Missing bundled OpenCV runtime: ${runtime_zip}")
        endif()
        set(runtime_extract_dir "${CMAKE_CURRENT_BINARY_DIR}/opencv-runtime")
        file(MAKE_DIRECTORY "${runtime_extract_dir}")
        file(ARCHIVE_EXTRACT INPUT "${runtime_zip}" DESTINATION "${runtime_extract_dir}")
        set(runtime_dll "${runtime_extract_dir}/opencv_world450.dll")
        if(NOT EXISTS "${runtime_dll}")
            message(FATAL_ERROR "OpenCV ZIP must contain opencv_world450.dll at its root")
        endif()
    endif()
    add_custom_command(TARGET facestitche_demo POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${runtime_dll}" "$<TARGET_FILE_DIR:facestitche_demo>"
        COMMENT "Copying bundled OpenCV runtime")
endif()
