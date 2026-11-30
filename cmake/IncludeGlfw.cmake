include_guard(GLOBAL)

set(GLFW_REPOSITORY
    "https://github.com/glfw/glfw.git"
    CACHE STRING "GLFW repository to fetch")
set(GLFW_REVISION
    "3.4"
    CACHE STRING "GLFW dependency revision")

function(include_glfw)
    include(FetchContent)
    set(GLFW_BUILD_DOCS
        OFF
        CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES
        OFF
        CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS
        OFF
        CACHE BOOL "" FORCE)
    set(GLFW_INSTALL
        OFF
        CACHE BOOL "" FORCE)
    FetchContent_Declare(
        glfw
        GIT_REPOSITORY "${GLFW_REPOSITORY}"
        GIT_TAG "${GLFW_REVISION}"
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(glfw)
    # GLFW compiles as strict C99 and restores POSIX 2008 on Linux with _DEFAULT_SOURCE, which glibc only knows from
    # 2.19. The same features are _BSD_SOURCE, _SVID_SOURCE and _POSIX_C_SOURCE=200809L to manylinux2014's glibc 2.17;
    # newer glibc accepts them without a deprecation warning beside _DEFAULT_SOURCE.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(glfw PRIVATE _BSD_SOURCE _SVID_SOURCE _POSIX_C_SOURCE=200809L)
    endif()
    # Linux 4.4 split the input event codes GLFW's Wayland backend includes out of <linux/input.h>; older kernel
    # headers, such as manylinux2014's 3.10, still define them there.
    if(GLFW_BUILD_WAYLAND)
        include(CheckIncludeFile)
        check_include_file(linux/input-event-codes.h VERNON_HAVE_LINUX_INPUT_EVENT_CODES)
        if(NOT VERNON_HAVE_LINUX_INPUT_EVENT_CODES)
            set(compat_dir "${CMAKE_CURRENT_BINARY_DIR}/glfw-compat")
            file(WRITE "${compat_dir}/linux/input-event-codes.h" "#include <linux/input.h>\n")
            target_include_directories(glfw PRIVATE "${compat_dir}")
        endif()
    endif()
endfunction()
