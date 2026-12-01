# The Runtime's backends: which ones a platform supports, which ones a build compiles, and which graphics backend a host
# creates when it is not told otherwise. Shared by VernonDSL's own build and by every engine that adds the Runtime, so
# that both decide alike.
#
# Inputs (cache): VERNON_RUNTIME_BACKENDS  ALL_AVAILABLE compiles every backend the platform supports, so a host picks
# one at run time; SELECTED compiles only the CPU, VERNON_GRAPHICS_BACKEND and VERNON_COMPUTE_BACKEND, and an engine
# cooks its Programs for those alone. VERNON_GRAPHICS_BACKEND  AUTO, VULKAN, DIRECTX12, METAL, OPENGL, OPENGLES or NONE:
# the graphics backend a host creates by default. AUTO is Metal on Apple, OpenGL ES on the web and Vulkan elsewhere.
# VERNON_COMPUTE_BACKEND   AUTO, CUDA or NONE: the one compute backend. AUTO is CUDA where the platform runs it.
#
# Outputs (internal cache, readable after add_subdirectory): VERNON_ENABLE_{CUDA,VULKAN,DIRECTX12,METAL}_RUNTIME whether
# the backend is compiled. VERNON_DEFAULT_GRAPHICS_BACKEND                      the resolved graphics backend, or NONE.
# VERNON_GRAPHICS_TARGETS                              the Program cook targets of the compiled graphics backends.
# VERNON_COMPUTE_TARGET                                the Program cook target of the compute backend, or empty.
#
# The OpenGL backend is always compiled: it is woven through the Runtime's dispatch and Program loading, and adopting a
# host's context costs nothing until a host asks for it. SELECTED leaves it uncooked unless it is the selection.

set(_vernon_backend_names
    CUDA
    VULKAN
    DIRECTX12
    METAL)

# Whether a host on this platform may compile `backend` (CUDA, VULKAN, DIRECTX12, METAL, OPENGL or OPENGLES).
function(
    _vernon_backend_supported
    backend
    profile
    ios
    out)
    set(supported OFF)
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" processor)
    if(backend STREQUAL "CUDA")
        if(NOT
           profile
           STREQUAL
           "web"
           AND ((CMAKE_SYSTEM_NAME STREQUAL "Linux" AND processor MATCHES "^(aarch64|amd64|arm64|x86_64)$")
                OR (WIN32 AND processor MATCHES "^(amd64|x64|x86_64)$")))
            set(supported ON)
        endif()
    elseif(backend STREQUAL "VULKAN")
        if(NOT
           profile
           STREQUAL
           "web"
           AND NOT ios)
            set(supported ON)
        endif()
    elseif(backend STREQUAL "DIRECTX12")
        if(WIN32 AND profile STREQUAL "desktop")
            set(supported ON)
        endif()
    elseif(backend STREQUAL "METAL")
        if((APPLE OR ios)
           AND NOT
               profile
               STREQUAL
               "web")
            set(supported ON)
        endif()
    elseif(backend STREQUAL "OPENGL")
        if(profile STREQUAL "desktop")
            set(supported ON)
        endif()
    elseif(backend STREQUAL "OPENGLES")
        set(supported ON)
    endif()
    set(${out}
        ${supported}
        PARENT_SCOPE)
endfunction()

# Whether ALL_AVAILABLE compiles `backend`: the desktop profile compiles everything it supports, a mobile one only its
# platform's own graphics backend.
function(
    _vernon_backend_available
    backend
    profile
    ios
    out)
    _vernon_backend_supported(
        ${backend}
        "${profile}"
        ${ios}
        supported)
    if(supported AND profile STREQUAL "mobile")
        if(backend STREQUAL "CUDA" OR backend STREQUAL "DIRECTX12")
            set(supported OFF)
        elseif(backend STREQUAL "VULKAN" AND (APPLE OR ios))
            set(supported OFF)
        endif()
    endif()
    set(${out}
        ${supported}
        PARENT_SCOPE)
endfunction()

function(_vernon_backend_cache_inputs)
    set(VERNON_RUNTIME_BACKENDS
        ALL_AVAILABLE
        CACHE STRING "Runtime backends to compile: ALL_AVAILABLE or SELECTED")
    set_property(CACHE VERNON_RUNTIME_BACKENDS PROPERTY STRINGS ALL_AVAILABLE SELECTED)
    set(VERNON_GRAPHICS_BACKEND
        AUTO
        CACHE STRING "Default graphics backend: AUTO, VULKAN, DIRECTX12, METAL, OPENGL, OPENGLES or NONE")
    set_property(
        CACHE VERNON_GRAPHICS_BACKEND
        PROPERTY STRINGS
                 AUTO
                 VULKAN
                 DIRECTX12
                 METAL
                 OPENGL
                 OPENGLES
                 NONE)
    set(VERNON_COMPUTE_BACKEND
        AUTO
        CACHE STRING "Compute backend: AUTO, CUDA or NONE")
    set_property(
        CACHE VERNON_COMPUTE_BACKEND
        PROPERTY STRINGS
                 AUTO
                 CUDA
                 NONE)
    if(NOT
       VERNON_RUNTIME_BACKENDS
       MATCHES
       "^(ALL_AVAILABLE|SELECTED)$")
        message(FATAL_ERROR "VERNON_RUNTIME_BACKENDS must be ALL_AVAILABLE or SELECTED")
    endif()
    if(NOT
       VERNON_GRAPHICS_BACKEND
       MATCHES
       "^(AUTO|VULKAN|DIRECTX12|METAL|OPENGL|OPENGLES|NONE)$")
        message(FATAL_ERROR "VERNON_GRAPHICS_BACKEND must be AUTO, VULKAN, DIRECTX12, METAL, OPENGL, OPENGLES or NONE")
    endif()
    if(NOT
       VERNON_COMPUTE_BACKEND
       MATCHES
       "^(AUTO|CUDA|NONE)$")
        message(FATAL_ERROR "VERNON_COMPUTE_BACKEND must be AUTO, CUDA or NONE")
    endif()
endfunction()

function(
    _vernon_resolved_graphics
    profile
    ios
    out)
    set(graphics "${VERNON_GRAPHICS_BACKEND}")
    if(graphics STREQUAL "AUTO")
        if(APPLE OR ios)
            set(graphics METAL)
        elseif(profile STREQUAL "web")
            set(graphics OPENGLES)
        else()
            set(graphics VULKAN)
        endif()
    endif()
    set(${out}
        ${graphics}
        PARENT_SCOPE)
endfunction()

# Whether the build compiles Metal, decided before project() so that it can enable the Objective-C languages. The
# profile may not be cached yet; it defaults to mobile on iOS and desktop elsewhere, as the Runtime's does.
function(vernon_backends_metal_requested ios out)
    _vernon_backend_cache_inputs()
    set(profile desktop)
    if(ios)
        set(profile mobile)
    endif()
    if(DEFINED VERNON_RUNTIME_PROFILE)
        set(profile "${VERNON_RUNTIME_PROFILE}")
    endif()
    set(requested OFF)
    _vernon_backend_supported(
        METAL
        "${profile}"
        ${ios}
        supported)
    if(supported)
        _vernon_resolved_graphics("${profile}" ${ios} graphics)
        if(VERNON_RUNTIME_BACKENDS STREQUAL "ALL_AVAILABLE" OR graphics STREQUAL "METAL")
            set(requested ON)
        endif()
    endif()
    set(${out}
        ${requested}
        PARENT_SCOPE)
endfunction()

# Resolves the inputs for runtime profile `profile` (desktop, mobile or web) and sets the outputs above.
function(vernon_resolve_backends profile ios)
    _vernon_backend_cache_inputs()
    foreach(backend IN LISTS _vernon_backend_names)
        get_property(
            type
            CACHE VERNON_ENABLE_${backend}_RUNTIME
            PROPERTY TYPE)
        if(type
           AND NOT
               type
               STREQUAL
               "INTERNAL")
            message(
                FATAL_ERROR
                    "VERNON_ENABLE_${backend}_RUNTIME is no longer an option: set VERNON_RUNTIME_BACKENDS, "
                    "VERNON_GRAPHICS_BACKEND and VERNON_COMPUTE_BACKEND instead, and remove it from the "
                    "cache (cmake -U VERNON_ENABLE_${backend}_RUNTIME).")
        endif()
    endforeach()

    _vernon_resolved_graphics("${profile}" ${ios} graphics)
    if(NOT
       graphics
       STREQUAL
       "NONE")
        _vernon_backend_supported(
            ${graphics}
            "${profile}"
            ${ios}
            supported)
        if(NOT supported)
            message(FATAL_ERROR "VERNON_GRAPHICS_BACKEND=${graphics} is not supported by the ${profile} profile on "
                                "${CMAKE_SYSTEM_NAME}")
        endif()
    endif()
    set(compute "${VERNON_COMPUTE_BACKEND}")
    _vernon_backend_supported(
        CUDA
        "${profile}"
        ${ios}
        cuda_supported)
    if(compute STREQUAL "AUTO")
        set(compute NONE)
        if(cuda_supported)
            set(compute CUDA)
        endif()
    elseif(compute STREQUAL "CUDA" AND NOT cuda_supported)
        message(FATAL_ERROR "VERNON_COMPUTE_BACKEND=CUDA is not supported by the ${profile} profile on "
                            "${CMAKE_SYSTEM_NAME}")
    endif()

    set(targets)
    foreach(backend IN LISTS _vernon_backend_names)
        set(enabled OFF)
        if(backend STREQUAL "CUDA")
            if(compute STREQUAL "CUDA")
                set(enabled ON)
            endif()
        elseif(VERNON_RUNTIME_BACKENDS STREQUAL "ALL_AVAILABLE")
            _vernon_backend_available(
                ${backend}
                "${profile}"
                ${ios}
                enabled)
        elseif(graphics STREQUAL backend)
            set(enabled ON)
        endif()
        set(VERNON_ENABLE_${backend}_RUNTIME
            ${enabled}
            CACHE INTERNAL "Whether the Runtime compiles the ${backend} backend")
    endforeach()

    if(VERNON_RUNTIME_BACKENDS STREQUAL "ALL_AVAILABLE")
        if(profile STREQUAL "desktop")
            list(APPEND targets opengl)
        else()
            list(APPEND targets opengles)
        endif()
        foreach(pair IN ITEMS "VULKAN|vulkan" "DIRECTX12|directx" "METAL|metal")
            string(
                REPLACE "|"
                        ";"
                        pair
                        "${pair}")
            list(
                GET
                pair
                0
                backend)
            list(
                GET
                pair
                1
                target)
            if(VERNON_ENABLE_${backend}_RUNTIME)
                list(APPEND targets ${target})
            endif()
        endforeach()
    elseif(
        NOT
        graphics
        STREQUAL
        "NONE")
        string(TOLOWER "${graphics}" target)
        if(target STREQUAL "directx12")
            set(target directx)
        endif()
        list(APPEND targets ${target})
    endif()
    set(compute_target)
    if(compute STREQUAL "CUDA")
        set(compute_target cuda)
    endif()
    set(VERNON_DEFAULT_GRAPHICS_BACKEND
        ${graphics}
        CACHE INTERNAL "The graphics backend a host creates by default")
    set(VERNON_GRAPHICS_TARGETS
        "${targets}"
        CACHE INTERNAL "The Program cook targets of the compiled graphics backends")
    set(VERNON_COMPUTE_TARGET
        "${compute_target}"
        CACHE INTERNAL "The Program cook target of the compute backend")
    message(STATUS "Vernon backends: ${VERNON_RUNTIME_BACKENDS}, graphics ${graphics} (cooked for ${targets}), "
                   "compute ${compute}")
endfunction()
