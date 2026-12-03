include_guard(GLOBAL)

# Build-time Program cooking for any CMake project that consumes VernonRuntime. Cooked Programs are target-specific (CPU
# objects are native code for one triple), so projects keep only DSL sources and cook into their binary tree.
#
# vernon_configure_program_cooker(PYTHON <interpreter> [PYTHON_PATH <dirs>...] [DEPENDS <files or targets>...])
#
# Selects the Python environment whose vernon_dsl cooks every asset. PYTHON_PATH entries precede each asset's own and
# replace any inherited PYTHONPATH, so cooks do not depend on the calling shell. DEPENDS re-cooks every asset when the
# cooker itself changes.
#
# vernon_add_program_asset(<name> SOURCE <file.py:declaration> TARGET <cooker target> OUTPUT_DIRECTORY <dir>
# [COOK_OPTIONS <cooker arguments>...] [PYTHON_PATH <dirs>...] [DEPENDS <files>...] [AFTER <assets>...]
# [MANIFEST_VARIABLE <variable>] [HEADER_VARIABLE <variable>])
#
# Cooks into OUTPUT_DIRECTORY, which then holds <directory name>.program.json and its artifacts, and creates the
# INTERFACE library <name>. Linking <name> orders the consumer after the cook; for a CPU Program it also links the
# cooked objects, which register their entries from static constructors.
#
# The cooked CPU objects call the Runtime's static entry registry, so <name> links the Runtime after them: GNU ld
# resolves archives in a single pass and an --as-needed linker drops a library nothing before it references. The Runtime
# is the consumer's VERNON_PROGRAM_RUNTIME property, or Vernon::Runtime where the property is unset.
#
# The cook re-runs when a Python source it imported or compiled changes, which the cooker reports in a depfile, or when
# a file in DEPENDS changes. List there the data files the declaration reads. AFTER cooks once the named assets have:
# cooks of one declaration for several targets compile the same frontend requests, and a later cook loads them from the
# compile cache the first one filled instead of compiling them beside it.
#
# A Host module asset (vd.program_asset(program=<imported @vd.host module>)) cooks for TARGET cpu. Its object registers
# the module's reflection table under the asset id, and OUTPUT_DIRECTORY also holds <directory name>.h, which CPU
# assets' consumers can include: <name> adds OUTPUT_DIRECTORY and the directory of vernon_host/reflect.h to their
# include path. HEADER_VARIABLE receives the header's path.
#
# VERNON_PROGRAM_COOK_PROFILE_DIRECTORY, when set, makes every cook write <name>.profile.json there: its wall time by
# phase and by stage, with each stage's cache outcome (program_asset_cli --profile).
#
# VERNON_PROGRAM_COOK_JOBS, when set, bounds how many stages each cook compiles at once (VERNON_DSL_COMPILE_JOBS);
# unset, a cook uses one per hardware thread. A build running N cooks side by side keeps the CPU to itself at about the
# hardware threads / N.

if(EMSCRIPTEN AND NOT DEFINED CMAKE_LINK_LIBRARY_USING_WHOLE_ARCHIVE)
    set(CMAKE_LINK_LIBRARY_USING_WHOLE_ARCHIVE
        "LINKER:--whole-archive" "<LINK_ITEM>" "LINKER:--no-whole-archive"
        CACHE INTERNAL "wasm-ld whole-archive link feature")
    set(CMAKE_LINK_LIBRARY_USING_WHOLE_ARCHIVE_SUPPORTED
        TRUE
        CACHE INTERNAL "")
endif()

function(vernon_configure_program_cooker)
    cmake_parse_arguments(
        COOKER
        ""
        "PYTHON"
        "PYTHON_PATH;DEPENDS"
        ${ARGN})
    if(COOKER_UNPARSED_ARGUMENTS OR NOT COOKER_PYTHON)
        message(FATAL_ERROR "vernon_configure_program_cooker requires PYTHON")
    endif()
    set_property(GLOBAL PROPERTY VERNON_PROGRAM_COOK_PYTHON "${COOKER_PYTHON}")
    set_property(GLOBAL PROPERTY VERNON_PROGRAM_COOK_PYTHON_PATH "${COOKER_PYTHON_PATH}")
    set_property(GLOBAL PROPERTY VERNON_PROGRAM_COOK_DEPENDS "${COOKER_DEPENDS}")
endfunction()

# The directory of vernon_host/reflect.h: beside this file in a checkout or an installed wheel, else as the cooker's
# vernon_dsl reports it.
function(
    _vernon_host_include_dir
    python
    environment
    result)
    foreach(candidate "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../python/vernon_dsl/hostlang/include"
                      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../hostlang/include")
        if(EXISTS "${candidate}/vernon_host/reflect.h")
            get_filename_component(candidate "${candidate}" ABSOLUTE)
            set(${result}
                "${candidate}"
                PARENT_SCOPE)
            return()
        endif()
    endforeach()
    string(
        REPLACE "$<SEMICOLON>"
                ";"
                configure_environment
                "${environment}")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "${configure_environment}" "${python}" -m vernon_dsl.hostlang include-dir
        OUTPUT_VARIABLE include_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE status)
    if(NOT
       status
       EQUAL
       0
       OR NOT EXISTS "${include_dir}/vernon_host/reflect.h")
        message(FATAL_ERROR "Cannot find vernon_host/reflect.h through ${python}")
    endif()
    set(${result}
        "${include_dir}"
        PARENT_SCOPE)
endfunction()

# Vernon::HostHeaders: the directory of vernon_host/*.h, for libraries whose C API uses Host ABI types (VhList,
# VhAllocator, VhType) without cooking a Host asset. Defined when the headers are beside this file.
function(_vernon_add_host_headers)
    if(TARGET VernonHostHeaders)
        return()
    endif()
    foreach(candidate "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../python/vernon_dsl/hostlang/include"
                      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../hostlang/include")
        if(EXISTS "${candidate}/vernon_host/reflect.h")
            get_filename_component(candidate "${candidate}" ABSOLUTE)
            add_library(VernonHostHeaders INTERFACE)
            target_include_directories(VernonHostHeaders INTERFACE "${candidate}")
            add_library(Vernon::HostHeaders ALIAS VernonHostHeaders)
            return()
        endif()
    endforeach()
endfunction()
_vernon_add_host_headers()

function(vernon_add_program_asset name)
    cmake_parse_arguments(
        ASSET
        ""
        "SOURCE;TARGET;OUTPUT_DIRECTORY;MANIFEST_VARIABLE;HEADER_VARIABLE"
        "COOK_OPTIONS;PYTHON_PATH;DEPENDS;AFTER"
        ${ARGN})
    if(CMAKE_VERSION VERSION_LESS 3.21)
        message(FATAL_ERROR "vernon_add_program_asset(${name}) requires CMake 3.21 for depfiles on every generator")
    endif()
    if(ASSET_UNPARSED_ARGUMENTS
       OR NOT ASSET_SOURCE
       OR NOT ASSET_TARGET
       OR NOT ASSET_OUTPUT_DIRECTORY)
        message(FATAL_ERROR "vernon_add_program_asset(${name}) requires SOURCE, TARGET and OUTPUT_DIRECTORY")
    endif()
    get_property(python GLOBAL PROPERTY VERNON_PROGRAM_COOK_PYTHON)
    if(NOT python)
        message(FATAL_ERROR "Call vernon_configure_program_cooker before vernon_add_program_asset(${name})")
    endif()
    set(archive_script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/VernonArchiveCpuProgram.cmake")
    get_property(configured_python_path GLOBAL PROPERTY VERNON_PROGRAM_COOK_PYTHON_PATH)
    get_property(cooker_dependencies GLOBAL PROPERTY VERNON_PROGRAM_COOK_DEPENDS)

    if(NOT
       ASSET_SOURCE
       MATCHES
       "^(.+\\.py):([A-Za-z_][A-Za-z0-9_]*)$")
        message(FATAL_ERROR "vernon_add_program_asset(${name}) SOURCE must be <file.py>:<declaration>")
    endif()
    set(declaration "${CMAKE_MATCH_2}")
    get_filename_component(source_file "${CMAKE_MATCH_1}" ABSOLUTE)
    set(source_reference "${source_file}:${declaration}")
    get_filename_component(
        output_directory
        "${ASSET_OUTPUT_DIRECTORY}"
        ABSOLUTE
        BASE_DIR
        "${CMAKE_CURRENT_BINARY_DIR}")
    get_filename_component(output_name "${output_directory}" NAME)
    set(manifest "${output_directory}/${output_name}.program.json")

    set(python_path ${ASSET_PYTHON_PATH} ${configured_python_path})
    if(python_path)
        if(CMAKE_HOST_WIN32)
            list(
                JOIN
                python_path
                "$<SEMICOLON>"
                python_path)
        else()
            list(
                JOIN
                python_path
                ":"
                python_path)
        endif()
        set(environment "PYTHONPATH=${python_path}")
    else()
        set(environment "--unset=PYTHONPATH")
    endif()

    set(jobs_environment)
    if(VERNON_PROGRAM_COOK_JOBS)
        set(jobs_environment "VERNON_DSL_COMPILE_JOBS=${VERNON_PROGRAM_COOK_JOBS}")
    endif()

    set(outputs "${manifest}")
    set(profile_option)
    if(VERNON_PROGRAM_COOK_PROFILE_DIRECTORY)
        set(profile_option --profile "${VERNON_PROGRAM_COOK_PROFILE_DIRECTORY}/${name}.profile.json")
    endif()
    set(archive_command)
    if(ASSET_TARGET STREQUAL "cpu")
        set(archive
            "${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}${name}_program_objects${CMAKE_STATIC_LIBRARY_SUFFIX}"
        )
        if(MSVC)
            set(archiver_flavor msvc)
        else()
            set(archiver_flavor ar)
        endif()
        list(APPEND outputs "${archive}")
        set(archive_command COMMAND "${CMAKE_COMMAND}" "-DMANIFEST=${manifest}" "-DARCHIVE=${archive}"
                            "-DARCHIVER=${CMAKE_AR}" "-DARCHIVER_FLAVOR=${archiver_flavor}" -P "${archive_script}")
    endif()

    set(depfile "${CMAKE_CURRENT_BINARY_DIR}/${name}.program.d")
    cmake_policy(PUSH)
    cmake_policy(SET CMP0116 NEW)
    add_custom_command(
        OUTPUT ${outputs}
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${output_directory}"
        COMMAND
            "${CMAKE_COMMAND}" -E env "${environment}" ${jobs_environment} "${python}" -m vernon_dsl.program_asset_cli
            "${source_reference}" --target "${ASSET_TARGET}" ${ASSET_COOK_OPTIONS} --output "${output_directory}"
            --depfile "${depfile}" ${profile_option} ${archive_command}
        DEPENDS "${source_file}"
                ${ASSET_DEPENDS}
                ${cooker_dependencies}
                "${archive_script}"
        DEPFILE "${depfile}"
        COMMENT "Cooking ${ASSET_TARGET} Program ${ASSET_SOURCE}"
        VERBATIM)
    cmake_policy(POP)
    add_custom_target(${name}-cook DEPENDS ${outputs})
    foreach(earlier IN LISTS ASSET_AFTER)
        add_dependencies(${name}-cook ${earlier}-cook)
    endforeach()
    add_library(${name} INTERFACE)
    add_dependencies(${name} ${name}-cook)
    if(ASSET_TARGET STREQUAL "cpu")
        if(CMAKE_VERSION VERSION_LESS 3.24)
            message(FATAL_ERROR "Linking CPU Program ${name} requires CMake 3.24 for the WHOLE_ARCHIVE link feature")
        endif()
        # Nothing references the objects' registration constructors, so a plain archive link would drop every member.
        set(runtime "$<TARGET_PROPERTY:VERNON_PROGRAM_RUNTIME>")
        target_link_libraries(
            ${name} INTERFACE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${archive}>"
                              "$<IF:$<BOOL:${runtime}>,${runtime},$<TARGET_NAME_IF_EXISTS:Vernon::Runtime>>")
        _vernon_host_include_dir("${python}" "${environment}" host_include_dir)
        file(MAKE_DIRECTORY "${output_directory}")
        target_include_directories(${name} INTERFACE "${output_directory}" "${host_include_dir}")
    endif()
    if(ASSET_MANIFEST_VARIABLE)
        set(${ASSET_MANIFEST_VARIABLE}
            "${manifest}"
            PARENT_SCOPE)
    endif()
    if(ASSET_HEADER_VARIABLE)
        set(${ASSET_HEADER_VARIABLE}
            "${output_directory}/${output_name}.h"
            PARENT_SCOPE)
    endif()
endfunction()
