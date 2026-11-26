# Packs the relocatable objects referenced by a cooked CPU Program manifest into one archive. Object names are content
# hashes known only after cooking, so build rules link this fixed-name archive instead.
#
# Inputs: MANIFEST, ARCHIVE, ARCHIVER, ARCHIVER_FLAVOR (msvc or ar).
foreach(
    input
    MANIFEST
    ARCHIVE
    ARCHIVER
    ARCHIVER_FLAVOR)
    if(NOT ${input})
        message(FATAL_ERROR "VernonArchiveCpuProgram.cmake requires -D${input}")
    endif()
endforeach()

get_filename_component(asset_dir "${MANIFEST}" DIRECTORY)
file(READ "${MANIFEST}" document)
# Every string(JSON) call parses its whole input, and a manifest runs to hundreds of MB, so the small blobs member is
# taken out once and the per-blob queries parse only it.
string(
    JSON
    blobs
    ERROR_VARIABLE
    blob_error
    GET
    "${document}"
    blobs)
unset(document)
if(NOT blob_error)
    string(JSON blob_count LENGTH "${blobs}")
endif()
if(blob_error OR blob_count EQUAL 0)
    message(FATAL_ERROR "CPU Program manifest has no blobs: ${MANIFEST}")
endif()

set(objects)
math(EXPR last_blob_index "${blob_count} - 1")
foreach(blob_index RANGE 0 ${last_blob_index})
    string(
        JSON
        blob_id
        MEMBER
        "${blobs}"
        ${blob_index})
    string(
        JSON
        blob_uri
        ERROR_VARIABLE
        uri_error
        GET
        "${blobs}"
        "${blob_id}"
        location
        uri)
    if(NOT uri_error AND blob_uri MATCHES "\\.(o|obj)$")
        list(APPEND objects "${asset_dir}/${blob_uri}")
    endif()
endforeach()
if(NOT objects)
    message(FATAL_ERROR "CPU Program manifest has no relocatable objects: ${MANIFEST}")
endif()

file(REMOVE "${ARCHIVE}")
if(ARCHIVER_FLAVOR STREQUAL "msvc")
    # A Program's objects overflow the 32767-character Windows command line, so lib.exe reads them from a response file.
    # POSIX argument limits are megabytes, and Apple's ar takes no response files.
    set(response "${ARCHIVE}.rsp")
    set(response_lines)
    foreach(object IN LISTS objects)
        string(APPEND response_lines "\"${object}\"\n")
    endforeach()
    file(WRITE "${response}" "${response_lines}")
    execute_process(COMMAND "${ARCHIVER}" /NOLOGO "/OUT:${ARCHIVE}" "@${response}" RESULT_VARIABLE archive_result)
else()
    execute_process(COMMAND "${ARCHIVER}" rcs "${ARCHIVE}" ${objects} RESULT_VARIABLE archive_result)
endif()
if(NOT
   archive_result
   EQUAL
   0)
    message(FATAL_ERROR "Archiving CPU Program objects failed (${archive_result}): ${MANIFEST}")
endif()
