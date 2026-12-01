#include "hal/opengl/opengl_driver.h"

#include <type_traits>

namespace vernon::hal::opengl {
namespace {

template <typename Function>
bool loadProc(const VernonOpenGLContextCallbacks &callbacks, Function &function, const char *name, std::string &error) {
    function = reinterpret_cast<Function>(callbacks.get_proc_address(callbacks.user_data, name));
    if (function)
        return true;
    error = std::string("external OpenGL context is missing ") + name;
    return false;
}

} // namespace

bool loadDriver(const VernonOpenGLContextCallbacks &callbacks, Driver &driver, std::string &error) {
    if (callbacks.struct_size < sizeof(VernonOpenGLContextCallbacks) || !callbacks.make_current ||
        !callbacks.get_proc_address) {
        error = "external OpenGL context callbacks are missing";
        return false;
    }
    try {
        callbacks.make_current(callbacks.user_data);
#define LOAD(member, name)                                                                                             \
    if (!loadProc(callbacks, driver.member, name, error))                                                              \
    return false
        driver.getError =
            reinterpret_cast<decltype(driver.getError)>(callbacks.get_proc_address(callbacks.user_data, "glGetError"));
        LOAD(createShader, "glCreateShader");
        LOAD(shaderSource, "glShaderSource");
        LOAD(compileShader, "glCompileShader");
        LOAD(getShaderiv, "glGetShaderiv");
        LOAD(getShaderInfoLog, "glGetShaderInfoLog");
        LOAD(deleteShader, "glDeleteShader");
        LOAD(createProgram, "glCreateProgram");
        LOAD(attachShader, "glAttachShader");
        LOAD(linkProgram, "glLinkProgram");
        LOAD(getProgramiv, "glGetProgramiv");
        LOAD(getProgramInfoLog, "glGetProgramInfoLog");
        LOAD(deleteProgram, "glDeleteProgram");
        LOAD(useProgram, "glUseProgram");
        LOAD(getIntegerv, "glGetIntegerv");
        LOAD(getStringi, "glGetStringi");
        driver.getInternalformativ = reinterpret_cast<decltype(driver.getInternalformativ)>(
            callbacks.get_proc_address(callbacks.user_data, "glGetInternalformativ"));
        LOAD(genBuffers, "glGenBuffers");
        LOAD(deleteBuffers, "glDeleteBuffers");
        LOAD(bindBuffer, "glBindBuffer");
        LOAD(bufferData, "glBufferData");
        LOAD(bufferSubData, "glBufferSubData");
        driver.copyBufferSubData = reinterpret_cast<decltype(driver.copyBufferSubData)>(
            callbacks.get_proc_address(callbacks.user_data, "glCopyBufferSubData"));
        driver.copyImageSubData = reinterpret_cast<decltype(driver.copyImageSubData)>(
            callbacks.get_proc_address(callbacks.user_data, "glCopyImageSubData"));
        LOAD(mapBufferRange, "glMapBufferRange");
        LOAD(unmapBuffer, "glUnmapBuffer");
        LOAD(bindBufferBase, "glBindBufferBase");
        LOAD(bindBufferRange, "glBindBufferRange");
        LOAD(genVertexArrays, "glGenVertexArrays");
        LOAD(deleteVertexArrays, "glDeleteVertexArrays");
        LOAD(bindVertexArray, "glBindVertexArray");
        LOAD(enableVertexAttribArray, "glEnableVertexAttribArray");
        LOAD(disableVertexAttribArray, "glDisableVertexAttribArray");
        LOAD(vertexAttribPointer, "glVertexAttribPointer");
        LOAD(vertexAttribIPointer, "glVertexAttribIPointer");
        driver.vertexAttribLPointer = reinterpret_cast<decltype(driver.vertexAttribLPointer)>(
            callbacks.get_proc_address(callbacks.user_data, "glVertexAttribLPointer"));
        LOAD(vertexAttribDivisor, "glVertexAttribDivisor");
        LOAD(genFramebuffers, "glGenFramebuffers");
        LOAD(deleteFramebuffers, "glDeleteFramebuffers");
        LOAD(bindFramebuffer, "glBindFramebuffer");
        LOAD(framebufferTexture2D, "glFramebufferTexture2D");
        LOAD(framebufferTextureLayer, "glFramebufferTextureLayer");
        LOAD(checkFramebufferStatus, "glCheckFramebufferStatus");
        LOAD(drawBuffers, "glDrawBuffers");
        LOAD(readBuffer, "glReadBuffer");
        driver.blitFramebuffer = reinterpret_cast<decltype(driver.blitFramebuffer)>(
            callbacks.get_proc_address(callbacks.user_data, "glBlitFramebuffer"));
        driver.invalidateFramebuffer = reinterpret_cast<decltype(driver.invalidateFramebuffer)>(
            callbacks.get_proc_address(callbacks.user_data, "glInvalidateFramebuffer"));
        LOAD(clearBufferfv, "glClearBufferfv");
        LOAD(clearBufferiv, "glClearBufferiv");
        LOAD(clearBufferuiv, "glClearBufferuiv");
        LOAD(clearBufferfi, "glClearBufferfi");
        LOAD(enable, "glEnable");
        LOAD(disable, "glDisable");
        LOAD(depthFunc, "glDepthFunc");
        LOAD(depthMask, "glDepthMask");
        LOAD(cullFace, "glCullFace");
        LOAD(frontFace, "glFrontFace");
        LOAD(polygonOffset, "glPolygonOffset");
        LOAD(stencilFuncSeparate, "glStencilFuncSeparate");
        LOAD(stencilOpSeparate, "glStencilOpSeparate");
        LOAD(stencilMaskSeparate, "glStencilMaskSeparate");
        LOAD(blendFuncSeparate, "glBlendFuncSeparate");
        LOAD(blendEquationSeparate, "glBlendEquationSeparate");
        LOAD(colorMask, "glColorMask");
        driver.enablei =
            reinterpret_cast<decltype(driver.enablei)>(callbacks.get_proc_address(callbacks.user_data, "glEnablei"));
        driver.disablei =
            reinterpret_cast<decltype(driver.disablei)>(callbacks.get_proc_address(callbacks.user_data, "glDisablei"));
        driver.blendFuncSeparatei = reinterpret_cast<decltype(driver.blendFuncSeparatei)>(
            callbacks.get_proc_address(callbacks.user_data, "glBlendFuncSeparatei"));
        driver.blendEquationSeparatei = reinterpret_cast<decltype(driver.blendEquationSeparatei)>(
            callbacks.get_proc_address(callbacks.user_data, "glBlendEquationSeparatei"));
        driver.colorMaski = reinterpret_cast<decltype(driver.colorMaski)>(
            callbacks.get_proc_address(callbacks.user_data, "glColorMaski"));
        LOAD(viewport, "glViewport");
        LOAD(scissor, "glScissor");
        LOAD(drawArrays, "glDrawArrays");
        LOAD(drawArraysInstanced, "glDrawArraysInstanced");
        LOAD(drawElementsInstanced, "glDrawElementsInstanced");
        driver.drawElementsInstancedBaseVertex = reinterpret_cast<decltype(driver.drawElementsInstancedBaseVertex)>(
            callbacks.get_proc_address(callbacks.user_data, "glDrawElementsInstancedBaseVertex"));
        driver.drawElementsInstancedBaseVertexBaseInstance =
            reinterpret_cast<decltype(driver.drawElementsInstancedBaseVertexBaseInstance)>(
                callbacks.get_proc_address(callbacks.user_data, "glDrawElementsInstancedBaseVertexBaseInstance"));
        driver.drawArraysInstancedBaseInstance = reinterpret_cast<decltype(driver.drawArraysInstancedBaseInstance)>(
            callbacks.get_proc_address(callbacks.user_data, "glDrawArraysInstancedBaseInstance"));
        LOAD(getUniformLocation, "glGetUniformLocation");
        LOAD(getUniformBlockIndex, "glGetUniformBlockIndex");
        LOAD(uniformBlockBinding, "glUniformBlockBinding");
        LOAD(uniform1fv, "glUniform1fv");
        LOAD(uniform2fv, "glUniform2fv");
        LOAD(uniform3fv, "glUniform3fv");
        LOAD(uniform4fv, "glUniform4fv");
        LOAD(uniform1iv, "glUniform1iv");
        LOAD(uniform2iv, "glUniform2iv");
        LOAD(uniform3iv, "glUniform3iv");
        LOAD(uniform4iv, "glUniform4iv");
        LOAD(uniform1uiv, "glUniform1uiv");
        LOAD(uniform2uiv, "glUniform2uiv");
        LOAD(uniform3uiv, "glUniform3uiv");
        LOAD(uniform4uiv, "glUniform4uiv");
        LOAD(uniformMatrix2fv, "glUniformMatrix2fv");
        LOAD(uniformMatrix2x3fv, "glUniformMatrix2x3fv");
        LOAD(uniformMatrix2x4fv, "glUniformMatrix2x4fv");
        LOAD(uniformMatrix3x2fv, "glUniformMatrix3x2fv");
        LOAD(uniformMatrix3fv, "glUniformMatrix3fv");
        LOAD(uniformMatrix3x4fv, "glUniformMatrix3x4fv");
        LOAD(uniformMatrix4x2fv, "glUniformMatrix4x2fv");
        LOAD(uniformMatrix4x3fv, "glUniformMatrix4x3fv");
        LOAD(uniformMatrix4fv, "glUniformMatrix4fv");
        LOAD(uniform1i, "glUniform1i");
        LOAD(activeTexture, "glActiveTexture");
        LOAD(genTextures, "glGenTextures");
        LOAD(deleteTextures, "glDeleteTextures");
        LOAD(bindTexture, "glBindTexture");
        driver.textureView = reinterpret_cast<decltype(driver.textureView)>(
            callbacks.get_proc_address(callbacks.user_data, "glTextureView"));
        driver.bindImageTexture = reinterpret_cast<decltype(driver.bindImageTexture)>(
            callbacks.get_proc_address(callbacks.user_data, "glBindImageTexture"));
        LOAD(texImage2D, "glTexImage2D");
        LOAD(texImage3D, "glTexImage3D");
        driver.texStorage2D = reinterpret_cast<decltype(driver.texStorage2D)>(
            callbacks.get_proc_address(callbacks.user_data, "glTexStorage2D"));
        driver.texStorage3D = reinterpret_cast<decltype(driver.texStorage3D)>(
            callbacks.get_proc_address(callbacks.user_data, "glTexStorage3D"));
        LOAD(texSubImage2D, "glTexSubImage2D");
        LOAD(texSubImage3D, "glTexSubImage3D");
        driver.compressedTexSubImage2D = reinterpret_cast<decltype(driver.compressedTexSubImage2D)>(
            callbacks.get_proc_address(callbacks.user_data, "glCompressedTexSubImage2D"));
        driver.compressedTexSubImage3D = reinterpret_cast<decltype(driver.compressedTexSubImage3D)>(
            callbacks.get_proc_address(callbacks.user_data, "glCompressedTexSubImage3D"));
        driver.getCompressedTexImage = reinterpret_cast<decltype(driver.getCompressedTexImage)>(
            callbacks.get_proc_address(callbacks.user_data, "glGetCompressedTexImage"));
        LOAD(texParameteri, "glTexParameteri");
        LOAD(generateMipmap, "glGenerateMipmap");
        LOAD(pixelStorei, "glPixelStorei");
        LOAD(readPixels, "glReadPixels");
        LOAD(genSamplers, "glGenSamplers");
        LOAD(deleteSamplers, "glDeleteSamplers");
        LOAD(samplerParameteri, "glSamplerParameteri");
        LOAD(bindSampler, "glBindSampler");
        LOAD(finish, "glFinish");
        LOAD(fenceSync, "glFenceSync");
        LOAD(clientWaitSync, "glClientWaitSync");
        LOAD(deleteSync, "glDeleteSync");
#undef LOAD
        driver.dispatchCompute = reinterpret_cast<decltype(driver.dispatchCompute)>(
            callbacks.get_proc_address(callbacks.user_data, "glDispatchCompute"));
        driver.dispatchComputeIndirect = reinterpret_cast<decltype(driver.dispatchComputeIndirect)>(
            callbacks.get_proc_address(callbacks.user_data, "glDispatchComputeIndirect"));
        driver.memoryBarrier = reinterpret_cast<decltype(driver.memoryBarrier)>(
            callbacks.get_proc_address(callbacks.user_data, "glMemoryBarrier"));
        const auto optional = [&](auto &pointer, const char *name) {
            pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(
                callbacks.get_proc_address(callbacks.user_data, name));
        };
        optional(driver.clampColor, "glClampColor");
        optional(driver.bindVertexBuffer, "glBindVertexBuffer");
        optional(driver.vertexAttribFormat, "glVertexAttribFormat");
        optional(driver.vertexAttribIFormat, "glVertexAttribIFormat");
        optional(driver.vertexAttribLFormat, "glVertexAttribLFormat");
        optional(driver.vertexAttribBinding, "glVertexAttribBinding");
        optional(driver.vertexBindingDivisor, "glVertexBindingDivisor");
        driver.multiDrawElementsIndirect = reinterpret_cast<decltype(driver.multiDrawElementsIndirect)>(
            callbacks.get_proc_address(callbacks.user_data, "glMultiDrawElementsIndirect"));
        driver.multiDrawElementsIndirectCount = reinterpret_cast<decltype(driver.multiDrawElementsIndirectCount)>(
            callbacks.get_proc_address(callbacks.user_data, "glMultiDrawElementsIndirectCount"));
        return true;
    } catch (...) {
        error = "external OpenGL context callback failed";
        return false;
    }
}

void loadDebugLabelDriver(const VernonOpenGLContextCallbacks &callbacks, Driver &driver, bool khrSuffix) {
    const auto load = [&](auto &function, const char *core, const char *khr) {
        function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(
            callbacks.get_proc_address(callbacks.user_data, khrSuffix ? khr : core));
    };
    try {
        load(driver.pushDebugGroup, "glPushDebugGroup", "glPushDebugGroupKHR");
        load(driver.popDebugGroup, "glPopDebugGroup", "glPopDebugGroupKHR");
        load(driver.debugMessageInsert, "glDebugMessageInsert", "glDebugMessageInsertKHR");
        load(driver.debugMessageCallback, "glDebugMessageCallback", "glDebugMessageCallbackKHR");
        load(driver.debugMessageControl, "glDebugMessageControl", "glDebugMessageControlKHR");
    } catch (...) {
        driver.pushDebugGroup = nullptr;
    }
    if (driver.pushDebugGroup && driver.popDebugGroup && driver.debugMessageInsert) {
        if (!driver.debugMessageCallback || !driver.debugMessageControl) {
            driver.debugMessageCallback = nullptr;
            driver.debugMessageControl = nullptr;
        }
        return;
    }
    driver.pushDebugGroup = nullptr;
    driver.popDebugGroup = nullptr;
    driver.debugMessageInsert = nullptr;
    driver.debugMessageCallback = nullptr;
    driver.debugMessageControl = nullptr;
}

void loadTimerQueryDriver(const VernonOpenGLContextCallbacks &callbacks, Driver &driver, bool extSuffix) {
    const auto load = [&](auto &function, const char *name) {
        function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(
            callbacks.get_proc_address(callbacks.user_data, name));
    };
    try {
        load(driver.genQueries, "glGenQueries");
        load(driver.deleteQueries, "glDeleteQueries");
        load(driver.queryCounter, extSuffix ? "glQueryCounterEXT" : "glQueryCounter");
        load(driver.getQueryObjectui64v, extSuffix ? "glGetQueryObjectui64vEXT" : "glGetQueryObjectui64v");
    } catch (...) {
        driver.genQueries = nullptr;
    }
    if (driver.genQueries && driver.deleteQueries && driver.queryCounter && driver.getQueryObjectui64v)
        return;
    driver.genQueries = nullptr;
    driver.deleteQueries = nullptr;
    driver.queryCounter = nullptr;
    driver.getQueryObjectui64v = nullptr;
}

} // namespace vernon::hal::opengl
