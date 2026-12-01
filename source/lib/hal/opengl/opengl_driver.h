#ifndef VERNON_HAL_OPENGL_DRIVER_H
#define VERNON_HAL_OPENGL_DRIVER_H

#include "VernonOpenGLContext.h"

#include <cstdint>
#include <string>

namespace vernon::hal::opengl {

using Boolean = unsigned char;
using Bitfield = unsigned int;
using Enum = unsigned int;
using Int = int;
using Size = int;
using SizePtr = std::intptr_t;
using IntPtr = std::intptr_t;
using Uint = unsigned int;
using Uint64 = std::uint64_t;
using Sync = struct OpaqueSync *;

constexpr Enum kSyncGpuCommandsComplete = 0x9117;
constexpr Bitfield kSyncFlushCommandsBit = 0x00000001;
constexpr Enum kAlreadySignaled = 0x911A;
constexpr Enum kTimeoutExpired = 0x911B;
constexpr Enum kConditionSatisfied = 0x911C;
constexpr Uint64 kTimeoutIgnored = ~Uint64{0};

constexpr Enum kArrayBuffer = 0x8892;
constexpr Enum kElementArrayBuffer = 0x8893;
constexpr Enum kUniformBuffer = 0x8A11;
constexpr Enum kShaderStorageBuffer = 0x90D2;
constexpr Enum kDrawIndirectBuffer = 0x8F3F;
constexpr Enum kParameterBuffer = 0x80EE;
constexpr Enum kDispatchIndirectBuffer = 0x90EE;
constexpr Enum kMaxUniformBufferBindings = 0x8A2F;
constexpr Enum kMaxUniformBlockSize = 0x8A30;
constexpr Enum kMaxComputeUniformBlocks = 0x91BB;
constexpr Enum kMaxComputeShaderStorageBlocks = 0x90DB;
constexpr Enum kMaxShaderStorageBufferBindings = 0x90DD;
constexpr Enum kUniformBufferOffsetAlignment = 0x8A34;
constexpr Enum kShaderStorageBufferOffsetAlignment = 0x90DF;
constexpr Uint kInvalidIndex = 0xFFFFFFFFU;
constexpr Enum kActiveUniformBlocks = 0x8A36;
constexpr Enum kCopyReadBuffer = 0x8F36;
constexpr Enum kCopyWriteBuffer = 0x8F37;
constexpr Enum kDynamicCopy = 0x88EA;
constexpr Bitfield kMapReadBit = 0x0001;
constexpr Enum kVertexShader = 0x8B31;
constexpr Enum kFragmentShader = 0x8B30;
constexpr Enum kComputeShader = 0x91B9;
constexpr Enum kCompileStatus = 0x8B81;
constexpr Enum kLinkStatus = 0x8B82;
constexpr Enum kInfoLogLength = 0x8B84;
constexpr Enum kFloat = 0x1406;
constexpr Enum kHalfFloat = 0x140B;
constexpr Enum kDouble = 0x140A;
constexpr Enum kInt = 0x1404;
constexpr Enum kUnsignedInt = 0x1405;
constexpr Enum kMaxVertexAttribs = 0x8869;
constexpr Enum kMaxVertexAttribRelativeOffset = 0x82D9;
constexpr Enum kTexture2D = 0x0DE1;
constexpr Enum kTexture3D = 0x806F;
constexpr Enum kTextureCubeMap = 0x8513;
constexpr Enum kTexture2DArray = 0x8C1A;
constexpr Enum kTextureCubeMapArray = 0x9009;
constexpr Enum kTextureCubeMapPositiveX = 0x8515;
constexpr Enum kTextureCubeMapSeamless = 0x884F;
constexpr Enum kExtensions = 0x1F03;
constexpr Enum kNumExtensions = 0x821D;
constexpr Enum kRenderbuffer = 0x8D41;
constexpr Enum kNumSampleCounts = 0x9380;
constexpr Enum kTexture0 = 0x84C0;
constexpr Enum kFramebuffer = 0x8D40;
constexpr Enum kReadFramebuffer = 0x8CA8;
constexpr Enum kDrawFramebuffer = 0x8CA9;
constexpr Enum kDrawFramebufferBinding = 0x8CA6;
constexpr Enum kReadFramebufferBinding = 0x8CAA;
constexpr Enum kColorAttachment0 = 0x8CE0;
constexpr Enum kDepthAttachment = 0x8D00;
constexpr Enum kStencilAttachment = 0x8D20;
constexpr Enum kDepthStencilAttachment = 0x821A;
constexpr Enum kFramebufferComplete = 0x8CD5;
constexpr Enum kFramebufferSrgb = 0x8DB9;
constexpr Bitfield kColorBufferBit = 0x00004000;
constexpr Bitfield kDepthBufferBit = 0x00000100;
constexpr Bitfield kStencilBufferBit = 0x00000400;
constexpr Enum kNearest = 0x2600;
constexpr Enum kNearestMipmapNearest = 0x2700;
constexpr Enum kTextureMagFilter = 0x2800;
constexpr Enum kTextureMinFilter = 0x2801;
constexpr Enum kTextureMaxLevel = 0x813D;
constexpr Enum kColor = 0x1800;
constexpr Enum kDepth = 0x1801;
constexpr Enum kStencil = 0x1802;
constexpr Enum kDepthStencil = 0x84F9;
constexpr Enum kDepthComponent16 = 0x81A5;
constexpr Enum kDepthComponent32f = 0x8CAC;
constexpr Enum kDepth32fStencil8 = 0x8CAD;
constexpr Enum kDepthTest = 0x0B71;
constexpr Enum kStencilTest = 0x0B90;
constexpr Enum kCullFace = 0x0B44;
constexpr Enum kBlend = 0x0BE2;
constexpr Enum kScissorTest = 0x0C11;
constexpr Enum kFront = 0x0404;
constexpr Enum kBack = 0x0405;
constexpr Enum kClockwise = 0x0900;
constexpr Enum kCounterClockwise = 0x0901;
constexpr Enum kLess = 0x0201;
constexpr Enum kTriangles = 0x0004;
constexpr Enum kLines = 0x0001;
constexpr Enum kPoints = 0x0000;
constexpr Enum kNone = 0;
constexpr unsigned kShaderStorageBarrierBit = 0x00002000;
constexpr unsigned kVertexAttribArrayBarrierBit = 0x00000001;
constexpr unsigned kElementArrayBarrierBit = 0x00000002;
constexpr unsigned kUniformBarrierBit = 0x00000004;
constexpr unsigned kCommandBarrierBit = 0x00000040;
constexpr unsigned kTextureFetchBarrierBit = 0x00000008;
constexpr unsigned kShaderImageAccessBarrierBit = 0x00000020;
constexpr unsigned kTextureUpdateBarrierBit = 0x00000100;
constexpr unsigned kBufferUpdateBarrierBit = 0x00000200;
constexpr unsigned kFramebufferBarrierBit = 0x00000400;
constexpr Enum kReadOnly = 0x88B8;
constexpr Enum kWriteOnly = 0x88B9;
constexpr Enum kReadWrite = 0x88BA;
constexpr Enum kDebugSourceApplication = 0x824A;
constexpr Enum kDebugTypeMarker = 0x8268;
constexpr Enum kDebugSeverityNotification = 0x826B;
constexpr Enum kMaxDebugGroupStackDepth = 0x826C;
constexpr Enum kDebugGroupStackDepth = 0x826D;
constexpr Enum kMaxDebugMessageLength = 0x9143;
constexpr Enum kDebugOutput = 0x92E0;
constexpr Enum kDebugOutputSynchronous = 0x8242;
constexpr Enum kDebugTypeError = 0x824C;
constexpr Enum kDontCare = 0x1100;
constexpr Enum kTimestamp = 0x8E28;
constexpr Enum kQueryResult = 0x8866;
constexpr Enum kGpuDisjoint = 0x8FBB;
constexpr Enum kSubgroupSupportedStages = 0x9533;
constexpr Enum kSubgroupSupportedFeatures = 0x9534;
constexpr Bitfield kComputeShaderBit = 0x00000020;
constexpr Bitfield kSubgroupFeatureBasic = 0x00000001;
constexpr Bitfield kSubgroupFeatureArithmetic = 0x00000004;
constexpr Bitfield kSubgroupFeatureBallot = 0x00000008;

#if defined(_WIN32)
#define VERNON_GL_CALL __stdcall
#else
#define VERNON_GL_CALL
#endif

using DebugCallback = void(VERNON_GL_CALL *)(Enum source, Enum type, Uint id, Enum severity, Size length,
                                             const char *message, const void *user);

struct Driver {
    Enum(VERNON_GL_CALL *getError)() {};
    Uint(VERNON_GL_CALL *createShader)(Enum) {};
    void(VERNON_GL_CALL *shaderSource)(Uint, Size, const char *const *, const Int *){};
    void(VERNON_GL_CALL *compileShader)(Uint){};
    void(VERNON_GL_CALL *getShaderiv)(Uint, Enum, Int *){};
    void(VERNON_GL_CALL *getShaderInfoLog)(Uint, Size, Size *, char *){};
    void(VERNON_GL_CALL *deleteShader)(Uint){};
    Uint(VERNON_GL_CALL *createProgram)() {};
    void(VERNON_GL_CALL *attachShader)(Uint, Uint){};
    void(VERNON_GL_CALL *linkProgram)(Uint){};
    void(VERNON_GL_CALL *getProgramiv)(Uint, Enum, Int *){};
    void(VERNON_GL_CALL *getProgramInfoLog)(Uint, Size, Size *, char *){};
    void(VERNON_GL_CALL *deleteProgram)(Uint){};
    void(VERNON_GL_CALL *useProgram)(Uint){};
    void(VERNON_GL_CALL *getIntegerv)(Enum, Int *){};
    const unsigned char *(VERNON_GL_CALL *getStringi)(Enum, Uint){};
    // Null below OpenGL 4.2; OpenGL ES 3.0 has it.
    void(VERNON_GL_CALL *getInternalformativ)(Enum, Enum, Enum, Size, Int *){};
    void(VERNON_GL_CALL *genBuffers)(Size, Uint *){};
    void(VERNON_GL_CALL *deleteBuffers)(Size, const Uint *){};
    void(VERNON_GL_CALL *bindBuffer)(Enum, Uint){};
    void(VERNON_GL_CALL *bufferData)(Enum, SizePtr, const void *, Enum){};
    void(VERNON_GL_CALL *bufferSubData)(Enum, IntPtr, SizePtr, const void *){};
    void(VERNON_GL_CALL *copyBufferSubData)(Enum, Enum, IntPtr, IntPtr, SizePtr){};
    void(VERNON_GL_CALL *copyImageSubData)(Uint, Enum, Int, Int, Int, Int, Uint, Enum, Int, Int, Int, Int, Size, Size,
                                           Size){};
    void *(VERNON_GL_CALL *mapBufferRange)(Enum, IntPtr, SizePtr, Bitfield){};
    Boolean(VERNON_GL_CALL *unmapBuffer)(Enum) {};
    void(VERNON_GL_CALL *bindBufferBase)(Enum, Uint, Uint){};
    void(VERNON_GL_CALL *bindBufferRange)(Enum, Uint, Uint, IntPtr, SizePtr){};
    void(VERNON_GL_CALL *genVertexArrays)(Size, Uint *){};
    void(VERNON_GL_CALL *deleteVertexArrays)(Size, const Uint *){};
    void(VERNON_GL_CALL *bindVertexArray)(Uint){};
    void(VERNON_GL_CALL *enableVertexAttribArray)(Uint){};
    void(VERNON_GL_CALL *disableVertexAttribArray)(Uint){};
    void(VERNON_GL_CALL *vertexAttribPointer)(Uint, Int, Enum, Boolean, Size, const void *){};
    void(VERNON_GL_CALL *vertexAttribIPointer)(Uint, Int, Enum, Size, const void *){};
    void(VERNON_GL_CALL *vertexAttribLPointer)(Uint, Int, Enum, Size, const void *){};
    void(VERNON_GL_CALL *vertexAttribDivisor)(Uint, Uint){};
    // Separate attribute formats, core in OpenGL 4.3 and OpenGL ES 3.1 (but for the L form); loaded whatever the
    // version, so their users check it.
    void(VERNON_GL_CALL *bindVertexBuffer)(Uint, Uint, IntPtr, Size){};
    void(VERNON_GL_CALL *vertexAttribFormat)(Uint, Int, Enum, Boolean, Uint){};
    void(VERNON_GL_CALL *vertexAttribIFormat)(Uint, Int, Enum, Uint){};
    void(VERNON_GL_CALL *vertexAttribLFormat)(Uint, Int, Enum, Uint){};
    void(VERNON_GL_CALL *vertexAttribBinding)(Uint, Uint){};
    void(VERNON_GL_CALL *vertexBindingDivisor)(Uint, Uint){};
    void(VERNON_GL_CALL *genFramebuffers)(Size, Uint *){};
    void(VERNON_GL_CALL *deleteFramebuffers)(Size, const Uint *){};
    void(VERNON_GL_CALL *bindFramebuffer)(Enum, Uint){};
    void(VERNON_GL_CALL *framebufferTexture2D)(Enum, Enum, Enum, Uint, Int){};
    void(VERNON_GL_CALL *framebufferTextureLayer)(Enum, Enum, Uint, Int, Int){};
    Enum(VERNON_GL_CALL *checkFramebufferStatus)(Enum) {};
    void(VERNON_GL_CALL *drawBuffers)(Size, const Enum *){};
    void(VERNON_GL_CALL *readBuffer)(Enum){};
    void(VERNON_GL_CALL *blitFramebuffer)(Int, Int, Int, Int, Int, Int, Int, Int, Bitfield, Enum){};
    void(VERNON_GL_CALL *invalidateFramebuffer)(Enum, Size, const Enum *){};
    void(VERNON_GL_CALL *clearBufferfv)(Enum, Int, const float *){};
    void(VERNON_GL_CALL *clearBufferiv)(Enum, Int, const Int *){};
    void(VERNON_GL_CALL *clearBufferuiv)(Enum, Int, const Uint *){};
    void(VERNON_GL_CALL *clearBufferfi)(Enum, Int, float, Int){};
    void(VERNON_GL_CALL *enable)(Enum){};
    void(VERNON_GL_CALL *disable)(Enum){};
    void(VERNON_GL_CALL *depthFunc)(Enum){};
    void(VERNON_GL_CALL *depthMask)(Boolean){};
    void(VERNON_GL_CALL *cullFace)(Enum){};
    void(VERNON_GL_CALL *frontFace)(Enum){};
    void(VERNON_GL_CALL *polygonOffset)(float, float){};
    void(VERNON_GL_CALL *blendFuncSeparate)(Enum, Enum, Enum, Enum){};
    void(VERNON_GL_CALL *blendEquationSeparate)(Enum, Enum){};
    void(VERNON_GL_CALL *colorMask)(Boolean, Boolean, Boolean, Boolean){};
    void(VERNON_GL_CALL *enablei)(Enum, Uint){};
    void(VERNON_GL_CALL *disablei)(Enum, Uint){};
    void(VERNON_GL_CALL *blendFuncSeparatei)(Uint, Enum, Enum, Enum, Enum){};
    void(VERNON_GL_CALL *blendEquationSeparatei)(Uint, Enum, Enum){};
    void(VERNON_GL_CALL *colorMaski)(Uint, Boolean, Boolean, Boolean, Boolean){};
    void(VERNON_GL_CALL *stencilFuncSeparate)(Enum, Enum, Int, Uint){};
    void(VERNON_GL_CALL *stencilOpSeparate)(Enum, Enum, Enum, Enum){};
    void(VERNON_GL_CALL *stencilMaskSeparate)(Enum, Uint){};
    void(VERNON_GL_CALL *viewport)(Int, Int, Size, Size){};
    void(VERNON_GL_CALL *scissor)(Int, Int, Size, Size){};
    void(VERNON_GL_CALL *drawArrays)(Enum, Int, Size){};
    void(VERNON_GL_CALL *drawArraysInstanced)(Enum, Int, Size, Size){};
    void(VERNON_GL_CALL *drawElementsInstanced)(Enum, Size, Enum, const void *, Size){};
    void(VERNON_GL_CALL *drawElementsInstancedBaseVertex)(Enum, Size, Enum, const void *, Size, Int){};
    // Null below OpenGL 4.2 and on OpenGL ES, which has them only as GL_EXT_base_instance.
    void(VERNON_GL_CALL *drawElementsInstancedBaseVertexBaseInstance)(Enum, Size, Enum, const void *, Size, Int,
                                                                      Uint){};
    void(VERNON_GL_CALL *drawArraysInstancedBaseInstance)(Enum, Int, Size, Size, Uint){};
    Int(VERNON_GL_CALL *getUniformLocation)(Uint, const char *) {};
    Uint(VERNON_GL_CALL *getUniformBlockIndex)(Uint, const char *) {};
    void(VERNON_GL_CALL *uniformBlockBinding)(Uint, Uint, Uint){};
    void(VERNON_GL_CALL *uniform1fv)(Int, Size, const float *){};
    void(VERNON_GL_CALL *uniform2fv)(Int, Size, const float *){};
    void(VERNON_GL_CALL *uniform3fv)(Int, Size, const float *){};
    void(VERNON_GL_CALL *uniform4fv)(Int, Size, const float *){};
    void(VERNON_GL_CALL *uniform1iv)(Int, Size, const Int *){};
    void(VERNON_GL_CALL *uniform2iv)(Int, Size, const Int *){};
    void(VERNON_GL_CALL *uniform3iv)(Int, Size, const Int *){};
    void(VERNON_GL_CALL *uniform4iv)(Int, Size, const Int *){};
    void(VERNON_GL_CALL *uniform1uiv)(Int, Size, const Uint *){};
    void(VERNON_GL_CALL *uniform2uiv)(Int, Size, const Uint *){};
    void(VERNON_GL_CALL *uniform3uiv)(Int, Size, const Uint *){};
    void(VERNON_GL_CALL *uniform4uiv)(Int, Size, const Uint *){};
    void(VERNON_GL_CALL *uniformMatrix2fv)(Int, Size, Boolean, const float *){};
    void(VERNON_GL_CALL *uniformMatrix2x3fv)(Int, Size, Boolean, const float *){};
    void(VERNON_GL_CALL *uniformMatrix2x4fv)(Int, Size, Boolean, const float *){};
    void(VERNON_GL_CALL *uniformMatrix3x2fv)(Int, Size, Boolean, const float *){};
    void(VERNON_GL_CALL *uniformMatrix3fv)(Int, Size, Boolean, const float *){};
    void(VERNON_GL_CALL *uniformMatrix3x4fv)(Int, Size, Boolean, const float *){};
    void(VERNON_GL_CALL *uniformMatrix4x2fv)(Int, Size, Boolean, const float *){};
    void(VERNON_GL_CALL *uniformMatrix4x3fv)(Int, Size, Boolean, const float *){};
    void(VERNON_GL_CALL *uniformMatrix4fv)(Int, Size, Boolean, const float *){};
    void(VERNON_GL_CALL *uniform1i)(Int, Int){};
    void(VERNON_GL_CALL *activeTexture)(Enum){};
    void(VERNON_GL_CALL *genTextures)(Size, Uint *){};
    void(VERNON_GL_CALL *deleteTextures)(Size, const Uint *){};
    void(VERNON_GL_CALL *bindTexture)(Enum, Uint){};
    void(VERNON_GL_CALL *textureView)(Uint, Enum, Uint, Enum, Uint, Uint, Uint, Uint){};
    void(VERNON_GL_CALL *bindImageTexture)(Uint, Uint, Int, unsigned char, Int, Enum, Enum){};
    void(VERNON_GL_CALL *texImage2D)(Enum, Int, Int, Size, Size, Int, Enum, Enum, const void *){};
    void(VERNON_GL_CALL *texImage3D)(Enum, Int, Int, Size, Size, Size, Int, Enum, Enum, const void *){};
    void(VERNON_GL_CALL *texStorage2D)(Enum, Size, Enum, Size, Size){};
    void(VERNON_GL_CALL *texStorage3D)(Enum, Size, Enum, Size, Size, Size){};
    void(VERNON_GL_CALL *texSubImage2D)(Enum, Int, Int, Int, Size, Size, Enum, Enum, const void *){};
    void(VERNON_GL_CALL *texSubImage3D)(Enum, Int, Int, Int, Int, Size, Size, Size, Enum, Enum, const void *){};
    void(VERNON_GL_CALL *compressedTexSubImage2D)(Enum, Int, Int, Int, Size, Size, Enum, Size, const void *){};
    void(VERNON_GL_CALL *compressedTexSubImage3D)(Enum, Int, Int, Int, Int, Size, Size, Size, Enum, Size,
                                                  const void *){};
    // Called only on desktop OpenGL: OpenGL ES cannot read compressed images back.
    void(VERNON_GL_CALL *getCompressedTexImage)(Enum, Int, void *){};
    void(VERNON_GL_CALL *texParameteri)(Enum, Enum, Int){};
    void(VERNON_GL_CALL *generateMipmap)(Enum){};
    void(VERNON_GL_CALL *pixelStorei)(Enum, Int){};
    void(VERNON_GL_CALL *readPixels)(Int, Int, Size, Size, Enum, Enum, void *){};
    // Called only on desktop OpenGL, which alone clamps the colors glReadPixels returns.
    void(VERNON_GL_CALL *clampColor)(Enum, Enum){};
    void(VERNON_GL_CALL *genSamplers)(Size, Uint *){};
    void(VERNON_GL_CALL *deleteSamplers)(Size, const Uint *){};
    void(VERNON_GL_CALL *samplerParameteri)(Uint, Enum, Int){};
    void(VERNON_GL_CALL *bindSampler)(Uint, Uint){};
    // Loaded whatever the version, so their users check it: OpenGL 4.3, and 4.6 for the counted form.
    void(VERNON_GL_CALL *multiDrawElementsIndirect)(Enum, Enum, const void *, Size, Size){};
    void(VERNON_GL_CALL *multiDrawElementsIndirectCount)(Enum, Enum, const void *, IntPtr, Size, Size){};
    void(VERNON_GL_CALL *dispatchCompute)(Uint, Uint, Uint){};
    void(VERNON_GL_CALL *dispatchComputeIndirect)(IntPtr){};
    void(VERNON_GL_CALL *memoryBarrier)(unsigned){};
    void(VERNON_GL_CALL *finish)(){};
    Sync(VERNON_GL_CALL *fenceSync)(Enum, Bitfield) {};
    Enum(VERNON_GL_CALL *clientWaitSync)(Sync, Bitfield, Uint64) {};
    void(VERNON_GL_CALL *deleteSync)(Sync){};
    // Null unless loadDebugLabelDriver found all three.
    void(VERNON_GL_CALL *pushDebugGroup)(Enum, Uint, Size, const char *){};
    void(VERNON_GL_CALL *popDebugGroup)(){};
    void(VERNON_GL_CALL *debugMessageInsert)(Enum, Enum, Uint, Enum, Size, const char *){};
    // Null unless loadDebugLabelDriver also found both.
    void(VERNON_GL_CALL *debugMessageCallback)(DebugCallback, const void *){};
    void(VERNON_GL_CALL *debugMessageControl)(Enum, Enum, Enum, Size, const Uint *, Boolean){};
    // Null unless loadTimerQueryDriver found all four.
    void(VERNON_GL_CALL *genQueries)(Size, Uint *){};
    void(VERNON_GL_CALL *deleteQueries)(Size, const Uint *){};
    void(VERNON_GL_CALL *queryCounter)(Uint, Enum){};
    void(VERNON_GL_CALL *getQueryObjectui64v)(Uint, Enum, Uint64 *){};
};

#undef VERNON_GL_CALL

bool loadDriver(const VernonOpenGLContextCallbacks &callbacks, Driver &driver, std::string &error);
// Call only for a context with OpenGL 4.3, OpenGL ES 3.2 or GL_KHR_debug; OpenGL ES exposes the extension through
// KHR-suffixed names.
void loadDebugLabelDriver(const VernonOpenGLContextCallbacks &callbacks, Driver &driver, bool khrSuffix);
// Call only for a context with OpenGL 3.3, GL_ARB_timer_query or GL_EXT_disjoint_timer_query; the OpenGL ES extension
// names its counter functions with the EXT suffix.
void loadTimerQueryDriver(const VernonOpenGLContextCallbacks &callbacks, Driver &driver, bool extSuffix);

} // namespace vernon::hal::opengl

#endif
