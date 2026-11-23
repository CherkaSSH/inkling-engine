cmake_minimum_required(VERSION 3.24)
project(inkling LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -march=native")

find_package(Vulkan REQUIRED)
find_program(GLSLC glslc REQUIRED)

# ---- shader variants -------------------------------------------------------------------------
# name | source | defines
set(SHADER_DIR ${CMAKE_SOURCE_DIR}/shaders)
set(SPV_DIR ${CMAKE_BINARY_DIR}/spv)
file(MAKE_DIRECTORY ${SPV_DIR})
set(SHADER_INCS ${SHADER_DIR}/common.glsl ${SHADER_DIR}/quant.glsl ${SHADER_DIR}/quantq.glsl ${SHADER_DIR}/attn_layout.glsl
    ${SHADER_DIR}/turboquant.glsl)
set(SHADER_VARIANTS "")

macro(add_shader name src)
  set(out ${SPV_DIR}/${name}.inc)
  add_custom_command(OUTPUT ${out}
    COMMAND ${GLSLC} --target-env=vulkan1.3 -O -mfmt=c ${ARGN} -o ${out} ${SHADER_DIR}/${src}
    DEPENDS ${SHADER_DIR}/${src} ${SHADER_INCS}
    COMMENT "glslc ${name}" VERBATIM)
  list(APPEND SHADER_OUTPUTS ${out})
  list(APPEND SHADER_VARIANTS ${name})
endmacro()

# quantized weights: DP4A kernels on int8 activations
#   mvq       dense matvec, ntok tokens in tiles of NT (NT=1 variant for single-token decode)
#   moe_gu/moe_down        decode MoE (token-major, <= 8 tokens)
#   moe_gu_mm/moe_down_mm  batched MoE grouped by expert (prefill)
set(QTYPES Q4_K Q6_K Q8_0 Q5_0 Q2_0 IQ1_S)
foreach(T ${QTYPES})
  foreach(LPR 4 8 16)
    foreach(R 1 2)
      foreach(NT 1 8)
        foreach(EPI 0 1 2)
          add_shader(mvq_${T}_n${NT}_e${EPI}_l${LPR}_r${R} mvq.comp -DTYPE_${T} -DNT=${NT} -DEPI=${EPI} -DLPR=${LPR} -DR=${R})
        endforeach()
        add_shader(moe_down_${T}_n${NT}_l${LPR}_r${R} moe_down_q.comp -DTYPE_${T} -DNT=${NT} -DLPR=${LPR} -DR=${R})
      endforeach()
      add_shader(moe_down_mm_${T}_l${LPR}_r${R} moe_down_mm.comp -DTYPE_${T} -DNT=8 -DLPR=${LPR} -DR=${R})
    endforeach()
    add_shader(moe_gu_${T}_l${LPR} moe_gu_q.comp -DTYPE_${T} -DLPR=${LPR})
    add_shader(moe_gu_mm_${T}_l${LPR} moe_gu_mm.comp -DTYPE_${T} -DNT=8 -DLPR=${LPR})
  endforeach()
endforeach()
# f32 router (as the reference) with the top-k epilogue
foreach(NT 1 8)
  add_shader(router_n${NT} router.comp -DTYPE_F32 -DNT=${NT} -DLPR=16 -DR=2)
endforeach()
add_shader(moe_route moe_route.comp)
add_shader(moe_combine moe_combine.comp)
add_shader(stream stream.comp)
add_shader(mix mix.comp)
add_shader(norm mix.comp -DMODE_NORM)
add_shader(ctrl_down ctrl.comp -DPHASE=0)
add_shader(ctrl_apply ctrl.comp -DPHASE=1)
# attention per KV-cache format: f16, TurboQuant 4-bit, TurboQuant 3-bit
foreach(KV f16 tq4 tq3)
  set(KVDEF "")
  if(KV STREQUAL "tq4")
    set(KVDEF -DKV_TQ=4)
  elseif(KV STREQUAL "tq3")
    set(KVDEF -DKV_TQ=3)
  endif()
  add_shader(attn_prep_${KV} attn_prep.comp ${KVDEF})
  add_shader(attn_${KV} attn.comp ${KVDEF})
  add_shader(attn_combine_${KV} attn_combine.comp ${KVDEF})
endforeach()

# registry header: one array per variant + a lookup table
set(REG ${CMAKE_BINARY_DIR}/shader_registry.inc)
set(REG_CONTENT "")
foreach(name ${SHADER_VARIANTS})
  string(APPEND REG_CONTENT "static const uint32_t spv_${name}[] =\n#include \"spv/${name}.inc\"\n;\n")
endforeach()
string(APPEND REG_CONTENT "static const shader_blob shader_blobs[] = {\n")
foreach(name ${SHADER_VARIANTS})
  string(APPEND REG_CONTENT "  {\"${name}\", spv_${name}, sizeof(spv_${name})},\n")
endforeach()
string(APPEND REG_CONTENT "};\n")
file(GENERATE OUTPUT ${REG} CONTENT "${REG_CONTENT}")
add_custom_target(shaders DEPENDS ${SHADER_OUTPUTS})

# ---- unicode tables (vendored from llama.cpp, MIT) -------------------------------------------
add_library(unicode STATIC third_party/unicode/unicode.cpp third_party/unicode/unicode-data.cpp)
target_include_directories(unicode PUBLIC third_party/unicode)
target_compile_options(unicode PRIVATE -O2)

add_executable(inkling
  src/main.cpp src/gguf.cpp src/vk.cpp src/model.cpp src/engine.cpp src/tokenizer.cpp src/sampler.cpp)
add_dependencies(inkling shaders)
target_include_directories(inkling PRIVATE src ${CMAKE_BINARY_DIR})
target_link_libraries(inkling PRIVATE Vulkan::Vulkan unicode pthread)
target_compile_options(inkling PRIVATE -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
