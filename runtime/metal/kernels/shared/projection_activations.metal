#include "metal/abi/Gguf.h"
#include "metal/kernels/common/int8_activations.h"

#include <metal_stdlib>
using namespace metal;

kernel void projection_quantize_input(device const bfloat *input [[buffer(0)]],
                                      device bfloat *output [[buffer(1)]],
                                      constant GgufProjectionActivationParams &p [[buffer(2)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint index [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Block = GGUF_PREFILL_INT8_GROUP;
  const uint column = group.x * Block + index;
  const ulong at = ulong(group.y) * p.width + column;
  const bool inRow = column < p.width;
  if (group.y >= p.rows) {
    if (inRow) output[at] = bfloat(0.0f);
    return;
  }

  threadgroup float peaks[2];
  threadgroup uint finite[2];
  const bfloat original = inRow ? input[at] : bfloat(0.0f);
  float value = float(original);
  const bool valid = !int8_activation_not_finite(original);
  const float peak = simd_max(fabs(value));
  const bool allFinite = simd_all(valid && (as_type<uint>(value) & 0x7f800000u) != 0x7f800000u);
  if (lane == 0) {
    peaks[simd] = peak;
    finite[simd] = allFinite;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!finite[0] || !finite[1]) {
    if (inRow) output[at] = original;
    return;
  }
  const float maximum = max(peaks[0], peaks[1]);
  const Int8Block block = int8_activation_block(maximum);
  value = float(int8_activation_code(value, block.inverse)) * block.scale;
  if (inRow) output[at] = bfloat(value);
}
