#include "ops/D3.hpp"
#include "ops/BufferExtent.hpp"
#include <stdexcept>

namespace splash::ops {
namespace {
void requireD3Rows(D3ProjectionParams p) {
  if (!p.tokens || p.tokens > p.stride || (p.kv_heads != 2 && p.kv_heads != 4) ||
      p.query_heads != 4 * p.kv_heads)
    throw std::invalid_argument("invalid D3 projection geometry");
}
}

void D3::project(metal::CommandGraph &g, metal::MetalBuffer packed, const NormWeights &queryNorm,
                 const NormWeights &keyNorm, metal::MetalBuffer cosines, metal::MetalBuffer sines,
                 metal::MetalBuffer queries, metal::MetalBuffer keys, metal::MetalBuffer values,
                 D3ProjectionParams p, bool q4h) {
  requireD3Rows(p);
  constexpr uint32_t head = 256;
  const char *base = q4h ? "d3_project_q4h" : "d3_project";
  const std::string kernel = normKernel(base, queryNorm, head);
  if (kernel != normKernel(base, keyNorm, head))
    throw std::invalid_argument("D3 query and key norms differ in type");
  const uint64_t queryExtent = (uint64_t{p.kv_heads - 1} * p.stride + p.tokens) * 4 * head * 2;
  requireBytes(queries, queryExtent, "D3 queries");
  requireBytes(keys, queryExtent / 4, "D3 keys");
  requireBytes(values, (uint64_t{p.kv_heads * head - 1} * p.stride + p.tokens) * 2, "D3 values");
  requireBytes(packed, uint64_t{p.tokens} * 4 * (p.query_heads + p.kv_heads) * head, "D3 packed QKV");
  requireBytes(cosines, uint64_t{p.tokens} * 32 * sizeof(float), "D3 cosines");
  requireBytes(sines, uint64_t{p.tokens} * 32 * sizeof(float), "D3 sines");
  g.add(kernel, {packed, queryNorm.buffer, keyNorm.buffer, cosines, sines, queries, keys, values}, p,
        {uint64_t{p.tokens} * (p.query_heads + p.kv_heads), 1, 1}, {head, 1, 1});
}

void D3::gate(metal::CommandGraph &g, metal::MetalBuffer packed, metal::MetalBuffer attention,
              metal::MetalBuffer hidden, D3ProjectionParams p) {
  requireD3Rows(p);
  constexpr uint32_t head = 256;
  const uint64_t elements = uint64_t{p.tokens} * p.query_heads * head;
  requireBytes(packed, uint64_t{p.tokens} * 4 * (p.query_heads + p.kv_heads) * head, "D3 packed QKV");
  requireBytes(attention, (uint64_t{p.kv_heads - 1} * p.stride + p.tokens) * 4 * head * 2, "D3 attention output");
  requireBytes(hidden, elements * 2, "D3 gated hidden rows");
  g.add("d3_gate", {packed, attention, hidden}, p, {(elements + 255) / 256, 1, 1});
}
void D3::attention(metal::CommandGraph &g, const metal::MetalBuffer &q,
                    const metal::MetalBuffer &k, const metal::MetalBuffer &v,
                    const metal::MetalBuffer &out, D3AttentionParams p,const metal::MetalBuffer &scales) {
  if (!p.tokens || p.stride < storageRows(p.tokens) || p.stride % 128 ||
      !p.query_rows || p.query_rows > p.tokens || p.query_start > p.tokens - p.query_rows ||
      p.kv_heads == 0 || p.query_heads != 4 * p.kv_heads || (p.kv_heads != 2 && p.kv_heads != 4))
    throw std::invalid_argument("invalid D3 noncausal attention geometry");
  for (const auto &b : {q, out}) requireBytes(b, uint64_t{p.stride} * p.query_heads * 256 * 2, "D3 Q/output");
  for (const auto &b : {k, v}) requireBytes(b, uint64_t{p.stride} * p.kv_heads * 256 * 2, "D3 K/V");
  if(p.q4h)requireBytes(scales,uint64_t{p.stride}*p.kv_heads*2*4,"D3 Q4H attention scales");
  g.add("d3_attention", {q,k,v,out,p.q4h?scales:q}, p, {(p.query_rows+63)/64,p.query_heads,1});
}
void D3::zero(metal::CommandGraph &g, const metal::MetalBuffer &b) {
  if (b.sizeBytes() % 4 || b.sizeBytes() / 4 > UINT32_MAX) throw std::invalid_argument("invalid D3 zero buffer");
  uint32_t words = b.sizeBytes() / 4;
  if (words) g.add("d3_zero", {b}, words, {(words+255ull)/256,1,1});
}
void D3::transposeValues(metal::CommandGraph &g,const metal::MetalBuffer &in,
                          const metal::MetalBuffer &out,D3AttentionParams p) {
  if (!p.stride || p.stride%128 || (p.kv_heads!=2 && p.kv_heads!=4))
    throw std::invalid_argument("invalid D3 value transpose geometry");
  uint64_t elements=uint64_t{p.stride}*p.kv_heads*256;
  requireBytes(in,elements*2,"D3 source values"); requireBytes(out,elements*2,"D3 transposed values");
  g.add("d3_values",{in,out},p,{(elements+255)/256,1,1});
}
void D3::quantizeKv(metal::CommandGraph &g,const metal::MetalBuffer &keys,
                     const metal::MetalBuffer &values,const metal::MetalBuffer &decoded,
                     const metal::MetalBuffer &codes,const metal::MetalBuffer &scales,D3AttentionParams p) {
  if (!p.tokens || p.tokens>p.stride || (p.kv_heads!=2 && p.kv_heads!=4) || p.q4h!=1)
    throw std::invalid_argument("invalid D3 Q4H geometry");
  uint64_t rows=uint64_t{p.stride}*p.kv_heads;
  for (const auto &b:{keys,values,decoded}) requireBytes(b,rows*256*2,"D3 Q4H staging");
  requireBytes(codes,rows*2*128,"D3 Q4H codes");requireBytes(scales,rows*2*4,"D3 Q4H scales");
  g.add("d3_quantize_kv",{keys,values,codes,scales},p,{uint64_t{p.tokens}*p.kv_heads*2,1,1});
  g.add("d3_decode_kv",{codes,keys,decoded},p,{uint64_t{p.tokens}*p.kv_heads*2,1,1});
}
}
