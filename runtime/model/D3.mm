#include "model/D3.hpp"
#include "model/GgufTarget.hpp"
#include "model/Qwen3_5_4B.hpp"
#include "model/VisionLoader.hpp"
#include "model/WeightImages.hpp"
#include "ops/D3.hpp"
#include "ops/Embedding.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/GDN.hpp"
#include "ops/RowCopy.hpp"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <variant>

namespace splash::model {
using metal::MetalBuffer;
struct D3::Impl {
  metal::MetalBackend &backend;
  ops::Linear linear;
  WeightImages images;
  std::optional<VisionTowerWeights> visionWeights;
  std::unique_ptr<ops::Vision> vision;
  std::variant<Qwen3_5_0_8BWeights, Qwen3_5_4BWeights> weights;
  QwenTargetDimensions geometry;
  uint32_t context, rows = 0;
  bool q4h, causal = false;
  uint64_t maximum, weightSize = 0, quantizedSize = 0;
  std::vector<uint32_t> codes;
  uint32_t markerToken = 0;
  std::string decisionType;
  ops::LinearScratch scratch;
  MetalBuffer tokens, hidden[2], normed, packed, queries, keys, values, transposedValues, attention;
  MetalBuffer gate, intermediate, mixed, residual, gpacked, gqueries, gkeys, gvalues, decay, beta, recurrentRows;
  MetalBuffer conv[2], state[2], cosine, sine, logits;
  MetalBuffer kvCodes, kvScales;
  metal::CommandTiming timing;

  MetalBuffer allocate(uint64_t bytes, std::string_view name) {
    if (!bytes) return {};
    if (bytes > maximum - std::min(maximum, backend.memoryStats().allocatedBytes))
      throw std::runtime_error("D3 allocation exceeds --max-memory");
    auto b = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, name);
    if (backend.memoryStats().allocatedBytes > maximum) throw std::runtime_error("D3 aligned allocation exceeds --max-memory");
    std::memset(b.contents(), 0, b.sizeBytes());
    return b;
  }
  MetalBuffer view(const MetalBuffer &b, uint64_t offset) { return backend.view(b, offset, b.sizeBytes()-offset); }
  auto workspace(uint32_t n) {
    const auto &d = geometry;
    const uint64_t r = ops::D3::storageRows(n), chunk = SPLASH_PREFILL_TOKEN_BUDGET;
    return std::vector<std::pair<MetalBuffer *, uint64_t>>{
      {&tokens,4*r*4}, {&hidden[0],r*d.hiddenSize*2}, {&hidden[1],r*d.hiddenSize*2},
      {&normed,chunk*d.hiddenSize*2}, {&packed,r*d.packedFullWidth*2},
      {&queries,r*d.attentionWidth*2}, {&attention,r*d.attentionWidth*2},
      {&keys,r*d.attentionKvHeads*256*2}, {&values,r*d.attentionKvHeads*256*2},
      {&transposedValues,r*d.attentionKvHeads*256*2},
      {&kvCodes,q4h?r*d.attentionKvHeads*2*128:0}, {&kvScales,q4h?r*d.attentionKvHeads*2*4:0},
      {&cosine,r*32*4*(visionWeights?4:1)}, {&sine,r*32*4*(visionWeights?4:1)}, {&logits,4*128*256*4},
      {&gate,chunk*d.intermediateSize*4}, {&intermediate,chunk*d.intermediateSize*2},
      {&mixed,chunk*d.attentionWidth*2}, {&residual,chunk*d.hiddenSize*2},
      {&gpacked,chunk*d.packedGdnWidth*2}, {&gqueries,chunk*d.gdnKeyHeads*128*2},
      {&gkeys,chunk*d.gdnKeyHeads*128*2}, {&gvalues,chunk*d.attentionWidth*2},
      {&decay,chunk*d.gdnValueHeads*4}, {&beta,chunk*d.gdnValueHeads*2},
      {&recurrentRows,chunk*d.attentionWidth*2},
      {&conv[0],3ull*d.convolutionDimension*2}, {&conv[1],3ull*d.convolutionDimension*2},
      {&state[0],uint64_t{d.gdnValueHeads}*128*128*4}, {&state[1],uint64_t{d.gdnValueHeads}*128*128*4}};
  }
  void reserve(uint32_t n) {
    if (ops::D3::storageRows(n) <= rows) return;
    auto sizes = workspace(n);
    for (auto &[b, bytes] : sizes) *b = {};
    for (auto &[b, bytes] : sizes) *b = allocate(bytes, "d3-workspace");
    rows = ops::D3::storageRows(n);
    if (visionWeights) return;
    auto *co = static_cast<float *>(cosine.contents()), *si = static_cast<float *>(sine.contents());
    for (uint32_t r=0; r<rows; ++r) for (uint32_t c=0; c<32; ++c) {
      float inverse = float(std::pow(geometry.rotaryTheta, -double(c)/32));
      co[r*32+c] = std::cos(float(r)*inverse); si[r*32+c] = std::sin(float(r)*inverse);
    }
  }
  Impl(metal::MetalBackend &b, const std::filesystem::path &path, uint32_t capacity, uint64_t limit, bool quantized)
      : backend(b), linear(b.capabilities(), ops::Int8Activations::Off, ops::StepKind::Prefill), images(b,"d3"), context(capacity), q4h(quantized), maximum(limit) {
    if (!context || context>262144 || !maximum) throw std::invalid_argument("invalid D3 context or memory limit");
    auto configPath = path.parent_path().parent_path()/"config.json";
    if (std::filesystem::file_size(configPath)>8*1024*1024) throw GgufError("D3 config exceeds size limit");
    NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:configPath.c_str()]];
    id config = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![config isKindOfClass:[NSDictionary class]] || ![config[@"decision_config"] isKindOfClass:[NSDictionary class]] ||
        (![config[@"decision_config"][@"type"] isEqual:@"vllm-d3"] &&
         ![config[@"decision_config"][@"type"] isEqual:@"h2o-lightning"] &&
         ![config[@"decision_config"][@"type"] isEqual:@"pplx-decider-v3"]))
      throw GgufError("missing D3 decision configuration");
    causal = [config[@"decision_config"][@"type"] isEqual:@"h2o-lightning"];
    decisionType = [config[@"decision_config"][@"type"] UTF8String];
    id ids = config[@"decision_config"][@"token_ids"];
    if (![ids isKindOfClass:[NSArray class]] || [ids count]<2 || [ids count]>255) throw GgufError("invalid D3 code IDs");
    std::set<uint32_t> seen;
    for (id v in ids) {
      if (![v isKindOfClass:[NSNumber class]] || [v doubleValue] != [v unsignedIntValue] ||
          [v unsignedIntValue]>=248320 || !seen.insert([v unsignedIntValue]).second)
        throw GgufError("invalid or repeated D3 code ID");
      codes.push_back([v unsignedIntValue]);
    }
    WeightSource source(path); GgufFile file(source);
    if ((decisionType == "pplx-decider-v3" && file.metadata().unsignedValue("pplx_decider.protocol_version") != 3) ||
        (decisionType != "pplx-decider-v3" && file.metadata().stringValue("qwen35.decision.type") != decisionType))
      throw GgufError("decision configuration does not match the GGUF");
    if (causal && file.metadata().unsignedValue("qwen35.attention.causal").value_or(1) == 0)
      causal = false;
    bool lite = file.metadata().unsignedValue("qwen35.embedding_length") == 1024;
    geometry = lite ? static_cast<QwenTargetDimensions>(Qwen3_5_0_8BLayout{})
                    : static_cast<QwenTargetDimensions>(Qwen3_5_4BLayout{});
    geometry.decisionHeadSize = 256;
    if (decisionType == "pplx-decider-v3") {
      id marker = config[@"decision_config"][@"marker_token_id"];
      if (![marker isKindOfClass:[NSNumber class]] || [marker doubleValue] != [marker unsignedIntValue] ||
          [marker unsignedIntValue] >= geometry.vocabularySize)
        throw GgufError("invalid PPLX marker token id");
      markerToken = [marker unsignedIntValue];
    }
    const auto plans = gguf::planImages(file, "qwen35", geometry, {.headTokens = codes});
    uint64_t estimated=0; for (const auto &p:plans) estimated += gguf::loadedBytes(p);
    for (auto &[buffer,bytes]:workspace(context)) estimated += (bytes+16383)/16384*16384;
    if (estimated>maximum) throw GgufError("D3 context and weights do not fit --max-memory");
    const GgufTargetPlan targetPlan{geometry.layers, 0, [&](const GgufFile &gguf, gguf::PlanOptions options) {
      return gguf::planImages(gguf, "qwen35", geometry, options);
    }};
    GgufTargetLoader loader(b, images, {path}, targetPlan, {}, {}, codes);
    if (lite) { Qwen3_5_0_8BLayout layout; layout.decisionHeadSize=256; weights=loadQwen3_5_0_8BWeights(b,layout,std::ref(loader)); }
    else { Qwen3_5_4BLayout layout; layout.decisionHeadSize=256; weights=loadQwen3_5_4BWeights(b,layout,std::ref(loader)); }
    if (config[@"vision_config"]) {
      if (decisionType != "pplx-decider-v3") throw GgufError("this decision encoder does not support vision");
      VisionLoader projector(configPath.parent_path()/"vision", VisionSource::Gguf, ops::kQwen4BVision);
      if (visionImageBytes(projector.layout()) > maximum - std::min(maximum, estimated))
        throw GgufError("PPLX vision weights exceed --max-memory");
      visionWeights.emplace(loadVisionTowerWeights(backend, images, projector));
    }
    weightSize=b.memoryStats().allocatedBytes;
    ops::LinearScratchSize need;
    std::visit([&](const auto &w) {
      const auto include=[&](const ops::Projection &p) {
        need.include(linear.scratchSize(p.shape(), SPLASH_PREFILL_TOKEN_BUDGET));
        for (const auto &s:p.blocks().segments) if (!s.isFloat())
          quantizedSize += s.plane0.allocatedBytes();
      };
      include(w.logitsProjection);
      for (const auto &l:w.layers) {
        std::visit([&](const auto &m) { include(m.inputProjection); include(m.outputProjection); },l.mixer);
        include(l.gateProjection); include(l.upProjection); include(l.downProjection);
      }
    },weights);
    // Native image allocations combine norms and projection planes. Keep those
    // whole allocations in weightBytes; quantizedWeightBytes reports source GGUF payloads.
    quantizedSize=0;
    for (const auto &t:file.tensors()) if (t.type!=ggml::kF32 && t.type!=ggml::kBF16 && t.type!=ggml::kF16) {
      quantizedSize += t.name=="output.weight" ? t.bytes/t.rows()*codes.size() : t.bytes;
    }
    scratch={allocate(need.input,"d3-linear-input"),allocate(need.sums,"d3-linear-sums"),
             allocate(need.partials,"d3-linear-partials"),allocate(need.counters,"d3-linear-counters"),
             allocate(need.rotated,"d3-linear-rotation")};
    reserve(128);
  }
  void validate(const ModernBertInput &in) const {
    if (in.tokens.empty() || in.tokens.size()>context || in.kind>2 || in.options.size()<2 || in.options.size()>codes.size() ||
        std::ranges::any_of(in.tokens,[&](uint32_t t){return t>=geometry.vocabularySize;}))
      throw std::invalid_argument("invalid D3 decision input");
    if (!in.readoutPositions.empty() && (decisionType != "pplx-decider-v3" ||
        in.readoutPositions.size() > ExecutionLimits::maximumScoreReadouts ||
        !std::ranges::is_sorted(in.readoutPositions) ||
        std::ranges::adjacent_find(in.readoutPositions) != in.readoutPositions.end() ||
        std::ranges::any_of(in.readoutPositions, [&](uint32_t row) {
          return row >= in.tokens.size() || in.tokens[row] != markerToken;
        })))
      throw std::invalid_argument("PPLX readouts must identify ordered marker tokens");
    if (!in.images.empty() && !visionWeights)
      throw std::invalid_argument("this encoder is serving without vision");
    if (auto error = imageSpansValidationError(in.images, in.tokens.size(), in.pixels.size(),
                                               ops::kQwen4BVision.patchSize))
      throw std::invalid_argument(std::string(*error));
    for (const auto &image : in.images)
      if (!std::ranges::all_of(in.tokens.subspan(image.offset, image.tokens), [](uint32_t token) { return token == 248056; }))
        throw std::invalid_argument("PPLX image span must cover image pad tokens");
    std::set<uint32_t> seen;
    for (uint32_t t:in.options) if (std::ranges::find(codes,t)==codes.end() || !seen.insert(t).second)
      throw std::invalid_argument("unknown or repeated D3 answer code");
  }
  // Use the same interleaved T/H/W axes as the generation target's M-RoPE.
  void fillImageRope(const ModernBertInput &in, MetalBuffer co, MetalBuffer si) {
    auto *cosines = static_cast<float *>(co.contents());
    auto *sines = static_cast<float *>(si.contents());
    float inverse[32];
    for (uint32_t pair = 0; pair < 32; ++pair)
      inverse[pair] = float(std::pow(geometry.rotaryTheta, -double(pair)/32));
    auto next = in.images.begin();
    uint32_t position = 0;
    for (uint32_t row = 0; row < in.tokens.size(); ++row) {
      uint32_t axes[] = {position, position, position};
      if (next != in.images.end() && row >= next->offset) {
        const uint32_t width = next->gridWidth / 2, height = next->gridHeight / 2;
        const uint32_t local = row - next->offset;
        axes[1] += local / width;
        axes[2] += local % width;
        if (row + 1 == next->end()) {
          position += std::max(width, height);
          ++next;
        }
      } else ++position;
      for (uint32_t pair = 0; pair < 32; ++pair) {
        const float angle = float(axes[pair % 3]) * inverse[pair];
        cosines[row*32+pair] = std::cos(angle);
        sines[row*32+pair] = std::sin(angle);
      }
    }
  }
  template<class W> void encode(metal::CommandGraph &g, const W &w, const ModernBertInput &in, uint32_t slot, bool selected) {
    const auto &d=geometry; const uint32_t n=in.tokens.size(), readout=n-1;
    auto input=view(tokens,uint64_t{slot}*rows*4); std::memcpy(input.contents(),in.tokens.data(),in.tokens.size_bytes());
    ops::Embedding::add(g,input,w.tokenEmbedding,hidden[0],n);
    const uint64_t rotaryOffset = visionWeights ? uint64_t{slot} * rows * 32 * 4 : 0;
    auto co = view(cosine, rotaryOffset), si = view(sine, rotaryOffset);
    if (visionWeights) fillImageRope(in, co, si);
    size_t pixelOffset = 0;
    for (const auto &image : in.images) {
      const auto grid = image.grid();
      const uint64_t pixelBytes = image.pixelBytes(ops::kQwen4BVision.patchSize);
      auto pixels = allocate(pixelBytes, "pplx-image-pixels");
      auto embedding = allocate(uint64_t{grid.mergedTokens()} * d.hiddenSize * 2, "pplx-image-embedding");
      std::memcpy(pixels.contents(), in.pixels.data() + pixelOffset, pixelBytes);
      pixelOffset += pixelBytes;
      vision->encode(g, grid, pixels, embedding);
      ops::RowCopy::add(g, embedding, {0,d.hiddenSize,0}, hidden[0], {image.offset,d.hiddenSize,0}, image.tokens, d.hiddenSize);
    }
    const auto chunk=[&](auto fn) {for (uint32_t first=0;first<n;first+=SPLASH_PREFILL_TOKEN_BUDGET) fn(first,std::min<uint32_t>(SPLASH_PREFILL_TOKEN_BUDGET,n-first));};
    for (uint32_t layer=0;layer<w.layers.size();++layer) {
      const auto &l=w.layers[layer]; auto src=hidden[layer&1], dst=hidden[(layer&1)^1];
      bool last=layer+1==w.layers.size(), selectedAttention=last&&selected&&in.readoutPositions.empty();
      // H2O keeps the full FFN batch geometry so selecting its last query
      // does not also switch the quantized linear operator's arithmetic.
      bool sliced=selectedAttention && decisionType!="h2o-lightning";
      if (const auto *m=std::get_if<QwenAttentionWeights>(&l.mixer)) {
        chunk([&](uint32_t first,uint32_t count) {
          ops::Normalization::addRms(g,view(src,uint64_t{first}*d.hiddenSize*2),l.inputNorm,normed,d.hiddenSize,count);
          auto p=view(packed,uint64_t{first}*d.packedFullWidth*2);
          linear.addProjection(g,normed,m->inputProjection,p,count,scratch);
          ops::D3::project(g, p, m->queryNorm, m->keyNorm, view(co, uint64_t{first} * 32 * 4),
                           view(si, uint64_t{first} * 32 * 4), view(queries, uint64_t{first} * 4 * 256 * 2),
                           view(keys, uint64_t{first} * 256 * 2), view(values, uint64_t{first} * 2),
                           {count, rows, d.attentionQueryHeads, d.attentionKvHeads}, q4h);
        });
        D3AttentionParams params{n,rows,selectedAttention?1:n,selectedAttention?readout:0,d.attentionQueryHeads,d.attentionKvHeads,uint32_t(q4h),uint32_t(causal)};
        if(q4h) ops::D3::quantizeKv(g,keys,values,transposedValues,kvCodes,kvScales,params);
        else ops::D3::transposeValues(g,values,transposedValues,params);
        ops::D3::attention(g,queries,keys,transposedValues,attention,params,kvScales);
        if (selectedAttention && !sliced && n>1) {
          const uint32_t width=d.attentionWidth/d.attentionKvHeads;
          ops::RowCopy::add(g,attention,{0,rows*width,0},attention,{0,rows*width,(n-1)*width},d.attentionKvHeads,width);
        }
      } else {
        for (auto &b:conv) ops::D3::zero(g,b);
        for (auto &b:state) ops::D3::zero(g,b);
      }
      uint32_t block=0;
      chunk([&](uint32_t first,uint32_t count) {
        if (sliced && (readout<first || readout>=first+count)) return;
        uint32_t start=sliced?readout:first, active=sliced?1:count;
        auto residualInput=view(src,uint64_t{start}*d.hiddenSize*2), result=view(dst,uint64_t{start}*d.hiddenSize*2);
        if (const auto *m=std::get_if<QwenGdnWeights>(&l.mixer)) {
          ops::Normalization::addRms(g,residualInput,l.inputNorm,normed,d.hiddenSize,active);
          linear.addProjection(g,normed,m->inputProjection,gpacked,active,scratch);
          const uint32_t a=block++&1, b=a^1;
          ops::GDN::addPrefill(g,backend,{gpacked,m->convolutionWeights,conv[a],conv[b],gqueries,gkeys,gvalues,
            m->decay,m->timeBias,decay,beta,state[a],state[b],recurrentRows,m->mixerNorm,mixed},
            {d.gdnKeyHeads,d.gdnValueHeads,128,d.convolutionDimension,d.packedGdnWidth},active,ops::GdnStateFormat::Float32,m->outputHeadOrder);
          linear.addResidualProjection(g,mixed,m->outputProjection,residualInput,residual,active,scratch);
        } else {
          const auto &attnWeights=std::get<QwenAttentionWeights>(l.mixer);
          auto attn=sliced?attention:view(attention,uint64_t{first}*4*256*2);
          ops::D3::gate(g, view(packed, uint64_t{start} * d.packedFullWidth * 2), attn, mixed,
                         {active, rows, d.attentionQueryHeads, d.attentionKvHeads});
          linear.addResidualProjection(g,mixed,attnWeights.outputProjection,residualInput,residual,active,scratch);
        }
        ops::Normalization::addRms(g,residual,l.postAttentionNorm,normed,d.hiddenSize,active);
        linear.addSwiGlu(g,{&l.gateProjection,&l.upProjection,&l.downProjection},{normed,gate,intermediate,scratch},residual,result,active);
      });
    }
    auto last = hidden[d.layers&1];
    uint32_t readouts = 1;
    MetalBuffer headInput = view(last,uint64_t{readout}*d.hiddenSize*2);
    if (!in.readoutPositions.empty()) {
      readouts = static_cast<uint32_t>(in.readoutPositions.size());
      for (uint32_t i = 0; i < readouts; ++i)
        ops::RowCopy::add(g,last,{in.readoutPositions[i],d.hiddenSize,0},residual,{i,d.hiddenSize,0},1,d.hiddenSize);
      headInput = residual;
    }
    ops::Normalization::addRms(g,headInput,w.finalNorm,normed,d.hiddenSize,readouts);
    linear.addProjection(g,normed,w.logitsProjection,view(logits,uint64_t{slot}*128*256*4),readouts,scratch);
  }
};
D3::D3(metal::MetalBackend &b,const std::filesystem::path &p,uint32_t c,uint64_t m,bool q):impl_(std::make_unique<Impl>(b,p,c,m,q)){}
D3::~D3()=default;
void D3::validate(const ModernBertInput &r)const{impl_->validate(r);}
std::vector<std::vector<float>> D3::scoreBatch(std::span<const ModernBertInput> in,bool selected){
  if(in.empty()||in.size()>4)throw std::invalid_argument("invalid D3 batch size");
  uint32_t rows=0;for(const auto &r:in){validate(r);rows=std::max<uint32_t>(rows,r.tokens.size());}impl_->reserve(rows);
  uint32_t patches = 0;
  for (const auto &request : in)
    for (const auto &image : request.images)
      patches = std::max(patches, static_cast<uint32_t>(image.grid().patches()));
  if (patches && (!impl_->vision || impl_->vision->maximumPatches() < patches)) {
    impl_->vision.reset();
    if (ops::Vision::scratchBytes(impl_->visionWeights->tensors.layout, patches) >
        impl_->maximum - std::min(impl_->maximum, impl_->backend.memoryStats().allocatedBytes))
      throw std::runtime_error("PPLX vision scratch exceeds --max-memory");
    impl_->vision = std::make_unique<ops::Vision>(impl_->backend, impl_->visionWeights->tensors, patches);
  }
  metal::CommandGraph g;uint32_t slot=0;
  for(const auto &r:in){std::visit([&](const auto &w){impl_->encode(g,w,r,slot,selected);},impl_->weights);++slot;}
  impl_->timing=impl_->backend.submitCommandAsync(g.command()).wait();
  std::vector<std::vector<float>> result;
  for(uint32_t i=0;i<in.size();++i){auto &row=result.emplace_back();const auto *scores=static_cast<const float *>(impl_->logits.contents())+i*128*256;
    for (size_t j = 0; j < std::max<size_t>(1, in[i].readoutPositions.size()); ++j)
      for (uint32_t t : in[i].options) {
        float v = scores[j * 256 + (std::ranges::find(impl_->codes,t)-impl_->codes.begin())];
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite D3 logit");
        row.push_back(v);
      }
  }
  return result;
}
std::vector<float> D3::score(std::span<const uint32_t> t,std::span<const uint32_t> o,uint32_t k,bool s){ModernBertInput r{t,o,k};return scoreBatch({&r,1},s).front();}
uint64_t D3::weightBytes()const noexcept{return impl_->weightSize;}
uint64_t D3::quantizedWeightBytes()const noexcept{return impl_->quantizedSize;}
uint64_t D3::workspaceBytes()const noexcept{return impl_->backend.memoryStats().allocatedBytes-impl_->weightSize-kvBytes();}
metal::CommandTiming D3::lastTiming()const noexcept{return impl_->timing;}
std::span<const uint32_t> D3::codeTokens()const noexcept{return impl_->codes;}
uint64_t D3::kvBytes()const noexcept{return impl_->kvCodes.allocatedBytes()+impl_->kvScales.allocatedBytes();}
std::string_view D3::decisionType()const noexcept{return impl_->decisionType;}
bool D3::hasVision()const noexcept{return impl_->visionWeights.has_value();}
}
