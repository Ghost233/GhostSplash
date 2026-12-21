#include "ModelFactory.hpp"
#include "AwakeClock.hpp"
#include "model/ModelSizing.hpp"
#include <chrono>
#include <optional>
#include <type_traits>
#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufTarget.hpp"
#include "model/LoraAdapter.hpp"
#include "model/QwenState.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"

#include <sys/sysctl.h>

#include <array>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace splash::model {

void requireCompatibleModel(const LoadedModel &model) {
  if (!model.descriptor.valid() ||
      model.descriptor.draft != model.draft.layout ||
      !std::visit(
          [&](const auto &target) {
            return model.descriptor.target == TargetLayout{target.layout} &&
                   (!model.descriptor.hasDraft() || target.layout.vocabularySize ==
                       model.draft.layout.vocabularySize);
          },
          model.target)) {
    throw std::invalid_argument(
        "target and draft model interfaces are incompatible");
  }
}

std::unique_ptr<VisionLoader> planVisionLoader(const std::filesystem::path &root, const ModelDescriptor &descriptor) {
  if (descriptor.visionSource != VisionSource::Safetensors && descriptor.visionSource != VisionSource::Gguf)
    return nullptr;
  return std::make_unique<VisionLoader>(root / "vision", descriptor.visionSource, descriptor.vision);
}

VisionTowerWeights loadVisionWeights(metal::MetalBackend &backend, WeightImages &images,
                                     const VisionLoader *loader) {
  return loader ? loadVisionTowerWeights(backend, images, *loader) : VisionTowerWeights{};
}

namespace {

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_8Layout &layout,
                         const QwenTargetFiles &files) {
  return loadQwen3_8Weights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_6MoeLayout &layout,
                         const QwenTargetFiles &files) {
  return loadQwen3_6MoeWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_5_0_8BLayout &layout, const QwenTargetFiles &files) {
  return loadQwen3_5_0_8BWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_5_4BLayout &layout,
                         const QwenTargetFiles &files) {
  return loadQwen3_5_4BWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_5_4BDFlashLayout &layout,
                         const QwenTargetFiles &files) {
  return loadQwen3_5_4BDFlashWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const FlintLayout &layout, const QwenTargetFiles &files) {
  return loadFlintWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Inkling2LoopLayout &layout,
                         const QwenTargetFiles &files) {
  return loadInkling2LoopWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const MuseGlimmerLayout &layout,
                         const QwenTargetFiles &files) {
  return loadMuseGlimmerWeights(backend, layout, files);
}

// A family's target, and a looped Qwen4's with its adapter.
template <class Layout>
TargetWeights readTarget(metal::MetalBackend &backend, WeightImages &, const ModelDescriptor &, const Layout &layout,
                         const QwenTargetFiles &files) {
  return readTarget(backend, layout, files);
}
TargetWeights readTarget(metal::MetalBackend &backend, WeightImages &images, const ModelDescriptor &descriptor,
                         const Qwen4ExpLayout &layout, const QwenTargetFiles &files) {
  std::optional<Qwen4LoopFiles> adapter;
  if (descriptor.loopAdapter) adapter.emplace(backend, images, *descriptor.loopAdapter, layout);
  return loadQwen4ExpWeights(backend, layout, files, adapter ? &*adapter : nullptr);
}

} // namespace

SparseRowStoreOptions streamedTableRows(const Qwen3_8Layout &) { return {}; }

SparseRowStoreOptions streamedTableRows(const Qwen3_6MoeLayout &) { return {}; }
SparseRowStoreOptions streamedTableRows(const Qwen3_5_4BLayout &) { return {}; }
SparseRowStoreOptions streamedTableRows(const Qwen3_5_4BDFlashLayout &) { return {}; }
SparseRowStoreOptions streamedTableRows(const Qwen3_5_0_8BLayout &) { return {}; }

SparseRowStoreOptions streamedTableRows(const FlintLayout &) { return {}; }

StreamedParts StreamedParts::loaded(const LoadedModel &model, bool kv) noexcept {
  const SparseRowStore *table = model.streamedTable();
  return {.experts = model.expertStore() != nullptr, .tableRowBytes = table ? table->table().rowBytes : 0, .kv = kv};
}

namespace {

// The target of `descriptor` in `root`, its images loaded into `images` as
// `options` says.
TargetWeights loadTarget(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &root,
                         const ModelDescriptor &descriptor, const ModelLoadOptions &options) {
  // The weights that stream from their files read on the engine's readers.
  const ExpertStoreOptions experts{.memoryBytes = options.expertMemoryBytes,
                                   .floorBytes = options.expertFloorBytes,
                                   .floorShare = options.expertFloorShare,
                                   .readers = options.readers};
  TargetWeights target = std::visit(
      [&](const auto &layout) -> TargetWeights {
        const std::filesystem::path directory = root / "target";
        // A streamed table's store: its memory and readers here, the rows a
        // step stages and prefetches from the family.
        SparseRowStoreOptions table = streamedTableRows(layout);
        table.cacheBytes = options.streamedTableBytes;
        table.readers = options.readers;
        table.fileCache = options.tableFileCache;
        switch (descriptor.targetSource) {
        case TargetSource::Safetensors: {
          if constexpr (std::remove_cvref_t<decltype(layout)>::loadsSafetensors) {
            const auto plan = safetensorsTargetPlan(layout, descriptor.integerSchemes);
            SafetensorsTargetLoader loader(backend, images, directory, plan, table, experts, options.weights,
                                           descriptor.oqh);
            return readTarget(backend, images, descriptor, layout, std::ref(loader));
          } else {
            throw std::invalid_argument(std::string(layout.family) + " loads from a GGUF only");
          }
        }
        case TargetSource::Gguf: {
          GgufTargetLoader loader(backend, images, findTargetGgufs(directory), ggufTargetPlan(layout), table,
                                  experts, {}, options.weights);
          return readTarget(backend, images, descriptor, layout, std::ref(loader));
        }
        }
        throw std::invalid_argument("unknown target source");
      },
      descriptor.target);
  // The root's LoRA adapter updates the projections it names (model/LoraAdapter.hpp).
  if (descriptor.lora)
    std::visit([&](auto &weights) { attachLoraAdapter(backend, weights, root / "lora", *descriptor.lora); }, target);
  return target;
}

} // namespace

QwenTargetGeometry plannedTargetGeometry(metal::MetalBackend &backend, const std::filesystem::path &root,
                                         const ModelDescriptor &descriptor, uint64_t streamedTableBytes,
                                         std::shared_ptr<SsdReaders> readers, gguf::Float16Weights weights) {
  if (!descriptor.valid()) throw std::invalid_argument("model descriptor is invalid");
  // Released before the first image, the images load reserved.
  WeightImages images(backend, descriptor.sourceIdentity);
  images.release();
  const TargetWeights target =
      loadTarget(backend, images, root, descriptor,
                 {.streamedTableBytes = streamedTableBytes, .readers = std::move(readers), .weights = weights});
  return std::visit(
      [&](const auto &weights) { return qwenTargetGeometry(weights, descriptor.draft.targetLayerIds()); }, target);
}

LoadedModel loadModel(metal::MetalBackend &backend,
                              const std::filesystem::path &root,
                              const ModelDescriptor &descriptor,
                              const ModelLoadOptions &options) {
  LoadedModel result;
  result.descriptor = descriptor;
  const auto started = AwakeClock::now();
  const FfnLoadOptions &ffn = options.ffn;
  requireFfnLoadOptions(ffn);
  result.ffnOptions = ffn;
  if ((ffn.mode != FfnWeightMode::FullFp16 || ffn.variant != ops::FfnPrefillVariant::Baseline) &&
      !std::holds_alternative<Qwen3_5_0_8BLayout>(descriptor.target) &&
      !std::holds_alternative<Qwen3_5_4BLayout>(descriptor.target) &&
      !std::holds_alternative<Qwen3_5_4BDFlashLayout>(descriptor.target))
    throw std::invalid_argument("quantized FFN experiment requires Qwen3.5-4B");
  if (!result.descriptor.valid())
    throw std::invalid_argument("model descriptor is invalid");
  result.images = std::make_shared<WeightImages>(backend, result.descriptor.sourceIdentity);
  WeightImages &images = *result.images;
  // Every source's metadata is checked before the first image is written:
  // the vision tower's, the draft's and the LoRA adapter's here, the target's
  // by its loader.
  const auto vision = planVisionLoader(root, result.descriptor);
  std::optional<DraftCheckpointLoader> draft;
  if (result.descriptor.hasDraft())
    draft.emplace(backend, images, root / "draft", result.descriptor.draft);
  if (result.descriptor.lora)
    static_cast<void>(loraAdapterBytes(root / "lora", *result.descriptor.lora,
                                       std::visit([](const auto &layout) { return loraTargetShapes(layout); },
                                                  result.descriptor.target)));
  result.target = loadTarget(backend, images, root, result.descriptor, options);
  if (draft) result.draft = loadDFlashDraftWeights(backend, *draft, result.descriptor.draft);
  result.vision = loadVisionWeights(backend, images, vision.get());

  const auto loadedAt = AwakeClock::now();
  result.loadTimings.sourceSeconds = std::chrono::duration<double>(loadedAt - started).count();
  const auto policy = [&](auto &target) {
    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(target)>, Qwen3_5_0_8BWeights> || std::is_same_v<std::remove_cvref_t<decltype(target)>, Qwen3_5_4BWeights> ||
                  std::is_same_v<std::remove_cvref_t<decltype(target)>, Qwen3_5_4BDFlashWeights>)
      for (auto &layer : target.layers) {
        layer.gateProjection.ffn = {ops::FfnRole::Gate, ffn.variant, ffn.trace};
        layer.upProjection.ffn = {ops::FfnRole::Up, ffn.variant, ffn.trace};
        layer.downProjection.ffn = {ops::FfnRole::Down, ffn.variant, ffn.trace};
      }
  };
  std::visit(policy, result.target);
  if (ffn.mode != FfnWeightMode::Quantized) {
    if (auto *target = std::get_if<Qwen3_5_0_8BWeights>(&result.target))
      buildQwen3_5_0_8BPrefillCache(backend, images, *target, ffn.mode == FfnWeightMode::LimitedFp16 ? ffn.budgetBytes : UINT64_MAX);
    if (auto *target = std::get_if<Qwen3_5_4BWeights>(&result.target))
      buildQwen3_5_4BPrefillCache(backend, images, *target, ffn.mode == FfnWeightMode::LimitedFp16 ? ffn.budgetBytes : UINT64_MAX);
    if (auto *target = std::get_if<Qwen3_5_4BDFlashWeights>(&result.target))
      buildQwen3_5_4BPrefillCache(backend, images, *target, ffn.mode == FfnWeightMode::LimitedFp16 ? ffn.budgetBytes : UINT64_MAX);
  }

  result.loadTimings.ffnCacheSeconds = std::chrono::duration<double>(AwakeClock::now() - loadedAt).count();
  std::vector<WeightFileRecord> records(result.targetFiles().begin(),
                                        result.targetFiles().end());
  records.insert(records.end(), result.draft.files.begin(),
                 result.draft.files.end());
  records.insert(records.end(), result.vision.files.begin(),
                 result.vision.files.end());
  result.manifestFingerprintSha256 = weightManifestFingerprint(records);
  if (result.descriptor.lora)
    result.manifestFingerprintSha256 =
        weightDigest(result.manifestFingerprintSha256 + " target " + result.targetManifestFingerprint());
  requireCompatibleModel(result);
  return result;
}

uint64_t modelWeightBytes(const std::filesystem::path &root, const ModelDescriptor &descriptor, FfnLoadOptions ffn) {
  const StreamableWeights weights =
      streamableWeights(root, descriptor, {.streamExperts = true, .streamTable = true}, ffn);
  return weights.loadedBytes + weights.expertBytes + weights.tableBytes;
}

std::string stepCostsKey(const LoadedModel &model, const kv::PageStorage &kvPages,
                         const QwenStateStorage &stateStorage, const ops::ExecutionPlans &operators,
                         const metal::MetalBackend &backend, std::string_view buildId) {
  // The macOS version and build, as the kernel names them.
  const auto kernel = [](const char *name) {
    std::array<char, 64> value{};
    size_t size = value.size();
    return sysctlbyname(name, value.data(), &size, nullptr, 0) ? std::string() : std::string(value.data());
  };
  const ExpertStoreStats experts = model.expertStore() ? model.expertStore()->stats() : ExpertStoreStats{};
  const SparseRowStore *table = model.streamedTable();
  return "verify budget step costs models " + model.manifestFingerprintSha256 + " kv " +
         std::string(kv::formatName(kvPages.layout().format)) + " state " +
         std::string(ops::formatName(stateStorage.layout().target.format)) + " int8 activations " +
         std::to_string(operators.linear().int8Activations() == ops::Int8Activations::On) + " experts " +
         std::to_string(experts.capBytes) + " floor " + std::to_string(experts.floorBytes) + " table " +
         std::to_string(table ? table->committedBytes() : 0) + " device " + backend.capabilities().deviceName +
         " macos " + kernel("kern.osproductversion") + " " + kernel("kern.osversion") + " build " +
         std::string(buildId) + " lanes ";
}

} // namespace splash::model
