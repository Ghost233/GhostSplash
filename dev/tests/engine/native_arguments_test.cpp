// The serve-native command lines the server writes, as the engine reads them
// (native_command_golden.txt), and the ones the engine refuses.

#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "engine/NativeArguments.hpp"
#include "model/ModelFactory.hpp"
#include "model/WeightSource.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace splash;
using engine::NativeArguments;
using engine::StreamedSetting;
using splash::test::rejects;
using splash::test::require;

// The directory of the model configurations (dev/tests/fixtures/model-configs).
std::filesystem::path modelConfigs;

// A model directory the engine accepts: the target and draft directories and
// the assembly's record and configurations of a supported MLX model.
class ModelDirectory final {
public:
  explicit ModelDirectory(std::string_view family = "qwen3.8-27b") {
    for (const char *directory : {"target", "draft"})
      std::filesystem::create_directory(path() / directory);
    test::writeFile(path() / "model.json",
                    R"({"version":1,"model":"mlx-community/Qwen3.8-27B-4bit",)"
                    R"("target_format":"mlx-affine","vision_format":"none"})");
    const std::filesystem::path configs = modelConfigs / family;
    std::filesystem::copy_file(configs / "config.json", path() / "config.json");
    std::filesystem::copy_file(configs / "draft" / "config.json", path() / "draft" / "config.json");
  }

  [[nodiscard]] const std::filesystem::path &path() const noexcept {
    return directory_.path();
  }

private:
  test::TemporaryDirectory directory_{"splash-native-arguments"};
};

// The whole command line, after the executable's name.
NativeArguments parseCommand(const std::vector<std::string> &arguments) {
  std::vector<const char *> argv{"splash"};
  for (const std::string &argument : arguments)
    argv.push_back(argument.c_str());
  return engine::parseNativeArguments(static_cast<int>(argv.size()),
                                      argv.data());
}

// serve-native with the model directory and the arguments after it.
NativeArguments parse(const ModelDirectory &model,
                      const std::vector<std::string> &arguments) {
  std::vector<std::string> command{"serve-native", model.path().string()};
  command.insert(command.end(), arguments.begin(), arguments.end());
  return parseCommand(command);
}

// Each golden line's arguments after MODEL_DIRECTORY, by its name; the serve
// options between are the server's to read.
std::map<std::string, std::vector<std::string>> readGolden(const char *path) {
  std::ifstream file(path);
  if (!file)
    throw std::runtime_error(std::string("cannot read ") + path);
  std::map<std::string, std::vector<std::string>> golden;
  for (std::string line; std::getline(file, line);) {
    if (line.empty() || line.front() == '#')
      continue;
    const size_t options = line.find('|');
    const size_t arguments = line.find('|', options + 1);
    if (arguments == std::string::npos)
      throw std::runtime_error("golden line without its arguments: " + line);
    std::string name;
    std::istringstream(line.substr(0, options)) >> name;
    std::istringstream words(line.substr(arguments + 1));
    std::vector<std::string> values;
    for (std::string word; words >> word;)
      values.push_back(word);
    golden.emplace(std::move(name), std::move(values));
  }
  return golden;
}

// Every line the server writes reads as the server means it: what the
// engine reads with no options, with what the line changes and nothing else.
void testTargetOnlyModelDirectory() {
  const test::TemporaryDirectory root("splash-native-target-only");
  std::filesystem::create_directory(root.path() / "target");
  test::writeFile(root.path() / "model.json",
      R"({"version":1,"model":"local/qwen4b","target_format":"gguf","vision_format":"none","sources":{"draft":null}})");
  test::writeFile(root.path() / "config.json",
      R"({"text_config":{"model_type":"qwen3_5_text","hidden_size":2560,"max_position_embeddings":262144,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":256,"num_hidden_layers":32,"vocab_size":248320}})");
  const auto arguments = parseCommand({"serve-native", root.path().string(), "33792", "12884901888", "0", "--ane", "off"});
  require(arguments.model.family() == "Qwen3.5-4B" && !arguments.model.hasDraft() &&
              arguments.maxContext == 33792 && !std::filesystem::exists(root.path() / "draft"),
          "ordinary 4B startup must accept its real assembly without a draft directory");
  require(arguments.ffnLoading.mode == model::FfnWeightMode::FullFp16,
          "ordinary startup changed the existing FFN cache default");
  for (const char *setting : {"on", "off"}) {
    const auto read = parseCommand({"serve-native", root.path().string(), "auto", "auto",
                                   "--experimental-quantized-ffn", setting});
    require(read.ffnLoading.mode == (std::string_view(setting) == "on"
                ? model::FfnWeightMode::Quantized : model::FfnWeightMode::FullFp16) &&
            read.ffnLoading.variant == ops::FfnPrefillVariant::Baseline &&
            read.ffnLoading.budgetBytes == 0 && !read.ffnLoading.trace,
            "experimental FFN switch lost its mode or enabled another experiment");
  }
  std::filesystem::create_directory(root.path() / "draft");
  std::filesystem::copy_file(modelConfigs / "qwen3.5-4b/draft/config.json",
                             root.path() / "draft/config.json");
  test::writeFile(root.path() / "model.json",
      R"({"version":1,"model":"local/qwen4b","target_format":"gguf","vision_format":"none"})");
  const auto draft = parseCommand({"serve-native", root.path().string(), "auto", "auto",
                                  "--experimental-quantized-ffn", "on"});
  require(draft.model.hasDraft() && draft.ffnLoading.mode == model::FfnWeightMode::Quantized,
          "experimental FFN did not support 4B with Standard DFlash");
  std::filesystem::remove_all(root.path() / "draft");
  test::writeFile(root.path() / "model.json",
      R"({"version":1,"model":"local/qwen4b","target_format":"gguf","vision_format":"none","sources":{"draft":null}})");
  test::writeFile(root.path() / "config.json",
      R"({"text_config":{"model_type":"qwen3_5_text","hidden_size":2560,"max_position_embeddings":262144,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":256,"num_hidden_layers":32,"vocab_size":248320},)"
      R"("decision_config":{"type":"kev","head_size":512,"temperatures":{"choice":1,"score":1,"noul":1},"chat_template":"test"}})");
  rejects([&] {
    static_cast<void>(parseCommand({"serve-native", root.path().string(), "auto", "auto",
                                    "--experimental-quantized-ffn", "on"}));
  }, "only supports Qwen3.5-4B generation", "experimental FFN accepted a Kev decision model");
}

void testServerCommandLines(const char *path) {
  const ModelDirectory model;
  constexpr uint64_t kGiB = uint64_t{1} << 30;
  NativeArguments defaults;
  defaults.modelRoot = std::filesystem::canonical(model.path());
  using Change = std::function<void(NativeArguments &)>;
  const std::map<std::string, Change> changes{
      {"defaults", [](NativeArguments &) {}},
      {"limits",
       [](NativeArguments &read) {
         read.maxContext = 102400;
         read.maxMemoryBytes = 32 * kGiB;
       }},
      // No quota is the automatic one.
      {"disk_auto", [](NativeArguments &) {}},
      {"disk_off", [](NativeArguments &read) { read.maxCacheDisk = {}; }},
      {"disk", [](NativeArguments &read) { read.maxCacheDisk = {.bytes = 5 * kGiB}; }},
      {"disk_writes", [](NativeArguments &read) { read.maxCacheDiskWritesBytes = 200 * kGiB; }},
      {"history_spacing", [](NativeArguments &read) { read.cacheHistorySpacingTokens = 16384; }},
      {"persistent_auto", [](NativeArguments &read) { read.persistentCache = true; }},
      {"persistent",
       [](NativeArguments &read) {
         read.maxCacheDisk = {.bytes = 5 * kGiB};
         read.persistentCache = true;
       }},
      {"persistent_dir",
       [](NativeArguments &read) {
         read.maxCacheDisk = {.bytes = 5 * kGiB};
         read.persistentCache = true;
         read.cacheRoot = "/srv/cache";
       }},
      {"bf16", [](NativeArguments &read) { read.kvFormat = kv::Format::BFloat16; }},
      {"q4h", [](NativeArguments &read) { read.kvFormat = kv::Format::Int4Hadamard; }},
      {"q4_0", [](NativeArguments &read) { read.kvFormat = kv::Format::Q4_0Hadamard; }},
      {"q4_0_unrotated", [](NativeArguments &read) { read.kvFormat = kv::Format::Q4_0Unrotated; }},
      {"nvfp4", [](NativeArguments &read) { read.kvFormat = kv::Format::Nvfp4; }},
      {"disk_bf16",
       [](NativeArguments &read) {
         read.maxCacheDisk = {.bytes = 5 * kGiB};
         read.kvFormat = kv::Format::BFloat16;
       }},
      {"state_bf16",
       [](NativeArguments &read) { read.stateFormat = ops::GdnStateFormat::BFloat16; }},
      {"idle_release", [](NativeArguments &read) { read.idleReleaseSeconds = 1800.0; }},
      {"idle_release_off",
       [](NativeArguments &read) {
         read.idleReleaseSeconds = std::numeric_limits<double>::infinity();
       }},
      {"decode_share",
       [](NativeArguments &read) {
         read.maxCacheDisk = {.bytes = 5 * kGiB};
         read.decodeShare = 0.0;
       }},
      {"decode_gap", [](NativeArguments &read) { read.decodeGapMilliseconds = 250.0; }},
      {"decode_gap_most", [](NativeArguments &read) { read.decodeGapMilliseconds = 30000.0; }},
      {"decode_gap_default", [](NativeArguments &read) { read.decodeGapMilliseconds = 500.0; }},
      {"gpu_share", [](NativeArguments &read) { read.gpuSharePercent = 60; }},
      {"gpu_share_default", [](NativeArguments &read) { read.gpuSharePercent = 100; }},
      {"image_patches", [](NativeArguments &read) { read.maxImagePatches = 4096; }},
      {"image_patches_rounded",
       [](NativeArguments &read) { read.maxImagePatches = 3904; }},
      // The server's default pixel limit is the engine's default limit of
      // 4194304 / (16 x 16) patches, so the server leaves it out.
      {"image_patches_default",
       [](NativeArguments &read) { read.maxImagePatches = 16384; }},
      // A family whose server takes video states its video format's most:
      // Muse Glimmer's 600 frames of 256 tokens of 56 x 56 RGB pixels.
      {"video_muse_glimmer", [](NativeArguments &read) { read.maxVideoBytes = 1'445'068'800; }},
      {"idle_sleep", [](NativeArguments &read) { read.preventIdleSleep = false; }},
      {"disable_ane", [](NativeArguments &read) { read.neuralEngine = false; read.aneFfn.enabled = false; }},
      {"ane_fixed", [](NativeArguments &read) { read.aneFfn.given = engine::AneFfnSetting::Given{0.5, 512}; }},
      {"ane_gpu", [](NativeArguments &read) { read.neuralEngine = false; read.aneFfn.enabled = false; }},
      {"ane_recovery", [](NativeArguments &read) { read.aneFfn.recovery.enabled = true; read.aneFfn.recovery.maximumIdleWatts = 0.02; }},
      {"ane_reference_auto", [](NativeArguments &read) { read.aneFfn.powerReference.mode = ane::PowerReferenceSetting::Mode::Automatic; }},
      {"ane_reference_manual", [](NativeArguments &read) {
        read.aneFfn.recovery.enabled = true; read.aneFfn.recovery.maximumPowerPercent = 50;
        read.aneFfn.powerReference = {ane::PowerReferenceSetting::Mode::Manual, 6};
      }},
      {"lookup", [](NativeArguments &read) { read.optionalFeatures.promptLookup = true; read.optionalFeatures.lookupMinimumMatch = 3; }},
      {"compact", [](NativeArguments &read) {
        read.optionalFeatures.compactDraftHead = true; read.optionalFeatures.compactCapacity = 65536;
        read.optionalFeatures.compactRanking = "/tmp/ranking";
      }},
      {"fast_topk", [](NativeArguments &read) { read.optionalFeatures.fastTopK = true; }},
      {"features_off", [](NativeArguments &) {}},
      {"recalibrate_ane", [](NativeArguments &read) { read.recalibrateAne = true; }},
      {"activations_bf16",
       [](NativeArguments &read) {
         read.activations = ops::ActivationPrecision::Bf16;
         read.int8Activations = ops::Int8Activations::Off;
       }},
      {"verify_rows_all", [](NativeArguments &read) { read.verifyRows = model::VerifyRows::All; }},
      // The defaults the server leaves out are the engine's: each meaning
      // names the value, so a change of the engine's default fails it.
      {"verify_rows_auto", [](NativeArguments &read) { read.verifyRows = model::VerifyRows::Auto; }},
      {"activations_auto",
       [](NativeArguments &read) {
         read.activations = ops::ActivationPrecision::Auto;
         read.int8Activations = ops::Int8Activations::On;
       }},
      {"max_concurrent_requests", [](NativeArguments &read) { read.lanes = 64; }},
      {"max_concurrent_requests_default", [](NativeArguments &read) { read.lanes = 4; }},
      {"kv_format_default", [](NativeArguments &read) { read.kvFormat = kv::Format::Int8; }},
      {"state_format_default",
       [](NativeArguments &read) { read.stateFormat = ops::GdnStateFormat::Float32; }},
      {"cached_states_exact", [](NativeArguments &read) { read.exactCachedStates = true; }},
      {"cached_states_default", [](NativeArguments &read) { read.exactCachedStates = false; }},
      {"weights_auto", [](NativeArguments &read) { read.weights = model::gguf::Float16Weights::Q8_0; }},
      {"weights_default",
       [](NativeArguments &read) { read.weights = model::gguf::Float16Weights::Published; }},
      // A relaunch asks for the first engine's context beside that engine's
      // MAX_CONTEXT: it is planned as that engine was, and serves what its
      // plan holds of the context.
      {"relaunch", [](NativeArguments &read) { read.relaunchContext = 61433; }},
      {"relaunch_limits",
       [](NativeArguments &read) {
         read.maxContext = 102400;
         read.relaunchContext = 61433;
         read.maxMemoryBytes = 32 * kGiB;
       }},
      // Past the native window, YaRN by the context over it.
      {"yarn",
       [](NativeArguments &read) {
         read.maxContext = 1000000;
         read.model.ropeScaling = {3.814697265625, 262144};
       }},
      {"yarn_double",
       [](NativeArguments &read) {
         read.maxContext = 524288;
         read.model.ropeScaling = {2.0, 262144};
       }},
      {"ple_memory", [](NativeArguments &read) { read.pleMemory = {StreamedSetting::Mode::Size, 2 * kGiB}; }},
      {"ple_memory_off", [](NativeArguments &read) { read.pleMemory = {StreamedSetting::Mode::Off, 0}; }},
      {"ple_file_cache", [](NativeArguments &read) { read.pleFileCache = model::TableFileCache::On; }},
      {"ple_file_cache_off", [](NativeArguments &read) { read.pleFileCache = model::TableFileCache::Off; }},
      {"ple_file_cache_default", [](NativeArguments &read) { read.pleFileCache = model::TableFileCache::Auto; }},
      {"expert_memory",
       [](NativeArguments &read) { read.expertMemory = {StreamedSetting::Mode::Size, 16 * kGiB}; }},
      {"expert_memory_off", [](NativeArguments &read) { read.expertMemory = {StreamedSetting::Mode::Off, 0}; }},
      // Auto is the engine's default, which the server leaves out.
      {"expert_memory_auto", [](NativeArguments &) {}},
      {"sparse_kv_memory", [](NativeArguments &read) { read.sparseKvMemory = 1200 * (kGiB >> 10); }},
  };
  // Every field but the model inspected from the directory, whose RoPE
  // scaling MAX_CONTEXT sets.
  const auto same = [](const NativeArguments &read, const NativeArguments &meant) {
    return read.modelRoot == meant.modelRoot && read.maxContext == meant.maxContext &&
           read.model.ropeScaling == meant.model.ropeScaling &&
           read.relaunchContext == meant.relaunchContext &&
           read.maxMemoryBytes == meant.maxMemoryBytes &&
           read.maxCacheDisk.automatic == meant.maxCacheDisk.automatic &&
           read.maxCacheDisk.bytes == meant.maxCacheDisk.bytes &&
           read.maxCacheDiskWritesBytes == meant.maxCacheDiskWritesBytes &&
           read.cacheHistorySpacingTokens == meant.cacheHistorySpacingTokens &&
           read.persistentCache == meant.persistentCache && read.cacheRoot == meant.cacheRoot &&
           read.kvFormat == meant.kvFormat && read.stateFormat == meant.stateFormat &&
           read.ffnLoading.mode == meant.ffnLoading.mode &&
           read.exactCachedStates == meant.exactCachedStates &&
           read.decodeShare == meant.decodeShare && read.decodeGapMilliseconds == meant.decodeGapMilliseconds &&
           read.gpuSharePercent == meant.gpuSharePercent &&
           read.maxImagePatches == meant.maxImagePatches && read.maxVideoBytes == meant.maxVideoBytes &&
           read.idleReleaseSeconds == meant.idleReleaseSeconds &&
           read.preventIdleSleep == meant.preventIdleSleep &&
            read.neuralEngine == meant.neuralEngine && read.recalibrateAne == meant.recalibrateAne && read.aneFfn.enabled == meant.aneFfn.enabled &&
            bool(read.aneFfn.given) == bool(meant.aneFfn.given) &&
            (!read.aneFfn.given || (read.aneFfn.given->share == meant.aneFfn.given->share &&
                                  read.aneFfn.given->minimumRows == meant.aneFfn.given->minimumRows)) &&
            read.aneFfn.recovery.enabled == meant.aneFfn.recovery.enabled &&
            read.aneFfn.recovery.maximumIdleWatts == meant.aneFfn.recovery.maximumIdleWatts &&
            read.aneFfn.recovery.maximumPowerPercent == meant.aneFfn.recovery.maximumPowerPercent &&
            read.aneFfn.powerReference.mode == meant.aneFfn.powerReference.mode &&
            read.aneFfn.powerReference.manualWatts == meant.aneFfn.powerReference.manualWatts &&
            read.optionalFeatures.promptLookup == meant.optionalFeatures.promptLookup &&
            read.optionalFeatures.compactDraftHead == meant.optionalFeatures.compactDraftHead &&
            read.optionalFeatures.fastTopK == meant.optionalFeatures.fastTopK &&
            read.optionalFeatures.lookupMinimumMatch == meant.optionalFeatures.lookupMinimumMatch &&
            read.optionalFeatures.compactCapacity == meant.optionalFeatures.compactCapacity &&
            read.optionalFeatures.compactRanking == meant.optionalFeatures.compactRanking &&
            read.pleMemory == meant.pleMemory && read.pleFileCache == meant.pleFileCache &&
            read.expertMemory == meant.expertMemory &&
            read.sparseKvMemory == meant.sparseKvMemory && read.kvSpillAlways == meant.kvSpillAlways &&
            read.activations == meant.activations &&
            read.int8Activations == meant.int8Activations && read.weights == meant.weights &&
            read.verifyRows == meant.verifyRows && read.lanes == meant.lanes;
  };
  const auto golden = readGolden(path);
  require(golden.size() == changes.size(),
          "a golden command line has no meaning to check, or a meaning no line");
  for (const auto &[name, arguments] : golden) {
    const auto change = changes.find(name);
    require(change != changes.end(), "the golden command line " + name + " has no meaning");
    NativeArguments meant = defaults;
    change->second(meant);
    require(same(parse(model, arguments), meant),
            "the engine did not read the server's " + name + " command line as "
            "the server means it");
  }
}

// The Neural Engine split is on unless --ane off turns it off; --ane on, which
// the server never writes, keeps it on.
void testNeuralEngine() {
  const ModelDirectory model;
  require(parse(model, {"auto", "auto"}).neuralEngine &&
              parse(model, {"auto", "auto", "--ane", "on"}).neuralEngine &&
              !parse(model, {"auto", "auto", "--ane", "off"}).neuralEngine,
          "--ane did not reach the arguments as given");
}

// Activations may round to int8 under --activations auto and stay bf16 under
// --activations bf16; without the option the arguments name neither, and the
// model's family gives its default (ModelDescriptor::activations). q4h uses
// the BF16 policy outside attention and requires Q4H KV.
void testActivations() {
  const ModelDirectory model;
  require(!parse(model, {"auto", "auto"}).int8Activations &&
              parse(model, {"auto", "auto"}).activations == ops::ActivationPrecision::Auto &&
              parse(model, {"auto", "auto", "--activations", "auto"}).int8Activations == ops::Int8Activations::On &&
              parse(model, {"auto", "auto", "--activations", "auto"}).activations == ops::ActivationPrecision::Auto &&
              parse(model, {"auto", "auto", "--activations", "bf16"}).int8Activations == ops::Int8Activations::Off &&
              parse(model, {"auto", "auto", "--activations", "bf16"}).activations == ops::ActivationPrecision::Bf16,
          "--activations did not reach the arguments as given");
  const ModelDirectory moe("qwen3.6-35b-a3b");
  const auto q4h = parse(moe, {"auto", "auto", "--activations", "q4h", "--kv-format", "q4h"});
  require(q4h.activations == ops::ActivationPrecision::Query4,
          "--activations q4h did not select four-bit queries");
  rejects([&] { (void)parse(moe, {"auto", "auto", "--activations", "q4h"}); },
          "requires --kv-format q4h", "four-bit queries accepted INT8 KV");
  rejects([&] { (void)parse(model, {"auto", "auto", "--activations", "q4h", "--kv-format", "q4h"}); },
          "only supports Qwen3.6-35B-A3B", "four-bit queries accepted an unsupported family");
}

// --verify-rows auto, which the server never writes, is the engine's rule.
void testVerifyRows() {
  const ModelDirectory model;
  require(parse(model, {"auto", "auto"}).verifyRows == model::VerifyRows::Auto &&
              parse(model, {"auto", "auto", "--verify-rows", "auto"}).verifyRows == model::VerifyRows::Auto,
          "--verify-rows auto was not the engine's rule");
}

// --ple-file-cache is auto unless given, the engine's as the server's: an
// MLX checkpoint's table reads through the file cache on a Mac of 48 GiB or
// more, and a GGUF's table, or any table on a smaller Mac, as off
// (model::tableFileCacheOf). The Mac's memory is given, not read.
void testPleFileCacheDefault() {
  const ModelDirectory model;
  constexpr uint64_t kGiB = uint64_t{1} << 30;
  using enum model::TableFileCache;
  const model::TableFileCache asked = parse(model, {"auto", "auto"}).pleFileCache;
  require(asked == Auto && engine::RuntimeResourcesConfig{}.pleFileCache == Auto &&
              model::ModelLoadOptions{}.tableFileCache == Auto,
          "--ple-file-cache is not auto unless given");
  for (const uint64_t memory : {48 * kGiB, 64 * kGiB, 128 * kGiB})
    require(model::tableFileCacheOf(asked, true, memory) == Auto,
            "by default an MLX table read uncached on a Mac of 48 GiB or more");
  for (const uint64_t memory : {48 * kGiB - 16384, 36 * kGiB, 24 * kGiB, 16 * kGiB})
    require(model::tableFileCacheOf(asked, true, memory) == Off,
            "by default an MLX table read through the file cache on a Mac under 48 GiB");
  for (const uint64_t memory : {16 * kGiB, 48 * kGiB, 128 * kGiB})
    require(model::tableFileCacheOf(asked, false, memory) == Off,
            "by default a GGUF's table read through the file cache");
}

// The stores' memory is the planner's unless set, which the server writes
// only for off or a size; --kv-spill always, which only validation passes,
// spills every request of a target that can.
void testStreamedMemoryAndSpill() {
  const ModelDirectory model;
  const NativeArguments automatic =
      parse(model, {"auto", "auto", "--expert-memory", "auto", "--ple-memory", "auto", "--sparse-kv-memory", "auto"});
  require(automatic.expertMemory == StreamedSetting{} && automatic.pleMemory == StreamedSetting{} &&
              !automatic.sparseKvMemory && !automatic.kvSpillAlways,
          "auto did not leave the stores to the planner");
  require(parse(model, {"auto", "auto", "--kv-spill", "always"}).kvSpillAlways, "--kv-spill always was not read");
}

// A command line the server never writes is refused with what is wrong.
void testRefusals() {
  const ModelDirectory model;
  const auto refuses = [&](const std::vector<std::string> &arguments,
                           std::string_view expected) {
    rejects([&] { static_cast<void>(parse(model, arguments)); }, expected,
            "the engine read a command line it must refuse");
  };
  refuses({"auto", "auto", "--kv-format", "fp16"},
          // The choices kv::formatChoices() names, whose tail order follows
          // the format table; this test pins the stable head of that list.
          "--kv-format requires int8, bf16");
  // An option's missing value fails its check.
  refuses({"auto", "auto", "--kv-format"}, "--kv-format requires int8, bf16");
  refuses({"auto", "auto", "--state-format", "fp16"},
          "--state-format requires fp32 or bf16");
  refuses({"auto", "auto", "--state-format"}, "--state-format requires fp32 or bf16");
  refuses({"auto", "auto", "--cached-states", "fp32"}, "--cached-states requires int8 or exact");
  for (const char *share : {"-1", "nan", "inf", "half"})
    refuses({"auto", "auto", "--decode-share", share},
            "--decode-share requires a nonnegative number");
  for (const char *gap : {"0", "-250", "nan", "inf", "soon", "", "37.5", "30001", "1e300", "1e-300", "5e-324"})
    refuses({"auto", "auto", "--decode-gap", gap}, "--decode-gap requires whole milliseconds in [1, 30000]");
  for (const char *percent : {"49", "10", "9", "101", "0", "60.5", "-60", ""})
    refuses({"auto", "auto", "--gpu-share", percent}, "--gpu-share requires a percent in [50, 100]");
  for (const uint32_t percent : {50U, 75U, 100U})
    require(parse(model, {"auto", "auto", "--gpu-share", std::to_string(percent)}).gpuSharePercent == percent,
            "--gpu-share " + std::to_string(percent) + " was not read");
  for (const char *patches : {"0", "6", "16388"})
    refuses({"auto", "auto", "--max-image-patches", patches},
            "--max-image-patches requires a positive multiple of 4");
  for (const char *bytes : {"0", "-1", "1.5G", ""})
    refuses({"auto", "auto", "--max-video-bytes", bytes}, "--max-video-bytes requires a positive integer byte count");
  // The server passes seconds: a duration's unit is its to resolve.
  for (const char *release : {"0", "-1", "30m", "inf"})
    refuses({"auto", "auto", "--idle-release", release},
            "--idle-release requires off or a positive number of seconds");
  refuses({"auto", "auto", "--idle-sleep", "never"},
          "--idle-sleep requires prevent or allow");
  refuses({"auto", "auto", "--ane", "gpu"}, "--ane requires on or off");
  for (const char *option : {"--ane-power-recovery", "--prompt-lookup", "--compact-draft-head", "--fast-topk",
                              "--experimental-quantized-ffn"}) {
    refuses({"auto", "auto", option, "1"}, std::string(option) + " requires on or off");
    refuses({"auto", "auto", option}, std::string(option) + " requires on or off");
  }
  refuses({"auto", "auto", "--experimental-quantized-ffn", "on"},
          "only supports Qwen3.5-4B generation");
  require(parse(model, {"auto", "auto", "--experimental-quantized-ffn", "off"}).ffnLoading.mode ==
              model::FfnWeightMode::FullFp16,
          "experimental FFN off rejected the existing 27B path");
  for (const char *option : {"--ane-ffn-share", "--ane-recovery-idle-watts", "--ane-recovery-max-power-percent"})
    for (const char *value : {"-1", "nan", "inf", "bad", ""})
      refuses({"auto", "auto", option, value}, option);
  refuses({"auto", "auto", "--ane-ffn-share", "1.1"}, "--ane-ffn-share");
  refuses({"auto", "auto", "--ane-recovery-max-power-percent", "101"}, "--ane-recovery-max-power-percent");
  refuses({"auto", "auto", "--ane-ffn-minimum-rows", "512"}, "without a share");
  refuses({"auto", "auto", "--ane-ffn-share", "0.5", "--ane-ffn-minimum-rows", "511"}, "--ane-ffn-minimum-rows");
  refuses({"auto", "auto", "--ane-ffn-share", "0.5", "--ane-ffn-minimum-rows",
           std::to_string(ops::AneFfn::kMaximumRows + 1)}, "--ane-ffn-minimum-rows");
  for (const char *value : {"0", "-1", "nan", "inf", "bad", ""})
    refuses({"auto", "auto", "--ane-power-reference", value}, "--ane-power-reference");
  refuses({"auto", "auto", "--ane-power-recovery", "on", "--ane-recovery-max-power-percent", "50"},
          "requires --ane-power-reference");
  for (const char *value : {"1", "5", "3x", ""})
    refuses({"auto", "auto", "--prompt-lookup-min-match", value}, "--prompt-lookup-min-match");
  for (const char *value : {"256", "33000", "98305", "65536x", ""})
    refuses({"auto", "auto", "--compact-draft-capacity", value}, "--compact-draft-capacity");
  refuses({"auto", "auto", "--compact-draft-ranking"}, "--compact-draft-ranking requires a file");
  refuses({"auto", "auto", "--ane-calibration", "on"}, "--ane-calibration requires again");
  for (const char *value : {"on", "off", "BF16", ""})
    refuses({"auto", "auto", "--activations", value}, "--activations requires auto, bf16 or q4h");
  for (const char *value : {"q8", "published", "16", "AUTO", "bf16", ""})
    refuses({"auto", "auto", "--weights", value}, "--weights requires original or auto");
  for (const char *requests : {"0", "65", "-1", "eight", ""})
    refuses({"auto", "auto", "--max-concurrent-requests", requests},
            "--max-concurrent-requests requires an integer in [1, 64]");
  for (const char *rows : {"budget", "every", "ALL", ""})
    refuses({"auto", "auto", "--verify-rows", rows}, "--verify-rows requires auto or all");
  // The server passes bytes, auto or off.
  for (const char *size : {"0", "2G", "OFF", ""})
    refuses({"auto", "auto", "--ple-memory", size}, "--ple-memory requires a positive byte count, auto or off");
  for (const char *value : {"AUTO", "ON", "1", ""})
    refuses({"auto", "auto", "--ple-file-cache", value}, "--ple-file-cache requires on, off or auto");
  for (const char *size : {"0", "16G", "Auto", ""})
    refuses({"auto", "auto", "--expert-memory", size},
            "--expert-memory requires a positive byte count, auto or off");
  for (const char *size : {"0", "off", "1200M", ""})
    refuses({"auto", "auto", "--sparse-kv-memory", size}, "--sparse-kv-memory requires a positive byte count or auto");
  for (const char *spill : {"never", "auto", ""})
    refuses({"auto", "auto", "--kv-spill", spill}, "--kv-spill requires always");
  refuses({"auto", "auto", "--kv-window-trim", "off"}, "unexpected argument --kv-window-trim");
  refuses({"auto", "auto", "--persistent-cache", "yes"}, "--persistent-cache requires on or off");
  refuses({"auto", "auto", "0", "--persistent-cache", "on"},
          "--persistent-cache requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  refuses({"auto", "auto", "5368709120", "--cache-dir", "/srv/cache"},
          "--cache-dir requires --persistent-cache on");
  refuses({"auto", "auto", "5368709120", "--persistent-cache", "on", "--cache-dir", ""},
          "--cache-dir requires a directory");
  refuses({"auto", "auto", "5G"},
          "MAX_CACHE_DISK_BYTES must be a nonnegative integer");
  for (const char *writes : {"200G", "-1", "1.5", ""})
    refuses({"auto", "auto", "5368709120", "--max-cache-disk-writes", writes},
            "--max-cache-disk-writes requires a nonnegative integer byte count");
  refuses({"auto", "auto", "0", "--max-cache-disk-writes", "214748364800"},
          "--max-cache-disk-writes requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  require(parse(model, {"auto", "auto", "5368709120", "--max-cache-disk-writes", "0"})
                  .maxCacheDiskWritesBytes == 0,
          "--max-cache-disk-writes 0 set a write budget");
  for (const char *spacing : {"4095", "0", "16K", "-1", ""})
    refuses({"auto", "auto", "--cache-history-spacing", spacing},
            "--cache-history-spacing requires a token count of at least 4096");
  refuses({"auto", "auto", "0", "--cache-history-spacing", "16384"},
          "--cache-history-spacing requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  require(parse(model, {"auto", "auto", "--cache-history-spacing", "4096"}).cacheHistorySpacingTokens == 4096,
          "--cache-history-spacing did not take its floor");
  refuses({"auto", "auto", "--max-memory", "32G"},
          "unexpected argument --max-memory");
  for (const char *memory : {"0", "32G", "-1"})
    refuses({"auto", memory}, "MAX_MEMORY_BYTES must be auto or a positive integer");
  // MAX_CONTEXT serves the model as it is up to its native window, and past
  // it with YaRN by the context over the native window, up to the 1,010,000
  // tokens Qwen validates.
  const std::string maximum = std::to_string(
      model::inspectModelRoot(model.path()).capabilities.maximumContextTokens);
  for (const char *context : {"0", "-1", "100K", "1M", ""})
    refuses({context, "auto"}, "MAX_CONTEXT must be auto or a positive integer");
  refuses({"1010001", "auto"}, "MAX_CONTEXT: Qwen3.8-27B serves at most 1010000 tokens of context");
  const NativeArguments native = parse(model, {maximum, "auto"});
  require(native.maxContext == 262144 && !native.model.ropeScaling.yarn() &&
              native.model.capabilities.maximumContextTokens == 262144,
          "the native window was not served as it is");
  for (const auto [context, factor] : {std::pair{262'145U, 1.000003814697265625}, {524'288U, 2.0},
                                       {1'000'000U, 3.814697265625}, {1'010'000U, 3.85284423828125}}) {
    const NativeArguments stretched = parse(model, {std::to_string(context), "auto"});
    require(stretched.maxContext == context && stretched.model.capabilities.maximumContextTokens == context &&
                stretched.model.ropeScaling == model::RopeScaling{factor, 262144},
            "MAX_CONTEXT " + std::to_string(context) + " was not served with YaRN by its ratio to the native window");
  }
  // A relaunch's context is one its first engine served: at most MAX_CONTEXT,
  // and without it at most the model holds; auto never serves it with YaRN.
  for (const std::string &context : {std::string("0"), std::string("auto"), std::string("100K"),
                                     std::to_string(std::stoull(maximum) + 1), std::string()})
    refuses({"auto", "auto", "--relaunch-context", context},
            "--relaunch-context requires an integer in [1, " + maximum + "]");
  refuses({"auto", "auto", "--relaunch-context"},
          "--relaunch-context requires an integer in [1, " + maximum + "]");
  refuses({"102400", "auto", "--relaunch-context", "102401"},
          "--relaunch-context requires an integer in [1, 102400]");
  require(parse(model, {"auto", "auto", "--relaunch-context", maximum}).relaunchContext ==
              std::stoul(maximum),
          "the model's whole context was refused a relaunch");

  const auto commandRefused = [](const std::vector<std::string> &command,
                                 std::string_view expected) {
    rejects([&] { static_cast<void>(parseCommand(command)); }, expected,
            "the engine ran a command it must refuse");
  };
  commandRefused({"serve-native", model.path().string(), "auto"},
                 "serve-native requires MODEL_DIRECTORY, MAX_CONTEXT and MAX_MEMORY_BYTES");
  commandRefused({"serve-native", (model.path() / "missing").string(), "auto", "auto"},
                 "MODEL_DIRECTORY must name an existing directory");
  const test::TemporaryDirectory empty("splash-native-arguments-empty");
  commandRefused({"serve-native", empty.path().string(), "auto", "auto"},
                 "MODEL_DIRECTORY must hold the model's target/ directory");
  std::filesystem::remove_all(model.path() / "draft");
  commandRefused({"serve-native", model.path().string(), "auto", "auto"},
                 "could not read draft config");
}

} // namespace

// A relaunch of a server started with --max-context keeps it as MAX_CONTEXT
// beside the first engine's context, so that it is planned as that engine
// was (RuntimeResources::create) and serves the model as that engine did,
// with YaRN past the native window.
void testARelaunchKeepsItsFirstEnginesMaxContext() {
  const ModelDirectory model;
  const NativeArguments relaunch = parse(model, {"1000000", "auto", "--relaunch-context", "1000000"});
  require(relaunch.maxContext == 1'000'000 && relaunch.relaunchContext == 1'000'000 &&
              relaunch.model.ropeScaling == model::RopeScaling{3.814697265625, 262144} &&
              relaunch.model.capabilities.maximumContextTokens == 1'000'000,
          "a relaunch of a --max-context past the native window lost it or its YaRN");
  const NativeArguments native = parse(model, {"102400", "auto", "--relaunch-context", "102400"});
  require(native.maxContext == 102400 && native.relaunchContext == 102400 && !native.model.ropeScaling.yarn(),
          "a relaunch of a --max-context within the native window lost it, or was served with YaRN");
}

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0] << " native_command_golden.txt MODEL_CONFIGS\n";
    return 2;
  }
  modelConfigs = argv[2];
  try {
    testTargetOnlyModelDirectory();
    testServerCommandLines(argv[1]);
    for (const char *name : {"SPLASH_ANE_POWER_RECOVERY", "SPLASH_ANE_POWER_REFERENCE",
                             "SPLASH_ANE_RECOVERY_IDLE_WATTS", "SPLASH_ANE_RECOVERY_MAX_POWER_PERCENT",
                             "SPLASH_PROMPT_LOOKUP", "SPLASH_COMPACT_DRAFT_HEAD", "SPLASH_FAST_TOPK",
                             "SPLASH_PROMPT_LOOKUP_MIN_MATCH", "SPLASH_COMPACT_DRAFT_CAPACITY"})
      setenv(name, "invalid", 1);
    testServerCommandLines(argv[1]);
    testNeuralEngine();
    testActivations();
    testVerifyRows();
    testPleFileCacheDefault();
    testStreamedMemoryAndSpill();
    testRefusals();
    testARelaunchKeepsItsFirstEnginesMaxContext();
    std::cout << "native arguments tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "native arguments tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
