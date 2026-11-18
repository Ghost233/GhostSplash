#include "ops/AneFfnMeasurement.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"

#include <algorithm>
#include <thread>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops::ane_ffn {
namespace {

// The shares calibration times the split at.
constexpr std::array<double, 2> kTimedShares{0.4, 0.8};
// The layers time() and chunks() spread over the model; each of their
// commands takes all but the last, which gives the last one's next weights
// to stage.
constexpr uint32_t kSampledLayers = 5;
// The runs of each command.
constexpr uint32_t kRuns = 3;

// The median of kRuns of `run`'s milliseconds, which passes over a first run
// that wires a function.
double median(const std::function<double()> &run) {
  std::array<double, kRuns> runs{};
  for (double &milliseconds : runs) milliseconds = run();
  std::ranges::nth_element(runs, runs.begin() + kRuns / 2);
  return runs[kRuns / 2];
}

} // namespace

Measurement::Measurement(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
                         const PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden,
                         std::function<bool()> interrupted)
    : backend_(backend), layers_(layers), ffn_(ffn), hidden_(hidden), interrupted_(std::move(interrupted)),
      linear_(linear) {
  if (const char *reason = AneFfn::unsupported(layers)) throw std::invalid_argument(reason);
  if (layers.size() < 2) throw std::invalid_argument("ANE FFN split timed on fewer than two layers");
  // Timing does not depend on the values, but on their being finite.
  AneFfn::fillNormalized(ffn_.normalized);
  for (const metal::MetalBuffer &buffer : hidden_)
    if (void *data = buffer.contents()) std::memset(data, 0, buffer.sizeBytes());
}

// Commands of layers in the order a prefill runs them. Each split layer
// follows the GPU alone's FFN of the same layer into the other hidden rows,
// which stands in for the mixer before it in a prefill: the ANE idles as long
// between its evaluations, and a layer that hands its inputs to the ANE after
// little GPU work can start the next command buffer late, by tens of
// milliseconds at random on the M5 Max with Qwen3.8-27B resident, which would
// time Metal's scheduling instead. `standIn`, the GPU's layer alone of those
// rows timed alike, takes away the stand-in and with it the command's
// submission. Each command takes `count` layers from the first, over which
// the jitter of the handoffs and the staging of the first layer's weights,
// which a prefill's command does once, average out, and the median of kRuns
// gives a layer's milliseconds. Each layer timed stages the next one's
// weights.
double Measurement::layer(std::span<const SwiGluProjections> layers, uint32_t count, uint32_t rows, AneFfn *split,
                          double standIn) {
  if (!count || count >= layers.size()) throw std::invalid_argument("ANE FFN layers timed without one to stage");
  const auto command = [&] {
    metal::CommandGraph graph;
    if (split && !split->begin()) throw std::runtime_error("ANE FFN split stopped (" + split->reason() + ")");
    for (uint32_t index = 0; index < count; ++index) {
      if (split) {
        linear_.addSwiGlu(graph, layers[index], ffn_, hidden_[0], hidden_[1], rows);
        split->add(graph, index, ffn_, hidden_[1], hidden_[0], rows);
      } else {
        linear_.addSwiGlu(graph, layers[index], ffn_, hidden_[1], hidden_[0], rows);
      }
    }
    const auto start = AwakeClock::now();
    if (split) {
      static_cast<void>(split->commit(graph, {}).wait());
      if (!split->completed())
        throw std::runtime_error("ANE FFN split of " + std::to_string(rows) + " rows failed (" + split->reason() +
                                 ")");
    } else {
      static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
    }
    return millisecondsSince(start) / count;
  };
  return usable(median(command) - standIn);
}

// Commands of all but the last of `layers` and of the first alone, of the
// split's GPU part of full chunks, the median of kRuns each: their
// difference cancels each command's fixed costs, its submission and the
// staging of its first layer's weights, which a prefill's command does once
// for all its layers: about 1 ms a command on an M5 Max, against a GPU part
// of 5-12 ms a layer.
double Measurement::gpuPart(std::span<const SwiGluProjections> layers, AneFfn &split) {
  const auto command = [&](uint32_t count) {
    return median([&] {
      metal::CommandGraph graph;
      if (!split.begin()) throw std::runtime_error("ANE FFN split stopped (" + split.reason() + ")");
      for (uint32_t index = 0; index < count; ++index)
        split.encode(graph, index, ffn_, hidden_[index & 1], hidden_[(index & 1) ^ 1], AneFfn::kMaximumRows,
                     AneFfn::Parts::Gpu);
      const auto start = AwakeClock::now();
      static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
      return millisecondsSince(start);
    });
  };
  const auto count = static_cast<uint32_t>(layers.size() - 1);
  return usable((command(count) - command(1)) / (count - 1));
}

std::vector<SwiGluProjections> Measurement::sampled() const {
  // A model of fewer layers times some twice.
  std::vector<SwiGluProjections> layers;
  for (uint32_t index = 0; index < kSampledLayers; ++index)
    layers.push_back(layers_[index * (layers_.size() - 1) / (kSampledLayers - 1)]);
  return layers;
}

Timings Measurement::time() {
  const uint32_t units = AneFfn::units(layers_);
  Timings timings;
  timings.gpuAlone = layer(sampled(), kSampledLayers - 1, AneFfn::kMaximumRows);
  timings.low = time(nearestUnits(kTimedShares[0], units), timings.gpuAlone);
  timings.high = time(nearestUnits(kTimedShares[1], units), timings.gpuAlone);
  return timings;
}

// Manual recovery measures the live split on the model’s first layers.
constexpr uint32_t kRecoveryCommandRows = 2 * AneFfn::kMaximumRows;

std::array<ChunkTimings::Gpu, 2> Measurement::gpuBaseline() {
  const auto gpu = [&](uint32_t rows) {
    const uint32_t count = static_cast<uint32_t>(std::clamp<size_t>(kRecoveryCommandRows / rows, 1, layers_.size() - 1));
    return ChunkTimings::Gpu{rows, layer(layers_, count, rows)};
  };
  return {gpu(AneFfn::kMinimumRows), gpu(AneFfn::kMaximumRows)};
}

double Measurement::probe(AneFfn &split, double gpuAlone) {
  const uint32_t count = static_cast<uint32_t>(std::clamp<size_t>(kRecoveryCommandRows / AneFfn::kMaximumRows, 1, layers_.size() - 1));
  return layer(layers_, count, AneFfn::kMaximumRows, &split, gpuAlone);
}

ane::PowerReference Measurement::powerReference(AneFfn &split) {
  const auto seconds = [] { return std::chrono::duration<double>(AwakeClock::now().time_since_epoch()).count(); };
  ane::PowerMonitor monitor;
  monitor.active(true);
  // Allow the counter's first unknown sample and two one-second background intervals.
  const auto warm = AwakeClock::now() + std::chrono::milliseconds(2200);
  while (AwakeClock::now() < warm) {
    if (interrupted_ && interrupted_()) throw ane::Interrupted("ANE power-reference startup interrupted");
    std::this_thread::sleep_until(std::min(warm, AwakeClock::now() + std::chrono::milliseconds(100)));
  }
  double background = -1;
  for (const auto &s : monitor.samples())
    if (s.watts) background = std::max(background, *s.watts);
  if (background < 0 || background > 0.05) {
    ane::PowerReference unavailable;
    unavailable.source = "auto_ffn";
    unavailable.reason = background < 0 ? monitor.reason() : "background ANE load was not quiet";
    if (background >= 0) unavailable.backgroundWatts = background;
    return unavailable;
  }
  const double begin = seconds();
  const uint32_t count = static_cast<uint32_t>(std::min<size_t>(8, layers_.size()));
  while (seconds() - begin < 5.0) {
    if (interrupted_ && interrupted_()) throw ane::Interrupted("ANE power-reference startup interrupted");
    if (!split.begin()) throw std::runtime_error("ANE power-reference split stopped");
    std::memset(hidden_[0].contents(), 0, hidden_[0].sizeBytes());
    metal::CommandGraph graph;
    for (uint32_t i = 0; i < count; ++i)
      split.add(graph, i, ffn_, hidden_[i & 1], hidden_[(i & 1) ^ 1], AneFfn::kMaximumRows);
    static_cast<void>(split.commit(graph, {}).wait());
    if (!split.completed()) throw std::runtime_error("ANE power-reference work failed: " + split.reason());
  }
  const auto observations = monitor.samples();
  const double end = seconds();
  for (const auto &sample : observations)
    if (sample.watts && sample.measuredAtSeconds >= begin)
      logLine("Neural Engine loaded-power sample: ", *sample.watts, " W over ", sample.intervalSeconds,
              " s; full load interval=", sample.measuredAtSeconds - sample.intervalSeconds >= begin && sample.measuredAtSeconds <= end);
  auto report = ane::summarizePowerReference(observations, begin, end, background);
  report.share = split.share(); report.rows = AneFfn::kMaximumRows;
  return report;
}

Timing Measurement::time(uint32_t aneUnits, double gpuAlone) {
  const std::vector<SwiGluProjections> layers = sampled();
  constexpr uint32_t kRows = AneFfn::kMaximumRows;
  AneFfn split(backend_, linear_, layers, aneUnits, interrupted_, std::array{kRows});
  return Timing{static_cast<double>(aneUnits) / AneFfn::units(layers_), gpuPart(layers, split),
                layer(layers, kSampledLayers - 1, kRows, &split, gpuAlone)};
}

// On the layers time() timed, as many to a command, so that the splits
// calibration compares (slowerNowhere) are timed where it fitted them. Six
// calibrations of Qwen3.8-27B MLX 4-bit on an M5 Max timed each function's
// split layer within a range of 6.1% of its mean (3.2% the median function)
// this way, against 10.9% (3.6%) over the model's first layers at about
// 4,096 rows of layers to a command, and chose the same 7 units from about
// the same least rows (842 the median against 833).
ChunkTimings Measurement::chunks(uint32_t aneUnits) {
  const std::vector<SwiGluProjections> layers = sampled();
  AneFfn split(backend_, linear_, layers, aneUnits, interrupted_);
  std::vector<uint32_t> rows;
  for (const AneFfn::Evaluation &evaluation : split.evaluations_) rows.push_back(evaluation.rows);
  constexpr uint32_t kCount = kSampledLayers - 1;
  const auto gpu = [&](uint32_t chunk) { return ChunkTimings::Gpu{chunk, layer(layers, kCount, chunk)}; };
  ChunkTimings timings{{gpu(rows.front()), gpu(rows.back())}, {}};
  const auto &[low, high] = timings.gpu;
  const double slope = (high.milliseconds - low.milliseconds) / (high.rows - low.rows);
  for (size_t function = rows.size(); function-- > 0;)
    timings.functions.push_back({function ? rows[function - 1] + 1 : rows.front(), rows[function],
                                 layer(layers, kCount, rows[function], &split,
                                       low.milliseconds + slope * (rows[function] - low.rows))});
  return timings;
}

} // namespace splash::ops::ane_ffn
