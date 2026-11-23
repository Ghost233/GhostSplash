#include "model/DFlashDraft.hpp"
#include "metal/abi/Sampling.h"
#include "ops/KernelCalibration.hpp"
#include "ops/Linear.hpp"
#include "ops/PagedAttention.hpp"

#include <iostream>
#include <stdexcept>

#ifndef TEST_EXPECTED_DRAFT_BLOCK
#error "the test must state its expected block independently of the ABI"
#endif
static_assert(SPLASH_DRAFT_QUERY_ROWS == TEST_EXPECTED_DRAFT_BLOCK,
              "host/shader draft rows do not match the requested build variant");

int main() {
  try {
    using splash::model::DFlashDraftLayout;
    using splash::model::DraftKind;
    using splash::model::ExecutionLimits;
    const auto require = [](bool condition, const char *message) {
      if (!condition) throw std::runtime_error(message);
    };
    constexpr uint32_t block = TEST_EXPECTED_DRAFT_BLOCK;
    require(ExecutionLimits::draftQueryRows == block && ExecutionLimits::targetVerifyRows == SPLASH_TARGET_VERIFY_ROWS && block <= ExecutionLimits::targetVerifyRows,
            "model and Metal row contracts disagree");
    require(ExecutionLimits::draftProposalTokens == block - 1 &&
            SPLASH_DRAFT_PROPOSAL_TOKENS == block - 1,
            "the number of proposals is not block minus the anchor");
    require(ExecutionLimits::maximumStepTokens == SPLASH_TARGET_VERIFY_ROWS + 1,
            "terminal token allowance is missing from the output bound");
    DFlashDraftLayout none, standard, dflash2;
    standard.layers = dflash2.layers = 6;
    standard.kind = DraftKind::Standard;
    require(none.queryRows() == 0 && none.proposalTokens() == 0 && none.supportsExecutionBlock(),
            "target-only execution reports a speculative proposal");
    require(standard.queryRows() == block && standard.proposalTokens() == block - 1 &&
            standard.supportsExecutionBlock(), "standard DFlash refuses its compiled block");
    require(dflash2.supportsExecutionBlock() == (block == 8),
            "DFlash2 was silently matched to a non-eight-row executable");
    constexpr uint32_t verify = SPLASH_TARGET_VERIFY_ROWS;
    static_assert(SPLASH_SAMPLING_UNIFORMS == verify * (1 + SPLASH_TREE_CHILDREN));
    splash::DeviceCapabilities device;
    device.appleGpuFamily = 10;
    device.gpuCoreCount = 20;
    splash::ops::Linear linear(device, splash::ops::Int8Activations::Off, splash::ops::StepKind::Prefill);
    for (const uint32_t lanes : {1u, 2u, 4u}) {
      const uint32_t draftRows = lanes * block, stepRows = lanes * verify;
      splash::ops::requireStepRows({lanes, stepRows, verify});
      require(stepRows <= splash::ops::kMaximumDecodeTileRows,
              "decode step exceeds its projection tiles");
      const auto checkStorage = [&](uint32_t rows, splash::ops::ProjectionShape shape) {
        const uint32_t storage = linear.storageRows(rows, shape);
        require(storage >= rows && storage <= splash::ops::kMaximumDecodeTileRows,
                "4B projection padding is outside the decode arena");
      };
      // Context projections read packed target rows. The draft's layer
      // projections still read one query block per lane.
      checkStorage(stepRows, {2560, 20480});
      checkStorage(stepRows, {2048, 2560});
      for (const splash::ops::ProjectionShape shape : {
          splash::ops::ProjectionShape{6144, 2560}, {2560, 4096}, {9216, 2560}, {2560, 9216}})
        checkStorage(draftRows, shape);
      const auto plan = linear.plan({{2560, 2560}, stepRows, splash::ops::LinearEpilogue::None});
      require(plan.storageRows() >= stepRows && plan.storageRows() <= splash::ops::kMaximumDecodeTileRows,
              "4B target projection does not hold the step rows");
    }
    for (const auto format : {splash::kv::Format::Int8, splash::kv::Format::BFloat16,
                             splash::kv::Format::Int4Hadamard, splash::kv::Format::Q4_0Hadamard,
                             splash::kv::Format::Q4_0Unrotated}) {
      const splash::kv::Layout layout{1, 4, 256, format};
      require(splash::ops::PagedAttention::compiles(16, layout, true, 32),
              "4B GQA4 attention was incorrectly excluded");
    }
    std::cout << "draft-block-contract: PASS block=" << block << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft-block-contract: FAIL: " << error.what() << '\n';
    return 1;
  }
}
