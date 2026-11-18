"""Generate the matrix-only attention object without changing server policy."""

import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text()
old = (
    "compact && chunk.chunk_tokens == 32 && tileRows == 16 && layout.format == kv::Format::Int8\n"
    "                                ? 1U : attentionSplits(tiles, pages, variant.windowTokens, calibration.pagesPerSplit, tileRows);"
)
if source.count(old) != 1:
    raise SystemExit("production tail split policy changed; review matrix override")
source = source.replace(
    old,
    "compact && chunk.chunk_tokens == 32 && tileRows == 16\n"
    "                                ? matrixTailSplits() : attentionSplits(tiles, pages, variant.windowTokens, calibration.pagesPerSplit, tileRows);",
)
anchor = "namespace splash::ops {"
if source.count(anchor) != 1:
    raise SystemExit("attention namespace anchor changed")
source = source.replace(
    anchor,
    anchor
    + "\nuint32_t matrixTailSplits();\nvoid matrixRecordTailSplit(uint32_t rows, uint32_t splits);",
    1,
)
encode_anchor = "    plan.sequences_[plan.sequenceCount_++] = {chunk.chunk_tokens, chunk.committed_tokens, 0, splits};"
if source.count(encode_anchor) != 1:
    raise SystemExit("attention encode anchor changed")
source = source.replace(
    encode_anchor,
    "    if (compact && tileRows == 16) matrixRecordTailSplit(chunk.chunk_tokens, splits);\n"
    + encode_anchor,
    1,
)
Path(sys.argv[2]).write_text(source)
