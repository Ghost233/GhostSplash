"""Read GGUF metadata without mapping or decoding any weight tensors.

The supported tokenizer profiles describe algorithms; vocabulary, merge
ranks, special-token IDs and the chat template always come from the selected
GGUF.

This file is the metadata adapter, identified by the SHA-256 of its bytes:
assembly._metadata_key keys each derived metadata entry by that hash, the
tokenizers version and the size and digest of each source GGUF. After any
edit to this file, a comment included, preparing an installed GGUF model
reports that the adapter changed and derives its metadata again.
"""

from __future__ import annotations

import collections
import contextlib
import itertools
import math
import string
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from server.chat_format import FLINT

from . import models
from .models import ModelError

# The files derived_files derives from a target GGUF, by assembly path.
DERIVED_FILES = (
    "config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/chat_template.jinja",
)


class Metadata:
    """Bounded little-endian GGUF v3 metadata reader."""

    # The version, and the bound on each of the tensor and key counts, that
    # the native reader (runtime/model/GgufFile.cpp) accepts.
    VERSION = 3
    MAX_FIELDS = 16384
    MAX_BYTES = 128 * 1024 * 1024
    # The bound on one array's elements: a vocabulary or its merges.
    MAX_ITEMS = 1_000_000
    # GGML_MAX_DIMS, the highest tensor rank the native reader
    # (runtime/model/GgufFile.cpp) accepts.
    MAX_DIMENSIONS = 4
    # GGUF value types (gguf_type): a string, an array of one other type, and
    # the struct format of each scalar type.
    STRING = 8
    ARRAY = 9
    SCALAR_FORMATS = {
        0: "B",
        1: "b",
        2: "H",
        3: "h",
        4: "I",
        5: "i",
        6: "f",
        7: "?",
        10: "Q",
        11: "q",
        12: "d",
    }

    def __init__(self, source, *, tensors=False, values=True):
        """Read a local path, or a binary stream at the start of the file such
        as a Hub range reader, which its caller closes. tensors also reads
        each tensor's type, its extents (innermost first, as GGUF lists them)
        and its offset in the file's data section. values=False reads past
        each metadata value without decoding it, as the native reader reads
        a later part of a split GGUF but for its split.no: values then maps
        each key to None. raw keeps the bytes read: with tensors, the whole
        header, which the engine's model check plans the target from
        (upstream.gguf_target)."""
        self.values = {}
        self.tensors = {}
        self.extents = {}
        self.offsets = {}
        self.raw = bytearray()
        with (
            Path(source).open("rb")
            if isinstance(source, (str, Path))
            else contextlib.nullcontext(source)
        ) as self.stream:
            if self.read(4) != b"GGUF" or self.scalar("I") != self.VERSION:
                raise ModelError("unsupported GGUF header (expected little-endian v3)")
            tensor_count = self.scalar("Q")
            key_count = self.scalar("Q")
            if key_count > self.MAX_FIELDS or tensor_count > self.MAX_FIELDS:
                raise ModelError("GGUF metadata has too many fields")
            for _ in range(key_count):
                key = self.string()
                if key in self.values:
                    raise ModelError("duplicate GGUF metadata key: " + key)
                if values:
                    self.values[key] = self.value(self.scalar("I"))
                else:
                    self.values[key] = None
                    self.skip(self.scalar("I"))
            for _ in range(tensor_count if tensors else 0):
                name = self.string()
                dimensions = self.scalar("I")
                if dimensions > self.MAX_DIMENSIONS:
                    raise ModelError("invalid GGUF tensor rank: " + name)
                extents = struct.unpack(
                    f"<{dimensions}Q", self.read(dimensions * struct.calcsize("<Q"))
                )
                kind = self.scalar("I")
                offset = self.scalar("Q")  # The payload is never read here.
                if name in self.tensors:
                    raise ModelError("duplicate GGUF tensor: " + name)
                self.tensors[name] = kind
                self.extents[name] = extents
                self.offsets[name] = offset

    def read(self, size):
        if size > self.MAX_BYTES - len(self.raw):
            raise ModelError("GGUF metadata exceeds the size limit")
        data = self.stream.read(size)
        if len(data) != size:
            raise ModelError("truncated GGUF metadata")
        self.raw += data
        return data

    def scalar(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self):
        try:
            return self.read(self.scalar("Q")).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ModelError("invalid UTF-8 in GGUF metadata") from error

    def value(self, value_type):
        if value_type == self.STRING:
            return self.string()
        if value_type == self.ARRAY:
            element, count = self.array()
            return [self.value(element) for _ in range(count)]
        if value_type not in self.SCALAR_FORMATS:
            raise ModelError("unknown GGUF metadata type")
        return self.scalar(self.SCALAR_FORMATS[value_type])

    def skip(self, value_type, count=1):
        """Reads past count values of value_type as value reads them, without
        decoding them: count scalars in one read, and an array, which holds
        no arrays (array), as its elements."""
        if value_type == self.ARRAY:
            self.skip(*self.array())
        elif value_type == self.STRING:
            for _ in range(count):
                self.read(self.scalar("Q"))
        elif value_type in self.SCALAR_FORMATS:
            self.read(count * struct.calcsize("<" + self.SCALAR_FORMATS[value_type]))
        else:
            raise ModelError("unknown GGUF metadata type")

    def array(self):
        """An array's element type and count: a scalar or a string, no more
        than MAX_ITEMS of them."""
        element, count = self.scalar("I"), self.scalar("Q")
        if element not in (*self.SCALAR_FORMATS, self.STRING) or count > self.MAX_ITEMS:
            raise ModelError("unsupported or oversized GGUF metadata array")
        return element, count

    def require(self, key, kind):
        value = self.values.get(key)
        if type(value) is not kind:
            raise ModelError("missing or invalid GGUF metadata: " + key)
        return value

    def positive(self, key):
        value = self.require(key, int)
        if value <= 0:
            raise ModelError("GGUF metadata must be positive: " + key)
        return value


# The qwen35 profile extends Qwen2's letter class to include combining marks.
# Its NFC normalizer and byte-level BPE match the original Qwen tokenizer.
QWEN35_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# The qwen4 profile: Qwen3.5's vocabulary, merges and pattern, as Qwen4's
# tiktoken tokenizer splits and merges text and its tokenizer-compat
# tokenizer.json states: no normalizer, and a piece the vocabulary holds whole
# taken as that token (ignore_merges).
# The flint profile, as Flint's own tokenizer.json splits text before its
# byte-level BPE, without a normalizer: digits in runs of up to three, runs
# of Han, hiragana and katakana, then o200k's pattern.
FLINT_PATTERNS = (
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)
# The inkling2 profile, as Inkling 2's own tokenizer.json splits text before
# its byte-level BPE, without a normalizer: o200k's pattern alone, digits in
# runs of up to three.
INKLING2_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Each GGUF tokenizer profile (tokenizer.ggml.pre) Splash derives a tokenizer
# for: the patterns that split text, each isolating its matches, in order;
# whether text is NFC-normalized before them; and whether its BPE takes a
# piece its vocabulary holds whole as that token before any merge
# (ignore_merges), as o200k's does and Inkling 2's tokenizer.json states.
# llama4 is the GGUF converter's generic label of an o200k tokenizer, not a
# family's: o200k's pattern, no NFC, and each piece by its merges alone, as
# the label states; the GGUFs of Muse Glimmer the converter writes carry it
# (its release's own GGUF states inkling2), and its vocabulary holds no piece
# its merges do not make, so both labels tokenize its text alike.
TOKENIZER_PROFILES = {
    "qwen2": (
        (QWEN35_PATTERN.replace(r"[\p{L}\p{M}]", r"\p{L}").replace(r"\p{M}", ""),),
        False,
        False,
    ),
    "qwen35": ((QWEN35_PATTERN,), True, False),
    "qwen4": ((QWEN35_PATTERN,), False, True),
    "flint": (FLINT_PATTERNS, False, False),
    "inkling2": ((INKLING2_PATTERN,), False, True),
    "llama4": ((INKLING2_PATTERN,), False, False),
}
# The GGUF token types (llama_token_type) a byte-level BPE vocabulary uses:
# control tokens are special added tokens, user-defined ones added tokens
# that are not special, and unused ones fill the vocabulary to its size.
NORMAL_TOKEN = 1
CONTROL_TOKEN = 3
USER_DEFINED_TOKEN = 4
UNUSED_TOKEN = 5


def derived_files(target, vision=None):
    """DERIVED_FILES' contents, derived from a target GGUF's metadata and its
    vision projector's (local paths)."""
    metadata = Metadata(target)
    # A projector's tensor table states what its metadata does not, such as
    # Inkling's projector width (inkling_vision_config).
    config = model_config(
        metadata, None if vision is None else Metadata(vision, tensors=True)
    )
    return {"config.json": models.json_bytes(config), **tokenizer_files(metadata)}


def tokenizer_files(metadata):
    from tokenizers import (
        AddedToken,
        Regex,
        Tokenizer,
        decoders,
        normalizers,
        pre_tokenizers,
        processors,
    )
    from tokenizers import models as token_models

    profile = metadata.require("tokenizer.ggml.pre", str)
    if metadata.require("tokenizer.ggml.model", str) != "gpt2" or (
        (profile not in TOKENIZER_PROFILES and profile not in {"modern-bert", "mmbert"})
        or (profile == "llama4" and metadata.values.get("general.architecture") != "muse-glimmer")
    ):
        raise ModelError(
            "unsupported GGUF tokenizer profile; expected gpt2/"
            + " or gpt2/".join((*TOKENIZER_PROFILES, "modern-bert", "mmbert"))
        )
    patterns, nfc, ignore_merges = TOKENIZER_PROFILES.get(profile, ((), True, False))
    tokens = metadata.require("tokenizer.ggml.tokens", list)
    types = metadata.require("tokenizer.ggml.token_type", list)
    merges = metadata.require("tokenizer.ggml.merges", list)
    if (
        not tokens
        or not all(isinstance(t, str) and t for t in tokens)
        or len(set(tokens)) != len(tokens)
        or len(types) != len(tokens)
        or any(
            type(t) is not int
            or t not in (NORMAL_TOKEN, CONTROL_TOKEN, USER_DEFINED_TOKEN, UNUSED_TOKEN)
            for t in types
        )
    ):
        raise ModelError("invalid or unsupported GGUF tokenizer vocabulary")
    if profile != "mmbert":
        missing = set(pre_tokenizers.ByteLevel.alphabet()) - set(tokens)
        # ModernBERT's published vocabulary omits bytes that cannot occur in valid UTF-8.
        permitted = (
            {chr(b) for b in (0xC0, 0xC1, *range(0xF5, 0x100))}
            if profile == "modern-bert"
            else set()
        )
        if missing - permitted:
            raise ModelError("GGUF byte-level tokenizer is missing byte tokens")
    pairs = []
    for merge in merges:
        if not isinstance(merge, str) or len(parts := merge.split(" ")) != 2:
            raise ModelError("invalid GGUF BPE merge")
        pairs.append(tuple(parts))
    key = "tokenizer.ggml.add_eos_token"
    if profile not in {"modern-bert", "mmbert"} and metadata.values.get(key, False) is not False:
        raise ModelError("GGUF automatic EOS insertion is unsupported: " + key)
    # Whether a text encoded with the tokenizer's special tokens, as the
    # server encodes a raw completion's prompt, begins with the BOS.
    key = "tokenizer.ggml.add_bos_token"
    add_bos = metadata.values.get(key, False)
    if type(add_bos) is not bool:
        raise ModelError("invalid GGUF metadata: " + key)
    try:
        backend = Tokenizer(
            token_models.BPE(
                {t: i for i, t in enumerate(tokens)},
                pairs,
                ignore_merges=ignore_merges,
                **(
                    {"unk_token": "<unk>", "byte_fallback": True, "fuse_unk": True}
                    if profile == "mmbert"
                    else {}
                ),
            )
        )
    except Exception as error:
        raise ModelError("invalid GGUF BPE vocabulary or merges") from error
    if profile == "mmbert":
        backend.normalizer = normalizers.Replace(" ", "▁")
        backend.pre_tokenizer = pre_tokenizers.Metaspace(
            replacement="▁", prepend_scheme="always"
        )
        backend.decoder = decoders.Sequence(
            [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
        )
    else:
        if profile == "qwen2":
            nfc = metadata.values.get("tokenizer.ggml.normalizer.nfc", nfc)
        if nfc:
            backend.normalizer = normalizers.NFC()
        backend.pre_tokenizer = (
            pre_tokenizers.ByteLevel(add_prefix_space=False)
            if profile == "modern-bert"
            else pre_tokenizers.Sequence(
                [
                    *(
                        pre_tokenizers.Split(Regex(pattern), behavior="isolated")
                        for pattern in patterns
                    ),
                    pre_tokenizers.ByteLevel(
                        add_prefix_space=False, use_regex=False, trim_offsets=False
                    ),
                ]
            )
        )
        backend.post_processor = processors.ByteLevel(
            add_prefix_space=False, use_regex=False, trim_offsets=False
        )
        backend.decoder = decoders.ByteLevel()
    # The index of each added token, and whether it is special.
    added = {
        index: kind == CONTROL_TOKEN
        for index, kind in enumerate(types)
        if kind in (CONTROL_TOKEN, USER_DEFINED_TOKEN)
    }
    backend.add_tokens(
        [
            AddedToken(tokens[index], normalized=False, special=is_special)
            for index, is_special in added.items()
        ]
    )

    def special_text(name, *, optional=False):
        index = special_token(metadata, name, optional=optional)
        return None if index is None else tokens[index]

    if profile in {"modern-bert", "mmbert"}:
        bos = metadata.require("tokenizer.ggml.bos_token_id", int)
        eos = metadata.require("tokenizer.ggml.eos_token_id", int)
        backend.post_processor = processors.TemplateProcessing(
            single=f"{tokens[bos]} $A {tokens[eos]}",
            pair=f"{tokens[bos]} $A {tokens[eos]} $B {tokens[eos]}",
            special_tokens=[(tokens[bos], bos), (tokens[eos], eos)],
        )
    template = metadata.values.get("tokenizer.chat_template")
    if template is None and profile in {"modern-bert", "mmbert"}:
        # Serving rejects generation for these decision-only encoders.
        template = "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    if not isinstance(template, str):
        raise ModelError("missing or invalid GGUF chat template")
    if not template.strip():
        raise ModelError("GGUF chat template is empty")
    if add_bos and profile not in {"modern-bert", "mmbert"}:
        bos = special_token(metadata, "bos")
        if "bos_token" not in template:
            raise ModelError(
                "GGUF header inserts its BOS (tokenizer.ggml.add_bos_token) and "
                "its chat template does not name bos_token"
            )
        backend.post_processor = processors.TemplateProcessing(
            single="bos:0 $A:0",
            special_tokens=[{"id": "bos", "ids": [bos], "tokens": [tokens[bos]]}],
        )
    config = {
        "tokenizer_class": "TokenizersBackend",
        "model_max_length": metadata.positive(
            text_architecture(metadata) + ".context_length"
        ),
        "clean_up_tokenization_spaces": False,
        "bos_token": special_text("bos", optional=True),
        "eos_token": special_text("eos"),
        "pad_token": special_text("padding", optional=True),
        "added_tokens_decoder": {
            str(index): {
                "content": tokens[index],
                "special": is_special,
                "normalized": False,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
            }
            for index, is_special in added.items()
        },
    }
    return {
        "tokenizer/tokenizer.json": backend.to_str().encode(),
        "tokenizer/tokenizer_config.json": models.json_bytes(config),
        "tokenizer/chat_template.jinja": template.encode(),
    }


def special_token(metadata, name, *, optional=False):
    """The ID the header gives its special token `name`
    (tokenizer.ggml.<name>_token_id), a control token of its vocabulary; None
    for an optional one it does not state."""
    key = "tokenizer.ggml." + name + "_token_id"
    if optional and key not in metadata.values:
        return None
    index = metadata.require(key, int)
    types = metadata.require("tokenizer.ggml.token_type", list)
    if not 0 <= index < len(types) or types[index] != CONTROL_TOKEN:
        raise ModelError("invalid GGUF special token: " + key)
    return index


def text_architecture(metadata):
    arch = metadata.require("general.architecture", str)
    if arch != "modern-bert" and arch not in ARCHITECTURES:
        raise ModelError("unsupported GGUF model architecture: " + arch)
    return arch


def decision_config(metadata):
    arch = text_architecture(metadata)
    kind = metadata.values.get(arch + ".decision.type")
    if kind is None and any(key.startswith("pplx_decider.") for key in metadata.values):
        if (
            arch != "qwen35"
            or metadata.values.get("qwen35.attention.causal") is not False
            or metadata.values.get("pplx_decider.protocol_version") != 3
            or metadata.values.get("pplx_decider.template")
            != "joint-question-inline-readout-v1"
            or metadata.values.get("pplx_decider.marker") != "<|fim_suffix|>"
        ):
            raise ModelError("unsupported PPLX Decider protocol or attention mode")
        tokens = metadata.require("tokenizer.ggml.tokens", list)
        codes = metadata.require("pplx_decider.codes", list)
        token_ids = metadata.require("pplx_decider.token_ids", list)
        if (
            not 2 <= len(codes) <= 255
            or len(codes) != len(token_ids)
            or any(not isinstance(code, str) or not code for code in codes)
            or len(set(codes)) != len(codes)
            or any(
                type(token) is not int or not 0 <= token < len(tokens)
                for token in token_ids
            )
            or len(set(token_ids)) != len(token_ids)
            or any(tokens[token] != code for code, token in zip(codes, token_ids))
        ):
            raise ModelError("invalid PPLX answer-code mapping")
        marker = metadata.require("pplx_decider.marker", str)
        escapes = metadata.require("pplx_decider.escape_tokens", list)
        temperature = metadata.require("pplx_decider.temperature", float)
        if (
            marker not in tokens
            or not escapes
            or any(not isinstance(value, str) or not value for value in escapes)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ModelError("invalid PPLX marker, escape tokens, or temperature")
        return {
            "type": "pplx-decider-v3",
            "head_size": 256,
            "codes": codes,
            "token_ids": token_ids,
            "temperature": temperature,
            "marker": marker,
            "marker_token_id": tokens.index(marker),
            "escape_tokens": escapes,
            "max_pixels": metadata.positive("pplx_decider.max_pixels"),
        }
    if kind is None:
        return None
    if kind in {"vllm-d3", "h2o-lightning"} and arch == "qwen35":
        if (
            kind == "vllm-d3"
            and metadata.values.get(arch + ".attention.causal") is not False
        ):
            raise ModelError("D3 requires explicit noncausal attention")
        tokens = metadata.require("tokenizer.ggml.tokens", list)
        vocabulary = {token: index for index, token in enumerate(tokens)}
        if kind == "h2o-lightning":
            from tokenizers.pre_tokenizers import ByteLevel

            codes = metadata.require(arch + ".decision.labels", list)
            if not 2 <= len(codes) <= 255 or any(
                not isinstance(code, str) or not code for code in codes
            ):
                raise ModelError("invalid H2O decision labels")
            byte_level = ByteLevel(add_prefix_space=False, use_regex=False)
            token_ids = []
            for code in codes:
                pieces = byte_level.pre_tokenize_str(code)
                token = vocabulary.get(pieces[0][0]) if len(pieces) == 1 else None
                if token is None or token in token_ids:
                    raise ModelError("H2O labels must be distinct single tokens")
                token_ids.append(token)
        else:
            codes = []
            for length in (1, 2, 3):
                for letters in itertools.product(string.ascii_uppercase, repeat=length):
                    code = "".join(letters)
                    if code in vocabulary:
                        codes.append(code)
                        if len(codes) == 255:
                            break
                if len(codes) == 255:
                    break
            if len(codes) < 2:
                raise ModelError("D3 vocabulary has fewer than two answer codes")
            token_ids = [vocabulary[code] for code in codes]
        temperatures = {}
        for question in ("choice", "score", "noul"):
            value = metadata.require(arch + ".decision.temperature." + question, float)
            if not math.isfinite(value) or value <= 0:
                raise ModelError("invalid D3 decision temperature: " + question)
            temperatures[question] = value
        template = metadata.require("tokenizer.chat_template.systemone", str)
        if not template.strip():
            raise ModelError("D3 systemone template is empty")
        return {
            "type": kind,
            "head_size": 256,
            "codes": codes,
            "token_ids": token_ids,
            "temperatures": temperatures,
            "chat_template": template,
            **(
                {"causal": metadata.values.get(arch + ".attention.causal", True)}
                if kind == "h2o-lightning"
                else {}
            ),
        }
    if kind == "laya" and arch == "modern-bert":
        temperatures = {}
        for key, value in metadata.values.items():
            if key.startswith(arch + ".decision.temperature."):
                if type(value) is not float or not math.isfinite(value) or value <= 0:
                    raise ModelError("invalid encoder decision temperature")
                temperatures[key.removeprefix(arch + ".decision.temperature.")] = value
        return {
            "type": "laya",
            "head_size": 1,
            "temperatures": temperatures,
            "chat_template": metadata.require("tokenizer.chat_template.systemone", str),
            "max_head_tokens": metadata.positive(arch + ".decision.max_head_tokens"),
            "mask_token_id": metadata.require("tokenizer.ggml.mask_token_id", int),
            "sep_token_id": metadata.require("tokenizer.ggml.seperator_token_id", int),
        }
    if kind != "kev" or arch != "qwen35":
        raise ModelError("unsupported GGUF decision model: " + str(kind))
    if metadata.positive(arch + ".embedding_length_out") != 512:
        raise ModelError("Kev decision head must have 512 outputs")
    temperatures = {}
    for question in ("choice", "score", "noul"):
        value = metadata.require(arch + ".decision.temperature." + question, float)
        if not math.isfinite(value) or value <= 0:
            raise ModelError("invalid Kev decision temperature: " + question)
        temperatures[question] = value
    template = metadata.require("tokenizer.chat_template.systemone", str)
    if not template.strip():
        raise ModelError("Kev systemone template is empty")
    return {
        "type": kind,
        "head_size": 512,
        "temperatures": temperatures,
        "chat_template": template,
    }


def model_config(metadata, vision=None):
    """The configuration of the target metadata describes, in the keys and
    the shape of its family's own config.json: Qwen's, Inkling 2's and Muse
    Glimmer's text model under text_config, with its vision tower's beside it
    (and the keys its projector states beside that, projector_config), or
    Flint's flat."""
    arch = text_architecture(metadata)
    if arch == "modern-bert":
        hidden = metadata.positive(arch + ".embedding_length")
        heads = metadata.positive(arch + ".attention.head_count")
        if hidden % heads:
            raise ModelError("ModernBERT hidden width is not divisible by heads")
        return {
            "model_type": "modernbert",
            "text_config": {
                "model_type": "modernbert_text",
                "hidden_size": hidden,
                "num_attention_heads": heads,
                "num_key_value_heads": heads,
                "head_dim": hidden // heads,
                "num_hidden_layers": metadata.positive(arch + ".block_count"),
                "max_position_embeddings": metadata.positive(arch + ".context_length"),
                "vocab_size": len(metadata.require("tokenizer.ggml.tokens", list)),
            },
            "decision_config": decision_config(metadata),
        }
    architecture = ARCHITECTURES[arch]
    fields = {
        "hidden_size": "embedding_length",
        "max_position_embeddings": "context_length",
        "num_attention_heads": "attention.head_count",
        "num_key_value_heads": "attention.head_count_kv",
        "head_dim": "attention.key_length",
    }
    if architecture.moe:
        # The routed experts, which a pruned release keeps fewer of than its
        # family; the engine plans, sizes and loads them by this count.
        fields["num_experts"] = "expert_count"
    text = {name: layer_size(metadata, arch, key) for name, key in fields.items()}
    text.update(
        num_hidden_layers=loaded_layers(metadata, arch),
        model_type=architecture.model_type,
        vocab_size=len(metadata.require("tokenizer.ggml.tokens", list)),
    )
    if architecture.text_config is not None:
        text.update(architecture.text_config(metadata, arch))
    if architecture.flat:
        return text
    config = {
        "model_type": architecture.model_type.removesuffix("_text"),
        "text_config": text,
    }
    decision = decision_config(metadata)
    if decision is not None:
        if vision is not None and decision["type"] != "pplx-decider-v3":
            raise ModelError("Kev currently requires a text-only target")
        config["decision_config"] = decision
    if (
        arch == "qwen35"
        and metadata.values.get("general.name") == "StartLux-Decision-v1.1-4B-AutoThink"
    ):
        # Published letter readout calibration at HF revision 23dd4c513ef387705bb13fd8caadc2d5c863082f.
        letters = list(range(32, 58))
        tokens = metadata.require("tokenizer.ggml.tokens", list)
        if (
            text["hidden_size"] != 2560
            or text["num_hidden_layers"] != 32
            or len(tokens) < 58
            or any(
                tokens[token] != chr(65 + index) for index, token in enumerate(letters)
            )
        ):
            raise ModelError(
                "unexpected StartLux AutoThink model geometry or tokenizer"
            )
        config["systemone_config"] = {
            "type": "startlux-autothink",
            "token_ids": letters,
            "temperatures": {"choice": 0.9276, "noul": 1.0054, "score": 0.9503},
        }
    if vision is not None:
        config["vision_config"] = vision_config(vision)
        config.update(projector_config(vision))
    return config


def loaded_layers(metadata, arch):
    """The target's layer count without its MTP layers, which are never
    loaded."""
    layers = metadata.positive(arch + ".block_count")
    mtp = metadata.values.get(arch + ".nextn_predict_layers", 0)
    if type(mtp) is not int or not 0 <= mtp < layers:
        raise ModelError("invalid GGUF MTP layer count")
    return layers - mtp


def dense_layers(metadata, arch):
    """The leading layers whose FFN is dense in a MoE target whose
    architecture has such layers (leading_dense_block_count), fewer than its
    layers; none in any other."""
    if not ARCHITECTURES[arch].leading_dense:
        return 0
    key = arch + ".leading_dense_block_count"
    dense = metadata.require(key, int)
    if not 0 <= dense < loaded_layers(metadata, arch):
        raise ModelError("invalid GGUF metadata: " + key)
    return dense


def layer_pattern(metadata, arch, name):
    """A boolean per loaded layer, the header's array `name`."""
    key = f"{arch}.{name}"
    values = metadata.values.get(key)
    if (
        type(values) is not list
        or len(values) != loaded_layers(metadata, arch)
        or any(type(value) is not bool for value in values)
    ):
        raise ModelError("missing or invalid GGUF metadata: " + key)
    return values


def layer_size(metadata, arch, name, layers=None):
    """The positive size at the header's `name`, which llama.cpp states once,
    or as one value per loaded layer where an architecture's layers may
    differ (Inkling 2's head counts): the one value the layers of `layers`,
    every loaded layer by default, share."""
    key = f"{arch}.{name}"
    values = metadata.values.get(key)
    if type(values) is not list:
        return metadata.positive(key)
    count = loaded_layers(metadata, arch)
    shared = set()
    if len(values) == count:
        chosen = range(count) if layers is None else layers
        shared = {values[layer] for layer in chosen}
    if len(shared) != 1 or type(size := shared.pop()) is not int or size <= 0:
        raise ModelError("invalid GGUF metadata: " + key)
    return size


def real(metadata, key):
    """The header's float32 at key, as the shortest decimal that is the same
    float32: the value a release's config.json states, which its converter
    stored (1e-06, not 9.999999974752427e-07). A value no float32 holds, of
    a float64 key, as it is."""
    value = metadata.require(key, float)
    for digits in range(1, 10):
        shortest = float(f"{value:.{digits}g}")
        try:
            single = struct.unpack("<f", struct.pack("<f", shortest))[0]
        except OverflowError:
            # Past the largest float32: a float64 beyond its range, or a
            # shorter decimal of a float32 near it, rounded up (3.403e+38).
            continue
        if single == value:
            return shortest
    return value


# The router functions of llama_expert_gating_func_type, by its value, as a
# configuration's router_score_function names them.
EXPERT_GATING_FUNCTIONS = {1: "softmax", 2: "sigmoid"}


# The header's list of the tokens that end a turn, which it may leave out.
STOP_TOKENS_KEY = "tokenizer.ggml.eog_token_ids"


def stated_stop_tokens(metadata):
    """The tokens that end a turn as the header lists them (STOP_TOKENS_KEY);
    None where it states no list."""
    if STOP_TOKENS_KEY not in metadata.values:
        return None
    stops = metadata.values[STOP_TOKENS_KEY]
    if (
        type(stops) is not list
        or not stops
        or any(type(token) is not int for token in stops)
    ):
        raise ModelError("invalid GGUF metadata: " + STOP_TOKENS_KEY)
    return stops


def flint_stop_tokens(metadata):
    """The tokens that end a Flint turn: the header's
    tokenizer.ggml.eog_token_ids where it states them; otherwise the IDs of
    Flint's stop tokens (FLINT.stop_tokens), each a control token once in the
    vocabulary, one of them the header's EOS. unsloth/flint-GGUF states the
    list; other publishers' Flint GGUFs, of the same vocabulary, do not."""
    stops = stated_stop_tokens(metadata)
    if stops is not None:
        return stops
    tokens = metadata.require("tokenizer.ggml.tokens", list)
    types = metadata.require("tokenizer.ggml.token_type", list)
    stops = []
    for text in FLINT.stop_tokens:
        found = [index for index, token in enumerate(tokens) if token == text]
        if (
            len(found) != 1
            or len(types) != len(tokens)
            or types[found[0]] != CONTROL_TOKEN
        ):
            raise ModelError(
                f"GGUF metadata states no {STOP_TOKENS_KEY}, and its vocabulary does "
                f"not hold {text} once as a control token"
            )
        stops += found
    if metadata.require("tokenizer.ggml.eos_token_id", int) not in stops:
        raise ModelError(
            f"GGUF metadata states no {STOP_TOKENS_KEY}, and its EOS is none of "
            "Flint's stop tokens"
        )
    return stops


def flint_text_config(metadata, arch):
    """What Flint's config.json states beyond the sizes every architecture's
    does, from its header: the dense, routed and shared experts' FFN widths,
    the experts each token takes and how the router weighs them, the leading
    dense layers, the sliding window, the layers that slide
    (attention.sliding_window_pattern) and those without RoPE
    (attention.rope_pattern), and the tokens that end a turn. The engine's
    model check holds each to the family's, and the header to them."""
    gating = metadata.require(arch + ".expert_gating_func", int)
    if gating not in EXPERT_GATING_FUNCTIONS:
        raise ModelError(f"unsupported GGUF expert gating function: {gating}")
    stops = flint_stop_tokens(metadata)
    sliding = layer_pattern(metadata, arch, "attention.sliding_window_pattern")
    rotated = layer_pattern(metadata, arch, "attention.rope_pattern")
    return {
        "intermediate_size": metadata.positive(arch + ".feed_forward_length"),
        "moe_intermediate_size": metadata.positive(
            arch + ".expert_feed_forward_length"
        ),
        "shared_expert_intermediate_size": metadata.positive(
            arch + ".expert_shared_feed_forward_length"
        ),
        "num_experts_per_tok": metadata.positive(arch + ".expert_used_count"),
        "norm_topk_prob": metadata.require(arch + ".expert_weights_norm", bool),
        "router_score_function": EXPERT_GATING_FUNCTIONS[gating],
        "mlp_only_layers": list(range(dense_layers(metadata, arch))),
        "sliding_window": metadata.positive(arch + ".attention.sliding_window"),
        "layer_types": [
            "sliding_attention" if slides else "full_attention" for slides in sliding
        ],
        "no_rope_layer_indices": [
            layer for layer, rotates in enumerate(rotated) if not rotates
        ],
        "eos_token_id": stops,
    }


# The loop's keys in each of Inkling 2's GGUF layouts: its first layer, the
# layer past its last and its passes. llama.cpp's converter writes
# inkling2_loop; Unsloth's own layout (inkling2, the root files of
# unsloth/Inkling-2-Mini-GGUF) holds the same tensors of its weight layers
# but states its layer counts and arrays per layer application, the loop's
# layers once a pass, and no loop.varying (its passes are every token's).
INKLING2_LOOP_KEYS = {
    "inkling2_loop": ("loop.start", "loop.end", "loop.count"),
    "inkling2": ("loop.core_start", "loop.core_end", "num_loops"),
}


def inkling2_text_config(metadata, arch):
    """What Inkling 2's text_config states beyond the sizes every
    architecture's does, by its release's keys, from its header of either
    layout (INKLING2_LOOP_KEYS): its weight layers (num_hidden_layers, the
    applications less the loop's later passes in Unsloth's layout), its
    window (model_max_length), its vocabulary padded to the token table's
    rows (vocab_size) and its tokens (unpadded_vocab_size, the tokenizer's),
    the relative bias's width and reach, the log scaling of its full layers'
    queries, its RMS epsilon, its query, key and bias clips, the layers that
    slide (local_layer_ids, from attention.sliding_window_pattern, of each
    weight layer's first application) and their window and heads, its short
    convolutions' taps, its block mixes' layers, the logits' and its
    experts' softcaps, the experts each token takes, their width and how
    their weights scale, its loop (loop_config), and the token that ends a
    turn, which its release states beside text_config. The engine's model
    check holds each to the family's."""

    def key(name):
        return f"{arch}.{name}"

    tokens = len(metadata.require("tokenizer.ggml.tokens", list))
    unpadded = metadata.positive(key("vocab_size_unpadded"))
    if unpadded != tokens:
        raise ModelError("invalid GGUF metadata: " + key("vocab_size_unpadded"))
    padded = metadata.positive(key("vocab_size"))
    if padded < unpadded:
        raise ModelError("invalid GGUF metadata: " + key("vocab_size"))
    # Layers [core_start, core_end) run num_passes times.
    start_key, end_key, passes_key = INKLING2_LOOP_KEYS[arch]
    start = metadata.require(key(start_key), int)
    end = metadata.positive(key(end_key))
    passes = metadata.positive(key(passes_key))
    applications = loaded_layers(metadata, arch)
    # The applications past the loop's first pass, which Unsloth's layout counts.
    repeated = (passes - 1) * (end - start) if arch == "inkling2" else 0
    layers = applications - repeated
    if not 0 <= start < end <= layers:
        raise ModelError(f"invalid GGUF metadata: {key(start_key)}, {key(end_key)}")

    def application(layer):
        """A weight layer's first application in the header's arrays."""
        return layer + repeated if layer >= end else layer

    pattern = layer_pattern(metadata, arch, "attention.sliding_window_pattern")
    sliding = [layer for layer in range(layers) if pattern[application(layer)]]
    sliding_applications = [application(layer) for layer in sliding]
    return {
        "num_hidden_layers": layers,
        "model_max_length": metadata.positive(key("context_length")),
        "vocab_size": padded,
        "unpadded_vocab_size": unpadded,
        "d_rel": metadata.positive(key("attention.relative_length")),
        "rel_extent": metadata.positive(key("attention.relative_extent")),
        "log_scaling_n_floor": metadata.positive(key("attention.log_scale_floor")),
        "log_scaling_alpha": real(metadata, key("attention.log_scale_alpha")),
        "rms_norm_eps": real(metadata, key("attention.layer_norm_rms_epsilon")),
        "qk_l2_clip_threshold": real(metadata, key("attention.qk_clip")),
        "rel_l2_clip_threshold": real(metadata, key("attention.relative_clip")),
        "local_layer_ids": sliding,
        "sliding_window_size": metadata.positive(key("attention.sliding_window")),
        "swa_head_dim": metadata.positive(key("attention.key_length_swa")),
        "swa_num_attention_heads": layer_size(
            metadata, arch, "attention.head_count", sliding_applications
        ),
        "swa_num_key_value_heads": layer_size(
            metadata, arch, "attention.head_count_kv", sliding_applications
        ),
        "sconv_kernel_size": metadata.positive(key("shortconv.l_cache")),
        "n_layers_per_attn_res_block": metadata.positive(key("attn_res.block_size")),
        "final_logit_softcapping": real(metadata, key("final_logit_softcapping")),
        "n_routed_experts": metadata.positive(key("expert_count")),
        "num_experts_per_tok": metadata.positive(key("expert_used_count")),
        # Every FFN is a MoE: the release's intermediate_size is an expert's.
        "intermediate_size": metadata.positive(key("expert_feed_forward_length")),
        "mlp_gate_softcap": real(metadata, key("activation.situ_beta")),
        "mlp_up_softcap": real(metadata, key("activation.situ_linear_beta")),
        "route_scale": real(metadata, key("expert_weights_scale")),
        "loop_config": {
            "core_start": start,
            "core_end": end,
            "num_passes": passes,
            "gate_rank": metadata.positive(key("loop.gate_rank")),
            "is_varloop": arch != "inkling2"
            and metadata.require(key("loop.varying"), bool),
        },
        "eos_token_id": metadata.require("tokenizer.ggml.eos_token_id", int),
    }


def muse_glimmer_text_config(metadata, arch):
    """What Muse Glimmer's text_config states beyond the sizes every
    architecture's does, from its header: its FFN's width, its RMS epsilon,
    its sliding window and the layers that slide
    (attention.sliding_window_pattern), the logits' multiplier (logit_scale)
    and softcap, and the tokens that end a turn, which its release states in
    generation_config.json: the header's list where it states one
    (stated_stop_tokens), else its EOS and its EOT. A float is the shortest
    decimal of the header's float32 (real). The engine's model check holds
    each to the family's. Its RoPE is not stated: the header names no layer
    that rotates, which is the architecture's to say, and the engine's GGUF
    plan holds the header's bases to the layout."""
    sliding = layer_pattern(metadata, arch, "attention.sliding_window_pattern")
    stops = stated_stop_tokens(metadata)
    if stops is None:
        stops = [special_token(metadata, name) for name in ("eos", "eot")]
    return {
        "intermediate_size": metadata.positive(arch + ".feed_forward_length"),
        "rms_norm_eps": real(metadata, arch + ".attention.layer_norm_rms_epsilon"),
        "sliding_window": metadata.positive(arch + ".attention.sliding_window"),
        "layer_types": [
            "sliding_attention" if slides else "full_attention" for slides in sliding
        ],
        "output_multiplier": real(metadata, arch + ".logit_scale"),
        "final_logit_softcapping": real(metadata, arch + ".final_logit_softcapping"),
        "eos_token_id": stops,
    }


# The projector types of Qwen's and Inkling 2's towers
# (ModelFamily.projector_type); Muse Glimmer's is MUSE_GLIMMER_PROJECTOR.
QWEN_PROJECTOR = "qwen3vl_merger"
INKLING_PROJECTOR = "inkling2v"


def projector_type(vision):
    """The clip projector type of a vision GGUF: Qwen's state it as
    clip.projector_type, Inkling's as clip.vision.projector_type."""
    if vision.require("general.architecture", str) != "clip":
        raise ModelError("unsupported GGUF vision architecture")
    kind = vision.values.get("clip.projector_type")
    return kind if kind is not None else vision.values.get("clip.vision.projector_type")


def inkling_vision_config(vision):
    """Inkling 2's vision_config (inkling2_vision) as its config.json states
    it, in transformers' names, from an inkling2v projector's header: its
    sizes, its MLP's width as a ratio of its own, its patches' side and merge
    (native_patch_size, adapter_merge_size), the side of its position grid
    (image_size over the patch side), its projector's hidden width (mm.1's
    rows) and whether that has biases, and its LayerNorms' epsilon as the
    shortest decimal of the header's float32."""
    fields = {
        "num_hidden_layers": "block_count",
        "hidden_size": "embedding_length",
        "num_attention_heads": "attention.head_count",
        "text_hidden_size": "projection_dim",
        "native_patch_size": "patch_size",
        "adapter_merge_size": "spatial_merge_size",
    }
    result = {
        name: vision.positive("clip.vision." + key) for name, key in fields.items()
    }
    image_size = vision.positive("clip.vision.image_size")
    if image_size % result["native_patch_size"]:
        raise ModelError("invalid GGUF vision position grid")
    projection = vision.extents.get("mm.1.weight")
    if projection is None or len(projection) != 2:
        raise ModelError("the inkling2v projector has no mm.1.weight")
    result.update(
        model_type="inkling2_vision",
        mlp_ratio=vision.positive("clip.vision.feed_forward_length")
        / result["hidden_size"],
        posemb_grid_size=image_size // result["native_patch_size"],
        projection_hidden_dim=projection[1],
        projector_bias="mm.1.bias" in vision.tensors,
        layer_norm_eps=real(vision, "clip.vision.attention.layer_norm_epsilon"),
    )
    return result


# Muse Glimmer 1.5's projector type. Its header states its sizes; what the
# type fixes, its config states as the release's does. A muse-glimmer
# projector, of one patch embedding that sums the two frames', is the form
# the converter wrote from 2026-10-15 to 2026-12-18 for 1.0's tower and
# 1.5's alike: its header cannot tell them apart (1.0's samples its position
# table transposed and pools no video), and a 1.5 one stores its sum as F32
# values BF16 does not hold exactly. Neither loads.
MUSE_GLIMMER_PROJECTOR = "muse-glimmer-1.5"


def muse_glimmer_vision_config(vision):
    """Muse Glimmer 1.5's vision_config (muse_glimmer_vision) as its
    config.json states it, from a muse-glimmer-1.5 projector's header: its
    sizes, patch and merge; its LayerNorms' epsilon as the shortest decimal
    of the header's float32; the side of its position table, the square
    root of v.position_embd's rows, which image_size is times the patch and
    the merge; two temporal frames, its patch embedding's two tensors; and
    what its projector type fixes: the exact GELU, its windows and full
    layers (every fourth and the last), RoPE's base, the 1.5 tower's
    position sampling (use_ij_pos_encoding) and video compression."""
    fields = {
        "num_hidden_layers": "block_count",
        "hidden_size": "embedding_length",
        "num_attention_heads": "attention.head_count",
        "intermediate_size": "feed_forward_length",
        "patch_size": "patch_size",
        "merge_size": "spatial_merge_size",
    }
    result = {
        name: vision.positive("clip.vision." + key) for name, key in fields.items()
    }
    table = vision.extents.get("v.position_embd.weight")
    side = math.isqrt(table[1]) if table is not None and len(table) == 2 else 0
    if (
        not side
        or side * side != table[1]
        or vision.positive("clip.vision.image_size")
        != side * result["patch_size"] * result["merge_size"]
    ):
        raise ModelError("invalid GGUF vision position grid")
    if not {"v.patch_embd.weight", "v.patch_embd.weight.1"} <= vision.tensors.keys():
        raise ModelError(
            "the muse-glimmer-1.5 projector has no patch embedding of two frames"
        )
    # Its projector type fixes its activation, GELU; a converter that states
    # it states that (some leave the key out).
    if vision.values.get("clip.use_gelu", True) is not True:
        raise ModelError("unsupported GGUF vision architecture")
    layers = result["num_hidden_layers"]
    result.update(
        model_type="muse_glimmer_vision",
        hidden_act="gelu",
        layer_norm_eps=real(vision, "clip.vision.attention.layer_norm_epsilon"),
        pos_emb_height=side,
        pos_emb_width=side,
        max_position_embeddings=side * side,
        patch_temporal=2,
        layer_types=[
            "full_attention"
            if (layer + 1) % 4 == 0 or layer == layers - 1
            else "window_attention"
            for layer in range(layers)
        ],
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        use_ij_pos_encoding=True,
        video_compression_ratio=4,
    )
    return result


def projector_config(vision):
    """The keys a projector's model states beside its vision_config: Muse
    Glimmer 1.5's adapter, mm.0's columns and rows, and the exact GELU after
    its matrices; none for the others."""
    if projector_type(vision) != MUSE_GLIMMER_PROJECTOR:
        return {}
    adapter = vision.extents.get("mm.0.weight")
    if adapter is None or len(adapter) != 2:
        raise ModelError("the muse-glimmer-1.5 projector has no mm.0.weight")
    return {
        "out_hidden_size": adapter[0],
        "projector_hidden_size": adapter[1],
        "projector_hidden_act": "gelu",
    }


def vision_config(vision):
    kind = projector_type(vision)
    if kind == INKLING_PROJECTOR:
        return inkling_vision_config(vision)
    if kind == MUSE_GLIMMER_PROJECTOR:
        return muse_glimmer_vision_config(vision)
    if kind != QWEN_PROJECTOR or vision.require("clip.use_gelu", bool) is not True:
        raise ModelError("unsupported GGUF vision architecture")
    fields = {
        "depth": "block_count",
        "hidden_size": "embedding_length",
        "num_heads": "attention.head_count",
        "intermediate_size": "feed_forward_length",
        "out_hidden_size": "projection_dim",
        "patch_size": "patch_size",
        "spatial_merge_size": "spatial_merge_size",
    }
    result = {
        name: vision.positive("clip.vision." + key) for name, key in fields.items()
    }
    image_size = vision.positive("clip.vision.image_size")
    if image_size % result["patch_size"]:
        raise ModelError("invalid GGUF vision position grid")
    if any(vision.require("clip.vision.is_deepstack_layers", list)):
        raise ModelError("GGUF vision deepstack layers are unsupported")
    # qwen3vl_merger uses RGB patches with two temporal slices; the native loader
    # independently checks both patch tensors and every other weight shape.
    result.update(
        temporal_patch_size=2,
        in_channels=3,
        num_position_embeddings=(image_size // result["patch_size"]) ** 2,
        hidden_act="gelu_pytorch_tanh",
        deepstack_visual_indexes=[],
    )
    return result


def processor_config(vision):
    """How the projector's tower takes images: its patches (in two temporal
    slices for Qwen's and Muse Glimmer's), their merge and the
    normalization."""
    config = vision_config(vision)
    if config.get("model_type") == "inkling2_vision":
        patch, temporal = config["native_patch_size"], {}
        merge = config["adapter_merge_size"]
    elif config.get("model_type") == "muse_glimmer_vision":
        patch, merge = config["patch_size"], config["merge_size"]
        temporal = {"temporal_patch_size": config["patch_temporal"]}
    else:
        patch, merge = config["patch_size"], config["spatial_merge_size"]
        temporal = {"temporal_patch_size": config["temporal_patch_size"]}
    return {
        "patch_size": patch,
        **temporal,
        "merge_size": merge,
        "image_mean": vision.require("clip.vision.image_mean", list),
        "image_std": vision.require("clip.vision.image_std", list),
    }


# The names of GGML tensor types (ggml_type), by id, which refusals name a
# type by: names only, never which types the engine loads.
TENSOR_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    30: "BF16",
    39: "MXFP4",
    40: "NVFP4",
    42: "Q2_0",
    142: "PQ2_0",
}
QUANTIZED_TYPES = {
    "Q2_K",
    "Q3_K",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "Q8_0",
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "Q5_1",
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ3_XXS",
    "IQ3_S",
    "IQ4_NL",
    "IQ4_XS",
    "MXFP4",
    "NVFP4",
    "Q2_0",
    "PQ2_0",
}
FORMAT_TYPES = QUANTIZED_TYPES | {"BF16", "F16"}
# Splash loads quantized GGUFs: BF16 and F16 are formats for the tensors a
# quantized file keeps unquantized, and require_loadable refuses a target whose
# projections and experts are all of these types.
UNQUANTIZED_TYPES = {"BF16", "F16", "F32"}
# The token rows the embedding kernels gather: native rows of every format
# (gguf_embedding_format in runtime/metal/abi/Gguf.h).
EMBEDDING_TYPES = FORMAT_TYPES
# The tensors the native loader reads from a target, and the types it accepts
# for each (runtime/model/GgufImage.cpp): projections of a format; the tensors
# GGUFs keep unquantized, which run unrounded: small GDN vectors of F32,
# norms (and Qwen3.8-Flash-Next's PLE convolution) of F32 or the BF16 and F16
# that widen to it (floatNorm), float projections (the QSA indexer) of F32 or
# BF16, which run as stored (floatTensor), MoE routers of those or of a
# quantized type, whose native rows run as stored too (router), and
# shared-expert scalar gates of F32, BF16 or Q8_0, which preparation turns
# into the F32 values they hold (floatRows); GDN alpha and beta, each of a
# format or F32, which preparation widens to the F32 values they hold unless
# both are of one quantized type or both BF16; and Flint's attention sinks,
# as llama.cpp writes them, of F32.
F32 = {"F32"}
NORM_TYPES = {"F32", "BF16", "F16"}
FLOAT_PROJECTION_TYPES = {"F32", "BF16"}
ROUTER_TYPES = FLOAT_PROJECTION_TYPES | QUANTIZED_TYPES
FLOAT_ROW_TYPES = {"F32", "BF16", "Q8_0"}
MODEL_TENSORS = {
    "token_embd.weight": EMBEDDING_TYPES,
    "output_norm.weight": NORM_TYPES,
    "output.weight": FORMAT_TYPES,
}
LAYER_TENSORS = {
    "attn_norm.weight": NORM_TYPES,
    "post_attention_norm.weight": NORM_TYPES,
}
ATTENTION_TENSORS = {
    "attn_q.weight": FORMAT_TYPES,
    "attn_k.weight": FORMAT_TYPES,
    "attn_v.weight": FORMAT_TYPES,
    "attn_q_norm.weight": NORM_TYPES,
    "attn_k_norm.weight": NORM_TYPES,
    "attn_output.weight": FORMAT_TYPES,
}
GDN_TENSORS = {
    "attn_qkv.weight": FORMAT_TYPES,
    "attn_gate.weight": FORMAT_TYPES,
    "ssm_alpha.weight": FORMAT_TYPES | F32,
    "ssm_beta.weight": FORMAT_TYPES | F32,
    "ssm_conv1d.weight": F32,
    "ssm_a": F32,
    "ssm_dt.bias": F32,
    "ssm_norm.weight": NORM_TYPES,
    "ssm_out.weight": FORMAT_TYPES,
}
DENSE_TENSORS = {
    "ffn_gate.weight": FORMAT_TYPES,
    "ffn_up.weight": FORMAT_TYPES,
    "ffn_down.weight": FORMAT_TYPES,
}
MOE_TENSORS = {
    "ffn_gate_inp.weight": ROUTER_TYPES,
    "ffn_gate_exps.weight": FORMAT_TYPES,
    "ffn_up_exps.weight": FORMAT_TYPES,
    "ffn_down_exps.weight": FORMAT_TYPES,
    "ffn_gate_inp_shexp.weight": FLOAT_ROW_TYPES,
    "ffn_gate_shexp.weight": FORMAT_TYPES,
    "ffn_up_shexp.weight": FORMAT_TYPES,
    "ffn_down_shexp.weight": FORMAT_TYPES,
}


def fused_experts(moe_tensors):
    """A MoE layer's tensors where its gate and up experts are llama.cpp's
    fused tensor (create_tensor_gate_up_exps): each expert's gate rows, then
    its up rows."""
    return {
        name: types
        for name, types in moe_tensors.items()
        if name not in ("ffn_gate_exps.weight", "ffn_up_exps.weight")
    } | {"ffn_gate_up_exps.weight": FORMAT_TYPES}


# Qwen3.8-Flash-Next (qwen4exp): hyper-connections replace every norm, so a
# layer has none of its own and the model no output norm; its full-attention
# layers carry the QSA indexer, whose projections are float tensors; its PLE
# layer carries the n-gram embedding's projections, norms and convolution,
# and the model the embedding's table.
QWEN4_MODEL_TENSORS = {
    "token_embd.weight": EMBEDDING_TYPES,
    "per_layer_token_embd.weight": EMBEDDING_TYPES,
    "output.weight": FORMAT_TYPES,
    "output_hc_norm.weight": NORM_TYPES,
    "output_hc_down.weight": FORMAT_TYPES,
    "output_hc_up.weight": FORMAT_TYPES,
}
QWEN4_LAYER_TENSORS = {
    f"hc_{part}_{name}.weight": types
    for part in ("attn", "ffn")
    for name, types in (
        ("norm", NORM_TYPES),
        ("down", FORMAT_TYPES),
        ("up", FORMAT_TYPES),
        ("inject", FLOAT_ROW_TYPES),
    )
}
QWEN4_INDEXER_TENSORS = {
    "indexer.q_proj.weight": FLOAT_PROJECTION_TYPES,
    "indexer.k_proj.weight": FLOAT_PROJECTION_TYPES,
    "indexer.q_norm.weight": NORM_TYPES,
    "indexer.k_norm.weight": NORM_TYPES,
}
QWEN4_PLE_TENSORS = {
    "ple_key.weight": FORMAT_TYPES,
    "ple_value.weight": FORMAT_TYPES,
    "ple_norm_key.weight": NORM_TYPES,
    "ple_norm_query.weight": NORM_TYPES,
    "ple_norm_conv.weight": NORM_TYPES,
    "ple_conv1d.weight": NORM_TYPES,
}

# These row pairs can also arrive in one tensor, as in GgufImage.cpp.
FUSED_PROJECTIONS = (
    ("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight"),
    ("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight"),
    ("hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight"),
    ("hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight"),
)

# Flint (flint): every layer attention, its norm before the FFN named
# ffn_norm, each attention head's learned sink logit an F32 value, and a
# shared expert without a gate in its MoE layers.
FLINT_LAYER_TENSORS = {
    "attn_norm.weight": NORM_TYPES,
    "ffn_norm.weight": NORM_TYPES,
}
FLINT_ATTENTION_TENSORS = {"attn_sinks.weight": F32}
FLINT_MOE_TENSORS = {
    name: types
    for name, types in MOE_TENSORS.items()
    if name != "ffn_gate_inp_shexp.weight"
}


@dataclass(frozen=True)
class Architecture:
    """A GGUF text architecture Splash serves, as the native loader reads it
    (runtime/model/GgufImage.cpp planImages)."""

    # The model type of its text configuration.
    model_type: str
    # The model's tensors, and each layer's beside its mixer's and FFN's.
    model_tensors: dict
    layer_tensors: dict
    # Whether its FFN is a sparse MoE, else dense.
    moe: bool
    # A full-attention layer's tensors beside ATTENTION_TENSORS.
    attention_tensors: dict = field(default_factory=dict)
    # The tokens of a QSA block: a full-attention layer's entry of
    # attention.compress_ratios, where a GDN layer's is 0. None without QSA.
    qsa_block: int | None = None
    # The one layer its PLE n-gram embedding feeds, which ple.layers names
    # alone; it reads QWEN4_PLE_TENSORS. None without one.
    ple_layer: int | None = None
    # A MoE layer's tensors beside the layer's own.
    moe_tensors: dict = field(default_factory=lambda: MOE_TENSORS)
    # Whether its layers are Qwen3.5's hybrid of GDN and full attention, each
    # full_attention_interval-th layer full attention; otherwise each layer
    # is attention.
    hybrid: bool = True
    # Whether a MoE target's leading_dense_block_count leading layers have a
    # dense FFN (dense_layers).
    leading_dense: bool = False
    # What its configuration states beyond the sizes model_config derives,
    # given the metadata and the architecture's name; None for nothing more.
    text_config: Callable | None = None
    # Whether its configuration is flat, the text model's at its top, as
    # Flint's is; otherwise under text_config, as Qwen's, Inkling 2's and
    # Muse Glimmer's are.
    flat: bool = False


# The GGUF text architectures Splash serves, by general.architecture; the
# QSA block and PLE layer of qwen4exp are Qwen4ExpLayout's
# indexerBlockTokens and pleLayer (runtime/model/Qwen4Exp.hpp).
ARCHITECTURES = {
    "qwen35": Architecture("qwen3_5_text", MODEL_TENSORS, LAYER_TENSORS, moe=False),
    "qwen35moe": Architecture(
        "qwen3_5_moe_text", MODEL_TENSORS, LAYER_TENSORS, moe=True
    ),
    "qwen4exp": Architecture(
        "qwen4_exp_text",
        QWEN4_MODEL_TENSORS,
        QWEN4_LAYER_TENSORS,
        moe=True,
        attention_tensors=QWEN4_INDEXER_TENSORS,
        qsa_block=4,
        ple_layer=1,
    ),
    "flint": Architecture(
        "flint",
        MODEL_TENSORS,
        FLINT_LAYER_TENSORS,
        moe=True,
        attention_tensors=FLINT_ATTENTION_TENSORS,
        moe_tensors=FLINT_MOE_TENSORS,
        hybrid=False,
        leading_dense=True,
        text_config=flint_text_config,
        flat=True,
    ),
    # Both Inkling layouts validate their tensor tables in the native planner.
    "inkling2_loop": Architecture(
        "inkling2_loop_text", {}, {}, moe=True, text_config=inkling2_text_config
    ),
    "inkling2": Architecture(
        "inkling2_loop_text", {}, {}, moe=True, text_config=inkling2_text_config
    ),
    "muse-glimmer": Architecture(
        "muse_glimmer_text", {}, {}, moe=False, hybrid=False, text_config=muse_glimmer_text_config
    ),
}


def loaded_tensors(metadata):
    """Each tensor the native loader reads from the target that metadata
    describes, with the types it accepts. MTP layers are not loaded; in a
    hybrid every full_attention_interval-th layer is full attention, the
    others GDN, and otherwise every layer is attention. A MoE target's
    leading dense layers (dense_layers) read a dense FFN, and a MoE layer
    whose header lists the fused gate/up experts tensor reads it in place of
    the two. A PLE layer reads the n-gram embedding's tensors too."""
    arch = text_architecture(metadata)
    if arch == "modern-bert":
        return {
            name: types for name, (_, types) in modernbert_tensors(metadata).items()
        }
    architecture = ARCHITECTURES[arch]
    period = (
        metadata.positive(arch + ".full_attention_interval")
        if architecture.hybrid
        else 1
    )
    dense = dense_layers(metadata, arch)
    fused = fused_experts(architecture.moe_tensors)
    tensors = dict(architecture.model_tensors)
    decision = decision_config(metadata)
    if decision is not None and decision["type"] == "kev":
        tensors.pop("output.weight", None)
        tensors.update({"cls.output.weight": FORMAT_TYPES, "cls.output.bias": F32})
    if (
        arch == "qwen35"
        and metadata.values.get(arch + ".embedding_length") == 2560
        and loaded_layers(metadata, arch) == 32
        and "output.weight" not in metadata.tensors
        and (decision is None or decision["type"] == "h2o-lightning")
    ):
        tensors.pop("output.weight", None)
    for layer in range(loaded_layers(metadata, arch)):
        if (layer + 1) % period == 0:
            mixer = ATTENTION_TENSORS | architecture.attention_tensors
        else:
            mixer = GDN_TENSORS
        if not architecture.moe or layer < dense:
            ffn = DENSE_TENSORS
        elif f"blk.{layer}.ffn_gate_up_exps.weight" in metadata.tensors:
            ffn = fused
        else:
            ffn = architecture.moe_tensors
        parts = architecture.layer_tensors | mixer | ffn
        if layer == architecture.ple_layer:
            parts |= QWEN4_PLE_TENSORS
        prefix = f"blk.{layer}."
        for joined, first, second in FUSED_PROJECTIONS:
            if (
                first in parts
                and second in parts
                and prefix + joined in metadata.tensors
                and prefix + first not in metadata.tensors
                and prefix + second not in metadata.tensors
            ):
                parts[joined] = parts.pop(first) & parts.pop(second)
        tensors.update({prefix + name: types for name, types in parts.items()})
    return tensors


def require_arrays(metadata):
    """Reject a target whose metadata arrays, which scalar_metadata leaves out
    of the engine's model check, are not those the native planner requires
    at every start (Qwen4ExpGguf::arrays in runtime/model/GgufImage.cpp): with
    QSA, attention.compress_ratios, from its first entry the QSA block for
    each loaded full-attention layer and 0 for each other; with a PLE layer,
    ple.layers, that layer alone. One error names every mismatch."""
    arch = text_architecture(metadata)
    if arch == "modern-bert":
        return
    architecture = ARCHITECTURES[arch]
    mismatched = []
    if architecture.qsa_block is not None:
        period = metadata.positive(arch + ".full_attention_interval")
        ratios = [
            architecture.qsa_block if (layer + 1) % period == 0 else 0
            for layer in range(loaded_layers(metadata, arch))
        ]
        found = metadata.values.get(arch + ".attention.compress_ratios")
        if type(found) is not list or found[: len(ratios)] != ratios:
            mismatched.append("attention.compress_ratios")
    ple = architecture.ple_layer
    if ple is not None and metadata.values.get(arch + ".ple.layers") != [ple]:
        mismatched.append("ple.layers")
    if mismatched:
        raise ModelError(
            "GGUF metadata does not match the target: " + ", ".join(mismatched)
        )


def merged_split(headers):
    """One target's metadata from the headers of its split files (a split
    GGUF's parts), in split order: the first file's keys, whose split.* keys
    must describe these files, and every file's tensor types."""
    first = headers[0]
    count = first.values.get("split.count", 1)
    if type(count) is not int or count != len(headers):
        raise ModelError("the GGUF's split files do not match its split.count")
    tensors, extents = {}, {}
    for number, header in enumerate(headers):
        if len(headers) > 1 and (
            header.values.get("split.no") != number
            or header.values.get("split.count") != count
        ):
            raise ModelError(f"GGUF split file {number + 1} is out of order")
        for name, kind in header.tensors.items():
            if name in tensors:
                raise ModelError("duplicate GGUF tensor across split files: " + name)
            tensors[name] = kind
            extents[name] = header.extents[name]
    total = first.values.get("split.tensors.count", len(tensors))
    if total != len(tensors):
        raise ModelError("the GGUF's split files hold another number of tensors")
    first.tensors = tensors
    first.extents = extents
    return first


# Prism ML's input rotation of a dense target: the parameters and keys
# GgufFile::readRotation (runtime/model/GgufFile.cpp) accepts;
# gguf::planImages (runtime/model/GgufImage.cpp, requireRotation) refuses MoE
# targets and ungrouped GDN value heads and checks the names.
ROTATION_PREFIX = "prism.hadamard."
ROTATION = {
    "version": 1,
    "block_size": 1024,
    "transform": "normalized-sylvester-walsh-hadamard",
    "axis": "input-last-dimension",
    "sign_mode": "explicit",
    "gdn_v_grouped": True,
}
ROTATION_ARRAYS = {"weight_names", "inverse_weight_names", "sign_widths", "sign_values"}


def require_rotation(metadata):
    """Reject a rotated target (Prism ML's GGUFs) whose rotation the native
    loader does not run: a MoE target, other rotation parameters or a
    rotation key it does not know."""
    keys = {
        key[len(ROTATION_PREFIX) :]
        for key in metadata.values
        if key.startswith(ROTATION_PREFIX)
    }
    if not keys:
        return
    if (
        text_architecture(metadata) != "qwen35"
        or not keys <= ROTATION.keys() | ROTATION_ARRAYS
        or any(
            type(metadata.values.get(ROTATION_PREFIX + key)) is not type(value)
            or metadata.values.get(ROTATION_PREFIX + key) != value
            for key, value in ROTATION.items()
        )
    ):
        raise ModelError(
            "this GGUF's input rotation is not one Splash runs; choose another variant"
        )


def require_loadable(metadata):
    """Reject a target Splash does not load, from its header alone, so an
    unusable file is never downloaded: metadata arrays of another model
    (require_arrays), a whole-BF16, F16 or F32 model, whose projections and
    experts are all unquantized, or a file the native loader cannot read,
    missing a tensor it reads or storing one in a type it does not accept for
    that tensor."""
    require_rotation(metadata)
    if text_architecture(metadata) == "modern-bert":
        expected = modernbert_tensors(metadata)
        for name, (shape, types) in expected.items():
            if metadata.extents.get(name) != shape:
                raise ModelError("unexpected ModernBERT tensor shape: " + name)
            if TENSOR_TYPES.get(metadata.tensors.get(name)) not in types:
                raise ModelError("unsupported ModernBERT tensor type: " + name)
        return
    decision = decision_config(metadata)
    if decision is not None and decision["type"] in {
        "vllm-d3",
        "h2o-lightning",
        "pplx-decider-v3",
    }:
        expected = (
            metadata.positive("qwen35.embedding_length"),
            len(metadata.require("tokenizer.ggml.tokens", list)),
        )
        head = (
            "output.weight"
            if "output.weight" in metadata.tensors
            else "token_embd.weight"
        )
        if metadata.extents.get(head) != expected:
            raise ModelError("unexpected D3 output.weight shape")
    if decision is not None and decision["type"] == "kev":
        for name, shape in (
            ("cls.output.weight", (metadata.positive("qwen35.embedding_length"), 512)),
            ("cls.output.bias", (512,)),
        ):
            if name in metadata.tensors and metadata.extents.get(name) != shape:
                raise ModelError("unexpected Kev tensor shape: " + name)
    require_arrays(metadata)
    loaded = loaded_tensors(metadata)
    # The projections and experts are the tensors read only in a format, but
    # the token table; one missing or of a type the loader does not know is
    # listed below instead.
    weights = {
        TENSOR_TYPES.get(metadata.tensors.get(name))
        for name, types in loaded.items()
        if types == FORMAT_TYPES and name != "token_embd.weight"
    }
    if weights <= UNQUANTIZED_TYPES and not (
        decision is not None and decision["type"] == "vllm-d3"
    ):
        raise ModelError(
            "this GGUF stores every projection and expert unquantized (BF16, F16 "
            "or F32): Splash loads quantized GGUFs, not whole-BF16 or F16 models; "
            "choose a quantized variant of the repository"
        )
    unsupported = collections.Counter()
    for name, types in loaded.items():
        kind = metadata.tensors.get(name)
        found = "missing" if kind is None else TENSOR_TYPES.get(kind, f"type {kind}")
        short = name.split(".", 2)[-1] if name.startswith("blk.") else name
        if found not in types:
            unsupported[short, found] += 1
        # llama.cpp multiplies a weight's products by a .scale tensor beside
        # it; the loader folds one into NVFP4's rows only.
        stem = name.removesuffix(".weight")
        if stem != name and stem + ".scale" in metadata.tensors and found != "NVFP4":
            scale = short.removesuffix(".weight") + ".scale"
            unsupported[scale, f"beside {found}"] += 1
    if unsupported:
        listed = ", ".join(
            f"{tensor} {found} ({count} {'tensor' if count == 1 else 'tensors'})"
            for (tensor, found), count in sorted(unsupported.items())
        )
        raise ModelError(
            f"this GGUF stores tensors Splash cannot load: {listed}; choose another variant"
        )


def modernbert_tensors(metadata):
    arch = "modern-bert"
    hidden = metadata.positive(arch + ".embedding_length")
    layers = metadata.positive(arch + ".block_count")
    vocab = metadata.positive(arch + ".vocab_size")
    ffn = metadata.require(arch + ".feed_forward_length", list)
    if (hidden, layers, vocab) not in {(384, 24, 256000), (1024, 30, 50368)}:
        raise ModelError("unsupported ModernBERT decision dimensions")
    if (
        metadata.values.get(arch + ".attention.causal") is not False
        or metadata.positive(arch + ".decision.block_count") != 2
    ):
        raise ModelError(
            "ModernBERT decisions require a bidirectional encoder and two head blocks"
        )
    if len(ffn) != layers or any(type(n) is not int or n <= 0 for n in ffn):
        raise ModelError("invalid ModernBERT per-layer FFN widths")
    if decision_config(metadata) is None:
        raise ModelError("ModernBERT decision metadata is required")
    result = {}

    def add(name, shape, types):
        result[name] = (shape, types)

    for name in (
        "token_embd_norm.weight",
        "output_norm.weight",
        "cls.norm.weight",
        "cls.norm.bias",
        "cls.bias",
    ):
        add(name, (hidden,), {"F32"})
    add("token_embd.weight", (hidden, vocab), {"Q8_0"})
    add("token_types.weight", (hidden, 3), {"F32"})
    add("cls.weight", (hidden, hidden), {"Q8_0"})
    add("cls.output.weight", (hidden,), {"BF16"})
    add("cls.output.bias", (1,), {"F32"})
    for layer in range(layers):
        prefix = f"blk.{layer}."
        head = layer >= layers - 2
        for name in ("ffn_norm.weight",):
            add(prefix + name, (hidden,), {"F32"})
        if layer:
            add(prefix + "attn_norm.weight", (hidden,), {"F32"})
        add(prefix + "attn_qkv.weight", (hidden, 3 * hidden), {"Q8_0"})
        add(prefix + "attn_output.weight", (hidden, hidden), {"Q8_0"})
        add(
            prefix + "ffn_up.weight",
            (hidden, ffn[layer] * (1 if head else 2)),
            {"Q8_0"},
        )
        add(prefix + "ffn_down.weight", (ffn[layer], hidden), {"Q8_0"})
        if head:
            for name in (
                "attn_norm.bias",
                "attn_output.bias",
                "ffn_norm.bias",
                "ffn_down.bias",
            ):
                add(prefix + name, (hidden,), {"F32"})
            add(prefix + "attn_qkv.bias", (3 * hidden,), {"F32"})
            add(prefix + "ffn_up.bias", (ffn[layer],), {"F32"})
    return result
