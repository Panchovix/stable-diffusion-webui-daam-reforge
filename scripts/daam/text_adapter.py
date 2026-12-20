from __future__ import annotations

import re
from typing import Any, Iterable


class _NativeText:
    """Search the actual capitalization of the prompt in the native token stream."""

    def _ranges(self, tokens):
        yield 0, len(tokens)

    def find_prompt_tokens(self, tokens, text, word, start, limit):
        if not word:
            return [], start
        # Both T5 and Qwen have case-sensitive vocabularies. Lowercasing token
        # IDs would also shift positions when the number of subwords changes.
        words = list(dict.fromkeys(m[0] for m in re.finditer(re.escape(word), text, re.IGNORECASE)))
        if not words:
            return [], start
        variants = list(dict.fromkeys(v for w in words for v in (w, " " + w)))
        queries = self._encode(variants)
        indices, count = [], 0
        for left, right in self._ranges(tokens):
            for i in range(max(left, start), right):
                for query in queries:
                    if query and i + len(query) <= right and tokens[i:i + len(query)] == query:
                        indices.extend(range(i, i + len(query)))
                        count += 1
                        if 0 < limit <= count:
                            return indices, i + len(query)
                        break
        return indices, len(tokens)


class ReforgeAnimaEngine(_NativeText):
    """The adapter consumes T5 positions, while Qwen supplies the source embeddings."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.qwen_tokenizer = tokenizer.qwen3_06b.tokenizer
        self.t5_tokenizer = tokenizer.t5xxl.tokenizer

    def _encode(self, words):
        return self.t5_tokenizer(words, truncation=False, add_special_tokens=False)["input_ids"]

    def tokenize_line(self, line):
        from types import SimpleNamespace

        # Use the same weighted token stream as AnimaTEModel.encode_token_weights.
        pairs = self.tokenizer.tokenize_with_weights(line)["t5xxl"][0]
        chunk = SimpleNamespace(t5_tokens=[p[0] for p in pairs], t5_multipliers=[p[1] for p in pairs])
        return [chunk], len(pairs)


class ReforgeMossEngine(_NativeText):
    """Use the complete Qwen chat sequence for indices, plain BPE for search terms."""

    def __init__(self, tokenizer):
        self.wrapper = tokenizer
        self.tokenizer = getattr(tokenizer, tokenizer.clip).tokenizer

    def tokenize_line(self, line):
        from types import SimpleNamespace

        pairs = self.wrapper.tokenize_with_weights(line)[self.wrapper.clip][0]
        return [SimpleNamespace(tokens=[p[0] for p in pairs], multipliers=[p[1] for p in pairs])], len(pairs)

    def tokenize(self, texts):
        return self.tokenizer(texts, add_special_tokens=False)

    def _encode(self, words):
        return self.tokenize(words)["input_ids"]

    def _ranges(self, tokens):
        # Include user content only, retaining absolute offsets into the full
        # context. A literal "user" or "assistant" in a caption remains valid.
        header, end = self._encode(["<|im_start|>user\n", "<|im_end|>"])
        i = 0
        while i < len(tokens):
            if tokens[i:i + len(header)] != header:
                i += 1
                continue
            i += len(header)
            left = i
            while i < len(tokens) and tokens[i:i + len(end)] != end:
                i += 1
            yield left, i
            i += len(end)


class TextEngineAdapter:
    """Normalize WebUI/Forge text-engine token APIs for DAAM."""

    def __init__(self, engine: Any):
        self.engine = engine
        self.is_anima = hasattr(engine, "qwen_tokenizer") and hasattr(engine, "t5_tokenizer")

    @staticmethod
    def _as_list(value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        try:
            return list(value)
        except TypeError:
            return []

    def chunk_tokens(self, chunk: Any) -> list[Any]:
        if self.is_anima:
            return self._as_list(getattr(chunk, "t5_tokens", []))
        return self._as_list(getattr(chunk, "tokens", []))

    def chunk_multipliers(self, chunk: Any) -> list[float]:
        if self.is_anima:
            return self._as_list(getattr(chunk, "t5_multipliers", []))
        return self._as_list(getattr(chunk, "multipliers", []))

    def tokenize_line(self, line: str) -> tuple[list[Any], int | None]:
        result = self.engine.tokenize_line(line)

        # A1111/ReForge engines commonly return (chunks, token_count). New Forge
        # engines such as Anima return only the chunks.
        if (
            isinstance(result, tuple)
            and len(result) == 2
            and (isinstance(result[1], int) or result[1] is None)
        ):
            return self._as_list(result[0]), result[1]

        chunks = self._as_list(result)
        token_count = sum(len(self.chunk_tokens(chunk)) for chunk in chunks)
        return chunks, token_count

    @staticmethod
    def _extract_input_ids(output: Any) -> list[Any]:
        if isinstance(output, dict):
            output = output.get("input_ids", [])
        elif hasattr(output, "input_ids"):
            output = output.input_ids

        if not isinstance(output, (list, tuple)) or len(output) == 0:
            return []

        first = output[0]
        if isinstance(first, (list, tuple)):
            return list(first)
        return list(output)

    def encode(self, text: str) -> list[Any]:
        # Anima's final diffusion cross-attention sequence is produced by the
        # T5-side LLM adapter. Qwen tokens describe its source sequence and do
        # not index the 512-token context consumed by the diffusion model.
        if self.is_anima:
            output = self.engine.t5_tokenizer(
                [text],
                truncation=False,
                add_special_tokens=False,
            )
            return self._extract_input_ids(output)

        if hasattr(self.engine, "tokenize"):
            tokenized = self.engine.tokenize([text])
            return self._extract_input_ids(tokenized)

        tokenizer = getattr(self.engine, "tokenizer", None)
        if tokenizer is None:
            return []

        if hasattr(tokenizer, "tokenize"):
            return list(tokenizer.tokenize(text))

        if callable(tokenizer):
            output = tokenizer([text], truncation=False, add_special_tokens=False)
            return self._extract_input_ids(output)

        return []

    def context_size(self, token_count: int, legacy_context_size: int) -> int:
        if self.is_anima:
            # Forge pads Anima's LLM-adapter output to 512, but leaves longer
            # prompts intact.
            return max(512, token_count)
        return legacy_context_size


def resolve_text_engine(sd_model: Any) -> Any | None:
    """Return the active text-processing engine for legacy and Forge models."""

    clip = getattr(getattr(sd_model, "forge_objects", None), "clip", None)
    tokenizer = getattr(clip, "tokenizer", None)
    if type(tokenizer).__name__ == "MOSSImageTokenizer":
        return ReforgeMossEngine(tokenizer)
    if hasattr(tokenizer, "qwen3_06b") and hasattr(tokenizer, "t5xxl"):
        return ReforgeAnimaEngine(tokenizer)

    preferred_attrs: Iterable[str] = (
        "text_processing_engine",
        "text_processing_engine_l",
        "text_processing_engine_g",
        "text_processing_engine_anima",
        "text_processing_engine_qwen",
        "text_processing_engine_gemma",
    )
    for attr in preferred_attrs:
        engine = getattr(sd_model, attr, None)
        if engine is not None:
            return engine

    # Future Forge engines follow the same naming convention. Only accept
    # objects exposing a usable tokenizer API so unrelated attributes cannot be
    # selected accidentally.
    for attr in sorted(dir(sd_model)):
        if not attr.startswith("text_processing_engine_"):
            continue
        engine = getattr(sd_model, attr, None)
        if engine is not None and (hasattr(engine, "tokenize_line") or hasattr(engine, "tokenize")):
            return engine

    cond_stage_model = getattr(sd_model, "cond_stage_model", None)
    if cond_stage_model is None:
        return None

    if hasattr(cond_stage_model, "tokenize_line") or hasattr(cond_stage_model, "tokenize"):
        return cond_stage_model

    embedders = getattr(cond_stage_model, "embedders", None)
    if isinstance(embedders, (list, tuple)) and len(embedders) > 0:
        return embedders[0]

    return None
