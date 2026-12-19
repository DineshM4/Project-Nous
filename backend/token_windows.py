"""Offline encoder input accounting and character-preserving token windows."""

from bisect import bisect_left, bisect_right
from hashlib import sha256
from pathlib import Path

import tokenizers
from huggingface_hub import try_to_load_from_cache
from tokenizers import Tokenizer

from . import dense


TOKENIZER_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"


def minilm_tokenizer() -> Tokenizer:
    """Open just the checked tokenizer file, without importing inference or downloading."""
    path = try_to_load_from_cache(dense.MINILM["model"], "tokenizer.json", revision=dense.MINILM["revision"])
    if not isinstance(path, str):
        raise ValueError("Missing pinned MiniLM tokenizer.json. See the offline MiniLM setup.")
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("MiniLM tokenizer checksum mismatch")
    return Tokenizer.from_buffer(data)


# Boundary defaults are independent from the immutable vector contracts.
CHILD_LIMIT = {"minilm": 224, "bge-m3": 512}


def bge_tokenizer():
    """Load the same XLM-R conversion used by inference, without loading model weights."""
    from transformers import XLMRobertaTokenizer

    spec = dense.BGE
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model"):
        path = try_to_load_from_cache(spec["model"], name, revision=spec["tokenizer_revision"])
        if not isinstance(path, str) or sha256(Path(path).read_bytes()).hexdigest() != spec["files"][name]:
            raise ValueError(f"Missing or incompatible pinned BGE-M3 {name}")
    return XLMRobertaTokenizer.from_pretrained(Path(path).parent, local_files_only=True).backend_tokenizer


class TokenBudget:
    def __init__(self, tokenizer: Tokenizer, limit: int, prompt: str = "", *, profile="minilm"):
        # The saved MiniLM tokenizer pads and truncates at 128 by default.
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self.tokenizer = tokenizer
        self.profile = profile
        maximum = dense.PROFILES[profile]["max_wordpieces"]
        if type(limit) is not int or not 0 < limit <= maximum:
            raise ValueError(f"limit must be an integer from 1 to {maximum}")
        self.limit = limit
        self.prompt = prompt
        self.capacity = limit - self.count("")
        if self.capacity <= 0:
            raise ValueError(f"limit must fit content and overhead within {maximum} tokens")
        self.identity = {
            "runtime": tokenizers.__version__, "prompt": prompt,
            "tokenizer_sha256": sha256(tokenizer.to_str().encode()).hexdigest(),
        }

    @classmethod
    def minilm(cls, limit: int):
        budget = cls(minilm_tokenizer(), limit, dense.MINILM["document_prompt"])
        budget.identity.update(model=dense.MINILM["model"], revision=dense.MINILM["revision"], file_sha256=TOKENIZER_SHA256)
        return budget

    @classmethod
    def for_model(cls, profile, limit=None):
        if limit is None:
            limit = CHILD_LIMIT[profile]
        if profile == "minilm":
            return cls.minilm(limit)
        spec = dense.PROFILES[profile]
        budget = cls(bge_tokenizer(), limit, spec["document_prompt"], profile=profile)
        budget.identity.update(model=spec["model"], revision=spec["tokenizer_revision"],
                               file_sha256=spec["files"]["tokenizer.json"])
        return budget

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(self.prompt + text, add_special_tokens=True).ids)

    def content_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def windows(self, text: str, overlap: int = 0):
        """Yield half-open source intervals, retaining skipped whitespace and the last tail.

        One offset scan, then bounded re-encodings per window. A boundary is legal
        only between disjoint token offsets. Never skip a character to make progress.
        """
        if type(overlap) is not int or not 0 <= overlap < self.capacity:
            raise ValueError("overlap must be nonnegative and below the usable capacity")
        if not text:
            return
        offsets = self.tokenizer.encode(text, add_special_tokens=False).offsets
        if not offsets:
            raise ValueError("source text produced no tokens")
        positions = [0]
        cuts = [0]
        right = 0
        for i, (left, end) in enumerate(offsets):
            if not 0 <= left < end <= len(text):
                raise ValueError("invalid tokenizer offsets")
            if i and left >= right:
                positions.append(i)
                cuts.append(left)
            right = max(right, end)
        positions.append(len(offsets))
        cuts.append(len(text))

        start = 0
        covered = 0
        while start < len(cuts) - 1:
            stop = bisect_right(positions, positions[start] + self.capacity) - 1
            while stop > covered and self.count(text[cuts[start]:cuts[stop]]) > self.limit:
                stop -= 1
            if stop <= covered:
                if start == covered:
                    raise ValueError("no complete source interval fits the token limit")
                # Reduce requested overlap if it leaves no room for new source text.
                start = covered
                continue
            yield cuts[start], cuts[stop]
            if stop == len(cuts) - 1:
                return
            covered = stop
            start = max(start + 1, bisect_left(positions, positions[stop] - overlap))
