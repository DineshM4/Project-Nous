"""Offline encoder input accounting and character-preserving token windows."""

from bisect import bisect_left, bisect_right
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import tokenizers
from huggingface_hub import try_to_load_from_cache
from tokenizers import Tokenizer

from ingestion.errors import AssetsUnavailable

from . import dense


TOKENIZER_SHA256 = dense.MINILM["files"]["tokenizer.json"]


class ChunkProfile(NamedTuple):
    limit: int
    parent_limit: int
    overlap: int


# These select tokenizer boundaries independently of the encoder that emits vectors.
CHUNK_PROFILES = {
    "minilm": ChunkProfile(limit=224, parent_limit=768, overlap=32),
    "bge-base": ChunkProfile(limit=384, parent_limit=1152, overlap=48),
}


def tokenizer_identity(spec):
    """Pinned fields shared by bundle writers and offline readers."""
    return dict(model=spec["model"], revision=spec["tokenizer_revision"],
                file_sha256=spec["files"]["tokenizer.json"], prompt=spec["document_prompt"])


def _file_tokenizer(spec) -> Tokenizer:
    """Open just the checked tokenizer file, without importing inference or downloading."""
    path = try_to_load_from_cache(spec["model"], "tokenizer.json", revision=spec["tokenizer_revision"])
    if not isinstance(path, str):
        raise AssetsUnavailable(f"Missing pinned {spec['model']} tokenizer.json. See the offline model setup.")
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != spec["files"]["tokenizer.json"]:
        raise AssetsUnavailable(f"{spec['model']} tokenizer checksum mismatch")
    return Tokenizer.from_buffer(data)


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
    def for_model(cls, profile, limit=None):
        if profile not in CHUNK_PROFILES:
            raise ValueError("unsupported tokenizer profile")
        spec = dense.PROFILES[profile]
        if limit is None:
            limit = CHUNK_PROFILES[profile].limit
        budget = cls(_file_tokenizer(spec), limit, spec["document_prompt"], profile=profile)
        budget.identity.update(tokenizer_identity(spec))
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
            if i and right <= left:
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
