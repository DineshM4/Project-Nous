"""Legacy Phase 7B entry point. The original implementation is archived in Git.

Phase 7 eval.pilot and eval.check_papers are also legacy. Their exact source
bytes are pinned by Benchmark 2C. See 5bc0b48 for the reviewed Phase 7 source.
"""

NOTICE = (
    "Legacy Phase 7B comparison requires the retired BGE-M3 encoder. "
    "Use saved summaries in Lab. For historical source see revision "
    "927c58ba8f2a4d8d35611dc192aa87e251439ec2."
)

if __name__ == "__main__":
    raise SystemExit(NOTICE)

# Frozen V2 runners import CHUNKS at module load. Never supply replacement profiles.
raise ImportError(NOTICE + " For V2 use the private four-encoder archive at 27f0a2c8.")
