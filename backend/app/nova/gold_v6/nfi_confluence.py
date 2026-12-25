# Frozen verbatim from commit 1d31f59 (Anti-Gravity V6); only import paths rewritten. DO NOT EDIT.
"""
NFI weighted-confluence challenger (owner's request, 2026-12-07): instead of "every guard must pass", the hard
guards stay absolute and the softer ones only lower a score.

  hard (always block) : DUMP (selling a capitulation bottom), PUMP (buying a vertical spike), RETIRED (L1)
  soft (penalty)      : CHOP -25, FEE -30, COOLDOWN -20, from a score of 100
  take                : score >= 55 (standard); >= 70 is "high conviction"

It does NOT trade. It is measured forward on the meta-shadow ledger (every NFI candidate with its guards and its
outcome), next to the current all-guards system. Rule, fixed before any result: after >= MIN_EXTRA resolved
candidates that only the challenger takes, recommend promotion if those extra candidates have PF >= 1.0 and the
challenger's total PF is not below the current system's; otherwise reject. Earlier multi-year tests found
guard-blocked candidates losing (CHOP PF 0.91, COOLDOWN 0.94), so a rejection is the expected outcome.

Correction (2026-12-09): the ledger's first cycle back-filled a month of candidates whose outcomes were already
known, and the first report counted them ("PROMOTE" on 368 old candidates). That is not forward evidence. Only
candidates whose bar is at or after REGISTERED_TS (the commit that fixed this rule) count, the forward window must
span MIN_DAYS, and gold is excluded: on the same ledger gold's soft guards do protect (CHOP PF 0.68, COOLDOWN 0.35).
"""

from __future__ import annotations

from typing import Iterable

HARD = frozenset({"DUMP", "PUMP", "RETIRED"})
PENALTY = {"CHOP": 25, "FEE": 30, "COOLDOWN": 20}
TAKE_AT = 55
HIGH_AT = 70
MIN_EXTRA = 100
MIN_DAYS = 30
REGISTERED_TS = 1796637215  # 2026-12-07T09:53:35Z, commit 433ca5c: candidates before this are not evidence
EXCLUDED_SYMBOLS = frozenset({"XAUUSD"})


def counts(symbol: str, bar_ts: int) -> bool:
    """Whether a ledger row is forward evidence for the challenger."""
    return symbol not in EXCLUDED_SYMBOLS and int(bar_ts) >= REGISTERED_TS


def score(guards: Iterable[str]) -> int | None:
    """None when a hard guard fired; otherwise 100 minus the soft-guard penalties."""
    g = {x for x in guards if x}
    if g & HARD:
        return None
    return 100 - sum(PENALTY.get(x, 0) for x in g)


def takes(guards: Iterable[str]) -> bool:
    s = score(guards)
    return s is not None and s >= TAKE_AT


# Runtime switch: ON while the forward verdict on the meta-shadow ledger is PROMOTE (set by the shadow loop, so a
# later REJECT reverts NFI to the all-guards rule by itself). Off by default (tests, research, cold start).
_ACTIVE = False

_MASK_BITS = (("PUMP", 1), ("DUMP", 2), ("CHOP", 4), ("FEE", 8), ("COOLDOWN", 16))


def set_active(on: bool) -> None:
    global _ACTIVE
    _ACTIVE = bool(on)


def is_active() -> bool:
    return _ACTIVE


def guards_from_mask(mask: int) -> list[str]:
    return [name for name, bit in _MASK_BITS if int(mask) & bit]


def verdict(
    extra_n: int, extra_pf: float | None, challenger_pf: float | None, current_pf: float | None, days: float = MIN_DAYS
) -> str:
    if extra_n < MIN_EXTRA or days < MIN_DAYS:
        return "MEASURING"
    if extra_pf is not None and extra_pf >= 1.0 and (challenger_pf or 0) >= (current_pf or 0):
        return "PROMOTE"
    return "REJECT"
