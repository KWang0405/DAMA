"""Reflection module (paper v49 §3.4).

Single LLM call invoked at the start of each interval (k>=2) to
diagnose the prior joint decision against the realized outcome:

    Reflect : (M_{k-1}, Z_{k-1}, F_k) -> (rho_SA_{k-1}, rho_CA_{k-1})

Outputs are short structured diagnoses written to the shared memory
module. The diagnosis surfaces (i) whether SA's regime read matched
the realized D-region speed change, and (ii) whether CA's exclusion /
priority / negotiation rates were appropriately calibrated for the
realized cooperation rate.

The reflection LLM call is SEPARATE from SA and CA. Its output is not
consumed by Pi directly; it only writes to memory, which then feeds
back into SA/CA on the next interval.

Failure modes: timeout, malformed JSON, and ADV_MODE all collapse to
a neutral diagnosis (verdict="unknown", diagnosis="reflection
unavailable"). Either fallback degenerates the v49 framework to v43
(no memory feedback), preserving baseline behavior.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
sys.path.insert(0, str(PROJECT_ROOT))
from prompts.reflection_prompts import REFLECTION_PROMPT  # noqa: E402

MODEL = os.environ.get("REFLECTION_MODEL", os.environ.get("CA_MODEL", "gpt-4o"))

_CLIENT: OpenAI | None = None


def _client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI()
    return _CLIENT


def _neutral() -> dict:
    return {
        "rho_SA": {"verdict": "unknown", "diagnosis": "reflection unavailable",
                   "adjustment": "no change"},
        "rho_CA": {"verdict": "unknown", "diagnosis": "reflection unavailable",
                   "adjustment": "no change"},
        "fallback": True,
    }


def build_user_input(M_prev: dict, Z_prev: dict, F: dict, k: int) -> str:
    """Format a compact prompt for the reflection LLM call."""
    parts = [
        f"INTERVAL k-1 = {k-1} -> k = {k}",
        "",
        "M_{k-1} (SA's mental model that drove this interval):",
        f"  density_regime    : {M_prev.get('density_regime')}",
        f"  queue_dynamics    : {M_prev.get('queue_dynamics')}",
        f"  recommended_zeta2 : {M_prev.get('recommended_zeta2'):.2f}",
        f"  bottleneck_lanes  : {M_prev.get('bottleneck_lanes')}",
        f"  reasoning         : {M_prev.get('reasoning','')}".rstrip(),
        "",
        "Z_{k-1} (CA's schedule statistics aggregated over the interval):",
        f"  regime            : {Z_prev.get('regime')}",
        f"  excluded_frac     : {Z_prev.get('excluded_frac', 0.0):.2f}",
        f"  priority_frac     : {Z_prev.get('priority_frac', 0.0):.2f}",
        f"  negotiation_frac  : {Z_prev.get('negotiation_frac', 0.0):.2f}",
        "",
        "F_k (realized outcome over the interval):",
        f"  cooperation_rate  : {F.get('cooperation_rate', 0.0):.2f}   "
        f"(fraction of priority-set CAVs that actually lane-changed)",
        f"  dv_down_kmh       : {F.get('dv_down', 0.0):+.2f}   "
        f"(D-region weave mean speed change, this interval vs previous)",
        "",
        "Diagnose SA and CA separately. Output ONLY the JSON described in the system prompt.",
    ]
    return "\n".join(parts)


def call_reflection(M_prev: dict, Z_prev: dict, F: dict, k: int,
                    retries: int = 2, timeout: float = 6.0) -> dict:
    """Run reflection on (M_{k-1}, Z_{k-1}, F_k). Returns:
        {rho_SA: {verdict, diagnosis, adjustment},
         rho_CA: {verdict, diagnosis, adjustment},
         fallback: bool}

    On ADV_MODE or any failure, returns a neutral diagnosis. The
    neutral path makes reflection a no-op (memory still records the
    episode but the diagnoses contribute nothing on the next interval),
    which is the v43-equivalent behavior.
    """
    if os.environ.get("ADV_MODE", "").lower().strip() in (
            "a1_random", "a2_anti", "a3_max", "a4_malformed", "a5_timeout"):
        return _neutral()
    # Hallucination sweeps run API-free; reflection collapses to
    # neutral so the v49 framework degenerates to v43 behavior under
    # H1-H5 (memory accumulates the hallucinated episodes but the
    # reflection diagnoses are inert).
    if os.environ.get("HALL_MODE", "").lower().strip() in (
            "h1_under", "h2_over", "h3_mistarget", "h4_drift", "h5_stale"):
        return _neutral()

    user_input = build_user_input(M_prev, Z_prev, F, k)
    for attempt in range(retries):
        try:
            r = _client().chat.completions.create(
                model=MODEL, temperature=0, max_tokens=400,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": REFLECTION_PROMPT},
                    {"role": "user", "content": user_input},
                ],
                timeout=timeout,
            )
            result = json.loads(r.choices[0].message.content.strip())
            rho_sa = result.get("rho_SA", {}) or {}
            rho_ca = result.get("rho_CA", {}) or {}

            def _norm(rho: dict) -> dict:
                v = (rho.get("verdict") or "").strip().lower()
                if v not in ("supported", "not_supported", "partial", "unknown"):
                    v = "unknown"
                return {
                    "verdict": v,
                    "diagnosis": (rho.get("diagnosis") or "")[:240].strip(),
                    "adjustment": (rho.get("adjustment") or "")[:160].strip(),
                }

            return {"rho_SA": _norm(rho_sa), "rho_CA": _norm(rho_ca), "fallback": False}
        except Exception as e:
            print(f"    Reflection retry {attempt+1}: {type(e).__name__}", flush=True)
            if attempt < retries - 1:
                time.sleep(min(2 ** (attempt + 1), 6))
    return _neutral()
