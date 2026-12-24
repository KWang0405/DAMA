"""Shared external memory module M (paper v49 §3.5).

Records each interval's full episode tuple
    e_k = (M_k, Z_k, F_{k+1}, rho_SA_k, rho_CA_k)
after Reflection has scored the joint decision against the realized
outcome. Exposes two retrieval policies:

    Retrieve_SA(H_{k-1}) -> H̃_k^SA      # last-N most recent
    Retrieve_CA(H_{k-1}) -> H̃_k^CA      # last-N most recent + nearest-by-state

The retrieval is deliberately simple in this implementation. The paper
does not mandate a particular retrieval mechanism; what it requires is
that SA and CA receive a structured digest of past joint decisions
together with their reflection diagnoses. Last-N retrieval guarantees
locality (recent regime is most relevant for the next decision); CA
also receives a similarity-by-regime fallback that surfaces any past
episode whose regime label matches the current SA macro-state, even if
it is not in the immediate window.

Each episode is small (~1 KB serialized), so storing the entire
episode-history per run is cheap. Memory does NOT persist across
runs/seeds — each episode begins with H_0 = empty.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Episode:
    """One interval's reflected joint decision."""
    k: int
    t: float                                   # SA-tick simulation time (s)
    M: dict                                    # SA macro-state at k
    Z: dict                                    # aggregated CA schedule stats
    F: dict                                    # realized feedback at k+1
    rho_SA: dict                               # reflection diagnosis on SA
    rho_CA: dict                               # reflection diagnosis on CA

    def brief(self) -> dict:
        """Compact form for prompt injection. Keeps reasoning strings
        but drops bulky free-text intermediates."""
        return {
            "k": self.k,
            "t": round(self.t, 1),
            "M": {
                "density_regime": self.M.get("density_regime"),
                "queue_dynamics": self.M.get("queue_dynamics"),
                "recommended_zeta2": round(self.M.get("recommended_zeta2", 0.5), 2),
                "bottleneck_lanes": self.M.get("bottleneck_lanes", []),
            },
            "Z": {
                "regime": self.Z.get("regime"),
                "excluded_frac": round(self.Z.get("excluded_frac", 0.0), 2),
                "priority_frac": round(self.Z.get("priority_frac", 0.0), 2),
                "negotiation_frac": round(self.Z.get("negotiation_frac", 0.0), 2),
            },
            "F": {
                "cooperation_rate": round(self.F.get("cooperation_rate", 0.0), 2),
                "dv_down_kmh": round(self.F.get("dv_down", 0.0), 2),
            },
            "rho_SA": self.rho_SA,
            "rho_CA": self.rho_CA,
        }


@dataclass
class Memory:
    episodes: list[Episode] = field(default_factory=list)

    # ------------------------------------------------------------------ write
    def append(self, e: Episode) -> None:
        self.episodes.append(e)

    # --------------------------------------------------------------- retrieve
    def retrieve_for_sa(self, current_block_d_summary: Optional[str] = None,
                        n: int = 3) -> list[Episode]:
        """SA retrieval: last n episodes, most-recent first.

        SA needs trajectory continuity (was my last regime read borne
        out by the outcome?), so recency is the primary signal."""
        return list(reversed(self.episodes[-n:]))

    def retrieve_for_ca(self, current_zeta2: float, current_stage: str,
                        n_recent: int = 2, n_similar: int = 1) -> list[Episode]:
        """CA retrieval: last n_recent episodes + up to n_similar
        regime-matching past episodes.

        CA benefits from "what happened last time we had this same
        regime" — so we surface episodes whose stored regime label
        matches the CURRENT SA stage, in addition to the most-recent
        couple of episodes."""
        recent = list(reversed(self.episodes[-n_recent:]))
        recent_idx = set(id(e) for e in recent)

        # Map current zeta2 to expected CA regime for similarity search.
        if current_zeta2 > 0.60:
            target_regime = "up_prev"
        elif current_zeta2 < 0.40:
            target_regime = "down_rec"
        else:
            target_regime = "bal"

        similar = []
        for e in reversed(self.episodes[:-n_recent] if len(self.episodes) > n_recent else []):
            if id(e) in recent_idx:
                continue
            if e.Z.get("regime") == target_regime or e.M.get("density_regime") == current_stage:
                similar.append(e)
                if len(similar) >= n_similar:
                    break

        return recent + similar

    # ---------------------------------------------------------------- helpers
    def __len__(self) -> int:
        return len(self.episodes)

    def serialize(self) -> list[dict]:
        return [asdict(e) for e in self.episodes]


def format_memory_block(episodes: list[Episode], for_agent: str = "sa") -> str:
    """Render retrieved episodes as a Block H string for SA/CA prompts."""
    if not episodes:
        return f"--- Block H (memory: retrieved past episodes for {for_agent.upper()}) ---\n  [] (no prior reflected episodes)"
    lines = [f"--- Block H (memory: {len(episodes)} retrieved episode(s), most-recent first) ---"]
    for e in episodes:
        b = e.brief()
        lines.append(
            f"Episode k={b['k']} (t={b['t']}s):\n"
            f"  M : regime={b['M']['density_regime']}/{b['M']['queue_dynamics']}, "
            f"zeta2={b['M']['recommended_zeta2']}, bn={b['M']['bottleneck_lanes']}\n"
            f"  Z : regime={b['Z']['regime']}, |E|/N={b['Z']['excluded_frac']}, "
            f"|P|/N={b['Z']['priority_frac']}, |N|/N={b['Z']['negotiation_frac']}\n"
            f"  F : coop_rate={b['F']['cooperation_rate']}, dv_down={b['F']['dv_down_kmh']:+.1f} km/h\n"
            f"  rho_SA: {b['rho_SA'].get('verdict','?')} — {b['rho_SA'].get('diagnosis','')}\n"
            f"  rho_CA: {b['rho_CA'].get('verdict','?')} — {b['rho_CA'].get('diagnosis','')}"
        )
    return "\n".join(lines)
