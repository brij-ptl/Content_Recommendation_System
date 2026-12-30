"""Awards summary analyzer distinguishing wins from nominations."""

from __future__ import annotations

from typing import Any, Dict, List


def summarize_awards(awards: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Produce a clear, non-misleading awards summary (wins != nominations)."""
    wins = [a for a in awards if a.get("outcome") == "Won"]
    nominations = [a for a in awards if a.get("outcome") == "Nominated"]
    shortlisted = [a for a in awards if a.get("outcome") == "Shortlisted"]
    honorary = [a for a in awards if a.get("outcome") == "Honorary"]

    if not awards:
        message = "No verified award information available."
    else:
        parts: List[str] = []
        if wins:
            parts.append(f"{len(wins)} won")
        if nominations:
            parts.append(f"{len(nominations)} nominated")
        if shortlisted:
            parts.append(f"{len(shortlisted)} shortlisted")
        if honorary:
            parts.append(f"{len(honorary)} honorary")
        message = "Verified awards: " + ", ".join(parts) + "."

    return {
        "has_verified_awards": bool(awards),
        "total_records": len(awards),
        "wins_count": len(wins),
        "nominations_count": len(nominations),
        "shortlisted_count": len(shortlisted),
        "honorary_count": len(honorary),
        "wins": wins,
        "nominations": nominations,
        "other": shortlisted + honorary,
        "message": message,
    }
