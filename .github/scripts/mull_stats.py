"""Robust Mull stats loader used by build.yml (mull-linux job).

Why this exists: the old parser read qa/mull/<T>/<T>.json and looked for a top-level
"mutants" list. mull-runner's Elements report follows the mutation-testing-elements
schema ({"files": {<path>: {"mutants": [...]}}}) and the file name/location is not
guaranteed, so the summary always showed "-" / n/a / 0.

load_stats(T) returns (total, killed, survived, mutants) or None if nothing is found.
  1) any *.json under qa/mull/<T>/ (recursive), both schemas supported
  2) fallback: IDE reporter text in qa/mull/<T>.log
     ("Survived mutants (S/N):", "Killed mutants (K/N):")
"""
import glob
import json
import os
import re

KILLED = {"Killed", "Timeout"}            # Mull counts timeouts as killed
SURVIVED = {"Survived", "NoCoverage", "NotCovered"}


def _from_json(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    raw = []
    if isinstance(data, dict):
        if isinstance(data.get("mutants"), list):
            raw += [(None, m) for m in data["mutants"]]
        if isinstance(data.get("files"), dict):
            for fname, fd in data["files"].items():
                for m in (fd or {}).get("mutants", []):
                    raw.append((fname, m))
    out = []
    for fname, m in raw:
        loc = m.get("location") or {}
        start = loc.get("start", loc) if isinstance(loc, dict) else {}
        out.append({
            "status": m.get("status"),
            "mutatorName": m.get("mutatorName") or m.get("type") or "?",
            "location": {
                "file": fname or loc.get("file", "?"),
                "line": start.get("line", "?"),
                "column": start.get("column", "?"),
            },
        })
    return out


def _from_log(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        txt = f.read()
    s = re.search(r"Survived mutants \((\d+)/(\d+)\)", txt)
    k = re.search(r"Killed mutants \((\d+)/(\d+)\)", txt)
    if not s and not k:
        if re.search(r"No mutants found", txt, re.I):
            return (0, 0, 0, [])
        return None
    total = int((s or k).group(2))
    survived = int(s.group(1)) if s else 0
    killed = int(k.group(1)) if k else total - survived
    return (total, killed, survived, [])


def load_stats(T, root="qa/mull"):
    for p in sorted(glob.glob(os.path.join(root, T, "**", "*.json"), recursive=True)):
        try:
            mutants = _from_json(p)
        except Exception:
            continue
        if mutants:
            killed = sum(1 for m in mutants if m["status"] in KILLED)
            survived = sum(1 for m in mutants if m["status"] in SURVIVED)
            return (len(mutants), killed, survived, mutants)
    return _from_log(os.path.join(root, f"{T}.log"))
