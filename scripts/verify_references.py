
from __future__ import annotations

import difflib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from beyondalgo.config import PROJECT_ROOT

UA = {"User-Agent": "BeyondAlgo-reference-check/1.0 (research reproducibility script)"}


def parse_bib(text: str) -> list[dict]:
    entries = []
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        fields = dict(re.findall(r"(\w+)\s*=\s*\{(.*?)\},?\s*\n", m.group(3) + "\n", re.S))
        entries.append({"type": m.group(1), "key": m.group(2).strip(), **{k.lower(): v for k, v in fields.items()}})
    return entries


def norm(s: str) -> str:
    s = re.sub(r"\\[a-zA-Z]+|[{}\\'\"`~^]", "", s)
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split().__str__()


def get(url: str, retries: int = 5) -> dict:
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or k == retries - 1:
                raise
            time.sleep(2 ** (k + 1))
    raise RuntimeError("unreachable")


def check(e: dict) -> dict:
    title = e.get("title", "")
    res = {"key": e["key"], "title": title, "year": e.get("year")}
    try:
        if "doi" in e:
            msg = get("https://api.crossref.org/works/" + urllib.parse.quote(e["doi"]))["message"]
            found = (msg.get("title") or [""])[0]
            if msg.get("subtitle"):
                found = f"{found}: {msg['subtitle'][0]}"
            yr = (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]
            res.update(method="doi", found_title=found, found_year=yr,
                       title_similarity=round(difflib.SequenceMatcher(None, norm(title), norm(found)).ratio(), 3))
        else:
            q = urllib.parse.quote(re.sub(r"[{}\\]", "", title))
            hits = get(f"https://api.openalex.org/works?search={q}&per-page=5")["results"]

            def sim(h):
                return difflib.SequenceMatcher(None, norm(title), norm(h.get("title") or "")).ratio()

            best = max(hits, key=sim, default=None)
            if best:
                res.update(method="openalex_title", found_title=best.get("title"), found_year=best.get("publication_year"),
                           found_venue=((best.get("primary_location") or {}).get("source") or {}).get("display_name"),
                           title_similarity=round(sim(best), 3))
            else:
                res.update(method="openalex_title", found_title=None, title_similarity=0.0)
    except Exception as exc: 
        res.update(method="error", error=str(exc), title_similarity=0.0)
    res["verified"] = res.get("title_similarity", 0) >= 0.85
    return res


def main() -> None:
    import sys
    paper = PROJECT_ROOT / (sys.argv[1] if len(sys.argv) > 1 else "paper")
    bib = parse_bib((paper / "references.bib").read_text(encoding="utf-8"))
    out = []
    for e in bib:
        out.append(check(e))
        time.sleep(1.0)
        r = out[-1]
        print(f"{'OK ' if r['verified'] else '?? '} {r['key']:28s} {r.get('method'):12s} sim={r.get('title_similarity')} "
              f"found={str(r.get('found_title'))[:70]!r} year={r.get('found_year')}")
    Path(paper / "reference_verification.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
