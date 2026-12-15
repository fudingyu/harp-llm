# -*- coding: utf-8 -*-
"""OpenAlex 检索(走本地代理), 摘要重建 + 年份过滤。"""
import json, subprocess, sys, urllib.parse

PROXY = "http://127.0.0.1:6777"

def rebuild(inv):
    if not inv: return ""
    pos = {}
    for w, ps in inv.items():
        for p in ps: pos[p] = w
    return " ".join(pos[i] for i in sorted(pos))

def q(query, n=8, ymin=2024):
    filt = f"from_publication_date:{ymin}-01-01"
    url = ("https://api.openalex.org/works?search="
           + urllib.parse.quote_plus(query)
           + f"&per-page={n}&filter={filt}"
           + "&select=title,publication_year,cited_by_count,doi,"
             "abstract_inverted_index,primary_location")
    r = subprocess.run(["curl","-s","-m","40","-x",PROXY,url],
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    try:
        d = json.loads(r.stdout)
    except Exception:
        print("PARSE_FAIL", r.stdout[:200]); return
    for w in d.get("results", []):
        t = " ".join((w.get("title") or "?").split())
        y = w.get("publication_year"); c = w.get("cited_by_count")
        ab = rebuild(w.get("abstract_inverted_index"))[:420]
        src = (w.get("primary_location") or {}).get("source") or {}
        venue = src.get("display_name") or ""
        print(f"- [{y}] {t}  ({venue}, cites={c})\n  {w.get('doi')}\n  {ab}...\n")

if __name__ == "__main__":
    print(f"### {sys.argv[1]}")
    q(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
