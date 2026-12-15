# -*- coding: utf-8 -*-
"""arXiv 检索(走本地代理 curl), 紧凑输出: 日期/标题/id/摘要前 220 字。"""
import sys, re, subprocess, urllib.parse, time

PROXY = "http://127.0.0.1:6777"

def q(query, n=8, sort="relevance"):
    url = ("https://export.arxiv.org/api/query?search_query="
           + urllib.parse.quote_plus(query, safe="")
           + f"&start=0&max_results={n}&sortBy={sort}")
    raw = ""
    for attempt in range(3):
        time.sleep(14)
        r = subprocess.run(["curl", "-s", "-m", "40", "-x", PROXY, url],
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        raw = r.stdout
        if "<entry>" in raw or "opensearch:totalResults" in raw:
            break
    
    out = []
    for m in re.finditer(r"<entry>(.*?)</entry>", raw, re.S):
        e = m.group(1)
        t = re.search(r"<title>(.*?)</title>", e, re.S).group(1)
        d = re.search(r"<published>(.*?)</published>", e).group(1)[:10]
        i = re.search(r"<id>(.*?)</id>", e).group(1)
        s = re.search(r"<summary>(.*?)</summary>", e, re.S).group(1)
        t = " ".join(t.split()); s = " ".join(s.split())[:220]
        out.append(f"- [{d}] {t}\n  {i.rsplit('/',1)[-1]}\n  {s}...")
    if not out:
        out = [f"(no results; head={raw[:120]!r})"]
    return out

if __name__ == "__main__":
    for query in sys.argv[1:]:
        print(f"### QUERY: {query}")
        for line in q(query, 7):
            print(line)
        print()
