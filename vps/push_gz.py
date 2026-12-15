# -*- coding: utf-8 -*-
"""二进制安全的大文件上传: gzip -> b64 分块(每块一次会话, PTY 实测 24KB 可靠)
-> 远端 base64 -d -i(忽略 PTY 可能混入的杂字符) -> gunzip -> md5 对预期值。
无 sed 步骤(sed 会损坏二进制); 正确性由最终 gunzip 后的 md5 硬门禁保证。
用法: python push_gz.py <local> <remote> <expect_md5> [chunk_kb]
"""
import base64
import gzip
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmds, timeout=180):
    import subprocess
    r = subprocess.run(
        [sys.executable, os.path.join(HERE, "vps_run.py"),
         "--timeout", str(timeout)] + cmds,
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout + r.stderr


def push_gz(local, remote, expect_md5, chunk_kb=24):
    raw = open(local, "rb").read()
    gz = gzip.compress(raw)
    b64 = base64.b64encode(gz).decode()
    n = chunk_kb * 1024
    chunks = [b64[i:i + n] for i in range(0, len(b64), n)]
    tmp = remote + ".b64"
    print(f"[pushgz] {local}: {len(raw)}B -> gz {len(gz)}B, "
          f"{len(chunks)} chunks", flush=True)
    for i, ch in enumerate(chunks):
        op = ">" if i == 0 else ">>"
        out = run([f"printf '%s' '{ch}' {op} {tmp}"], timeout=120)
        if "denied" in out.lower():
            raise SystemExit(f"[pushgz] chunk {i} denied:\n{out[-300:]}")
        if (i + 1) % 20 == 0 or i + 1 == len(chunks):
            print(f"[pushgz] chunk {i+1}/{len(chunks)}", flush=True)
    out = run([f"base64 -d -i {tmp} > {remote}.gz && rm -f {tmp} && "
               f"gunzip -f {remote}.gz && md5sum {remote}"], timeout=180)
    m = re.search(r"([0-9a-f]{32})\s+" + re.escape(remote), out)
    if not m:
        print(out[-600:])
        raise SystemExit("[pushgz] remote md5 unreadable")
    ok = m.group(1) == expect_md5
    print(f"[pushgz] remote md5 {m.group(1)[:8]} -> "
          f"{'MATCH' if ok else 'MISMATCH!'}", flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    push_gz(sys.argv[1], sys.argv[2], sys.argv[3],
            int(sys.argv[4]) if len(sys.argv) > 4 else 24)
