# -*- coding: utf-8 -*-
"""分块 b64 上传本地文件到 VPS(经 vps_run.py printf 追加), 远端 md5 校验。
CRLF 先本地规范成 LF 再编码(远端 bash 只认 LF), 校验用规范后的 md5。
用法: python push_file.py <local> <remote> [chunk_kb]
"""
import base64
import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmds, timeout=180):
    r = subprocess.run(
        [sys.executable, os.path.join(HERE, "vps_run.py"),
         "--timeout", str(timeout)] + cmds,
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout + r.stderr


def push(local, remote, chunk_kb=24):
    raw = open(local, "rb").read().replace(b"\r\n", b"\n")
    b64 = base64.b64encode(raw).decode()
    ref = hashlib.md5(raw).hexdigest()
    tmp = remote + ".b64"
    n = chunk_kb * 1024
    chunks = [b64[i:i + n] for i in range(0, len(b64), n)]
    print(f"[push] {local} -> {remote}: {len(raw)}B, {len(chunks)} chunks, "
          f"ref md5 {ref[:8]}", flush=True)
    for i, ch in enumerate(chunks):
        op = ">" if i == 0 else ">>"
        out = run([f"printf '%s' '{ch}' {op} {tmp}"], timeout=120)
        if "Access denied" in out or "denied" in out.lower():
            raise SystemExit(f"[push] chunk {i} FAILED:\n{out[-400:]}")
        print(f"[push] chunk {i + 1}/{len(chunks)} ok", flush=True)
    out = run([f"base64 -d {tmp} > {remote} && rm -f {tmp} && "
               f"sed -i 's/\\r$//' {remote} && md5sum {remote}"], timeout=120)
    m = re.search(r"([0-9a-f]{32})\s+" + re.escape(remote), out)
    if not m:
        print(out[-800:])
        raise SystemExit("[push] remote md5 unreadable")
    ok = m.group(1) == ref
    print(f"[push] remote md5 {m.group(1)[:8]} -> "
          f"{'MATCH' if ok else 'MISMATCH!'}", flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    push(sys.argv[1], sys.argv[2],
         int(sys.argv[3]) if len(sys.argv) > 3 else 24)
