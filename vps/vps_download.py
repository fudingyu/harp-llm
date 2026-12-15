# -*- coding: utf-8 -*-
"""单会话文件下载器:VPS 文件 → 本地(gzip + base64 -w190 + md5 校验)。

PTY 200 列会回绕长行,故远端先按 190 字符折行输出 b64,本地去空白后解码。
用法: python vps_download.py <remote_path> <local_path>
"""
import base64
import gzip
import hashlib
import os
import re
import sys

from vps_upload import open_session


def download(remote_path, local_path):
    s = open_session()
    try:
        chk = s.run(f"test -f {remote_path} && echo FILE_OK", timeout=15)
        if "FILE_OK" not in chk:
            raise RuntimeError(f"远端无此文件: {remote_path}")
        gz_tmp = remote_path + ".dn.gz"
        s.run(f"gzip -c {remote_path} > {gz_tmp}", timeout=120)
        md5_out = s.run(f"md5sum {remote_path} {gz_tmp}", timeout=20)
        md5s = {}
        for line in md5_out.splitlines():
            parts = line.split()
            if len(parts) == 2:
                md5s[parts[1]] = parts[0]
        if remote_path not in md5s:
            raise RuntimeError(f"md5sum 未命中该文件(路径未生效?): {md5_out}")
        out = s.run(f"base64 -w 190 {gz_tmp}", timeout=180)
        s.run(f"rm -f {gz_tmp}", timeout=15)
        # 白名单过滤:只留纯 b64 行(PTY 混入的提示行/GBK 杂讯丢弃)
        lines = [l for l in out.splitlines()
                 if l and re.fullmatch(r"[A-Za-z0-9+/=]+", l.strip())]
        b64 = "".join(l.strip() for l in lines)
        raw = gzip.decompress(base64.b64decode(b64))
        if not raw:
            raise RuntimeError("解压得到 0 字节(b64 捕获失败)")
        want = md5s[remote_path]
        got = hashlib.md5(raw).hexdigest()
        if want != got:
            print(f"[FAIL] md5 不一致 remote={want} got={got} "
                  f"(b64 {len(b64)} chars)")
            return False
        os.makedirs(os.path.dirname(os.path.abspath(local_path)) or ".",
                    exist_ok=True)
        open(local_path, "wb").write(raw)
        print(f"[ok] {remote_path} → {local_path} ({len(raw)} bytes, "
              f"md5 {got})", flush=True)
        return True
    finally:
        s.close()


if __name__ == "__main__":
    ok = download(sys.argv[1], sys.argv[2])
    sys.exit(0 if ok else 1)
