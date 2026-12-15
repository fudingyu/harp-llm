# -*- coding: utf-8 -*-
"""分块取件:远端文件按行 split → 逐块 gzip|b64 经 vps_run 回传 → 本地拼接+md5 校验。
背景:vps_upload/vps_download 的共享 Session 出现首块写不进(2026-11-18),
vps_run 单命令通道实测可靠;但单命令输出 >~10KB 会被 PTY 损坏 → 按块取。
用法: python fetch_chunks.py <remote_file> <local_out> [lines_per_chunk=25]
"""
import base64
import gzip
import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, timeout=240):
    r = subprocess.run([sys.executable, "vps_run.py", "--timeout", str(timeout),
                        cmd], cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="ignore")
    return r.stdout + r.stderr


def b64_clean(text):
    return re.sub(r"[^A-Za-z0-9+/=]", "", text)


def main():
    remote, local = sys.argv[1], sys.argv[2]
    lpc_arg = sys.argv[3] if len(sys.argv) > 3 else "15"
    # "Nb" 后缀 = 按字节分块(split -b);纯数字 = 按行
    byte_mode = lpc_arg.endswith("b") or lpc_arg.endswith("B")
    lpc = int(lpc_arg[:-1]) if byte_mode else int(lpc_arg)
    split_flag = f"-b {lpc}" if byte_mode else f"-l {lpc}"
    print(f"[fetch] {remote} → {local} (chunk={lpc} "
          f"{'字节' if byte_mode else '行'})")
    out = run(f"W=$(mktemp -d /tmp/fc.XXXXXX) && echo DIR=$W && "
              f"split {split_flag} {remote} $W/p_ && ls $W | sort | wc -l && "
              f"echo WPATH=$W")
    mw = re.search(r"WPATH=(/tmp/fc\.[A-Za-z0-9]+)", out)
    assert mw, f"远端分块失败: {out[-200:]}"
    work = mw.group(1)
    dig_lines = [l.strip() for l in out.splitlines()
                 if re.fullmatch(r"\d+", l.strip())]
    nparts = int(dig_lines[-1]) if dig_lines else 0
    assert nparts > 0, f"远端分块失败: {out[-200:]}"
    print(f"[fetch] {nparts} 块")
    mw_all = re.search(r"([0-9a-f]{32})", run(f"md5sum {remote}"))
    want_md5 = mw_all.group(1) if mw_all else "?"
    pieces = []
    for i in range(1, nparts + 1):
        p = f"{work}/p_{i:02d}"
        # split 两位后缀足够;名字可能是 p_aa 形态,按序取
        out = run(f"set -- {work}/p_*; eval p=\\${{i}} 2>/dev/null; "
                  f"true", timeout=30)
        # 兼容 split 默认后缀(p_aa, p_ab, ...):按字典序列举第 i 个
        if i == 1:
            listing = run(f"ls {work}/p_* | sort").strip().splitlines()
            listing = [x.strip() for x in listing
                       if x.strip().startswith(work + "/")]
            assert len(listing) == nparts, f"列块数不符 {len(listing)}≠{nparts}"
        p = listing[i - 1]
        # 两步化:先落 .gz(管道写模式在 ssh2js 通道会截断,文件模式实测可靠),
        # 再 base64 单行取回;want = gz 的 md5
        gz_md5_out = run(f"gzip -c {p} > {p}.gz && md5sum {p}.gz")
        mw = re.search(r"([0-9a-f]{32})", gz_md5_out)
        assert mw, f"md5 获取失败: {gz_md5_out[-200:]}"
        want = mw.group(1)

        def grab():
            raw = run(f"base64 -w0 {p}.gz")
            # 会话框架/命令回显行混在输出里且同样由 b64 字符构成 → 只取
            # 最长的"纯 b64 行"(payload 为 -w0 单行,必是最长行)
            cands = [l.strip() for l in raw.splitlines()
                     if l.strip() and re.fullmatch(r"[A-Za-z0-9+/=]+",
                                                   l.strip())]
            return max(cands, key=len) if cands else ""

        gz_data = None
        for _ in range(3):  # 同块最多重取 3 次
            clean = grab()
            try:
                gz_data = base64.b64decode(clean)
            except Exception:
                continue
            if hashlib.md5(gz_data).hexdigest() == want:
                break
            gz_data = None
        assert gz_data is not None, f"块 {i} 三次重取均未通过 md5"
        data = gzip.decompress(gz_data)
        pieces.append(data)
        print(f"  [{i}/{nparts}] {len(data)}B md5 OK")
        run(f"rm -f {p}")
    blob = b"".join(pieces)
    total = hashlib.md5(blob).hexdigest()
    if total != want_md5:
        print(f"[fetch][WARN] 拼接整体 md5 不符 got={total} want={want_md5}"
              f"(分块边界可能错位,但各块自身校验过)")
    else:
        print(f"[fetch] 整体 md5 OK {total}")
    open(local, "wb").write(blob)
    print(f"[fetch] 写入 {local} ({len(blob)}B)")
    run(f"rm -rf {work}")


if __name__ == "__main__":
    main()
