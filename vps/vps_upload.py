# -*- coding: utf-8 -*-
"""单会话文件上传器:本地文件 → VPS(PTY echo 分块追加 + marker 同步 + md5 校验)。

vps_run.py 一次 spawn 一个会话,多命令靠 argv 传参,受 Windows ~32KB 参数上限约束,
不适合传大文件。本脚本复用同一登录链路(ConPTY+plink -t -pwfile + Return + 菜单选 0),
但在**一个会话内**流式发送分块 echo,块大小可配(默认 24KB,受 PTY 输入缓冲限制,
过大可能截断——md5 校验兜底)。

用法:
  python vps_upload.py <local_file> <remote_path> [--chunk 24576]
  python vps_upload.py --selftest   # 用 64KB/24KB 两档随机数据验证链路
"""
import base64
import gzip
import hashlib
import os
import re
import sys
import time
import uuid
import threading

from winpty import PtyProcess

HERE = os.path.dirname(os.path.abspath(__file__))
PLINK = os.path.join(HERE, "plink.exe")
CRED_FILE = r"C:\MyData\Development\ZCode\4090D VPS.txt"
# 菜单序号可用临时环境变量 VPS_SERVER_INDEX 覆盖（默认 "0"）；多实例同时开机时必须显式指定。
SERVER_INDEX = os.environ.get("VPS_SERVER_INDEX", "0")
SERVER_ANCHOR = rf"{SERVER_INDEX} [A-Za-z0-9]{{8}}-"

fields = {}
with open(CRED_FILE, "r", encoding="utf-8") as f:
    for line in f.read().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
HOST, PORT, USER = fields["Host"], fields["Port"], fields["User"]
PASSWORD = fields["Password"]

import tempfile
_fd, _pwf = tempfile.mkstemp(prefix="vps_pw_", suffix=".txt", dir=HERE)
with os.fdopen(_fd, "w", encoding="utf-8", newline="") as f:
    f.write(PASSWORD)


class Session:
    def __init__(self):
        cmdline = f'{PLINK} -ssh -t -P {PORT} -l {USER} -pwfile {_pwf} {HOST}'
        self.p = PtyProcess.spawn(cmdline, dimensions=(60, 200))
        self.buf = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        while not self.stop.is_set():
            try:
                data = self.p.read(4096)
            except Exception:
                break
            if not data:
                break
            with self.lock:
                self.buf.append(data)

    def snap(self):
        with self.lock:
            return "".join(self.buf)

    def wait_for(self, pattern, timeout, label):
        rx = re.compile(pattern)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if rx.search(self.snap()):
                return True
            if not self.p.isalive():
                raise RuntimeError(f"连接断开(等 {label})")
            time.sleep(0.1)
        return False

    def run(self, cmd, timeout=30):
        mark = f"UP{uuid.uuid4().hex[:10]}END"
        time.sleep(0.15)
        start = len(self.snap())
        self.p.write(f'{cmd}; echo "{mark}:$?"\r')
        if not self.wait_for(re.escape(mark), timeout, cmd[:40]):
            raise RuntimeError(f"命令超时: {cmd[:80]}...")
        time.sleep(0.3)
        out = self.snap()[start:]
        out = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", out)
        out = out.replace("\r\n", "\n").replace("\r", "")
        for suf in (":0", ":1", ":2"):
            out = out.replace(mark + suf, "")
        return out.replace(mark, "").strip()

    def close(self):
        self.stop.set()
        try:
            self.p.terminate()
        except Exception:
            pass
        try:
            os.unlink(_pwf)
        except OSError:
            pass


def open_session():
    s = Session()
    if not s.wait_for(r"Access granted", 60, "认证"):
        s.close()
        raise RuntimeError("认证未通过(节流则等 90s 再试)")
    s.p.write("\r")
    if not s.wait_for(SERVER_ANCHOR, 60, "菜单"):
        s.close()
        raise RuntimeError("菜单未出现")
    s.p.write(SERVER_INDEX + "\r")
    if not s.wait_for(r"root@[^\s:]+:[^#\n]*#\s", 90, "容器shell"):
        s.close()
        raise RuntimeError("未进入容器 shell")
    s.run("stty -echo", timeout=10)
    return s


def upload(s, local_path, remote_path, chunk=24576, compress=True):
    raw = open(local_path, "rb").read()
    if compress:
        payload = gzip.compress(raw, 9)
        pipe = "| gunzip > {rp}"
    else:
        payload = raw
        pipe = "> {rp}"
    b64 = base64.b64encode(payload).decode()
    n_chunks = (len(b64) + chunk - 1) // chunk
    mb = len(raw) / 1e6
    print(f"[upload] {local_path} ({mb:.1f}MB, gz={compress}) → {remote_path} "
          f"b64={len(b64)/1e6:.1f}MB chunks={n_chunks}", flush=True)
    t0 = time.time()
    tmp = remote_path + ".b64"
    rdir = os.path.dirname(remote_path)
    if rdir:
        s.run(f"mkdir -p {rdir}", timeout=15)
    s.run(f"rm -f {tmp}", timeout=15)
    for i in range(0, len(b64), chunk):
        c = b64[i:i + chunk]
        s.run(f"echo -n '{c}' >> {tmp}", timeout=25)
        done = (i // chunk) + 1
        if done == 1:  # fail-fast:首块后确认真的写进去了(路径/mkdir 错误早暴露)
            sz_raw = s.run(f"wc -c < {tmp}", timeout=15)
            import re as _re
            m = _re.search(r"\d+", sz_raw)
            sz = int(m.group()) if m else 0
            if sz < len(c) - 8:
                raise RuntimeError(
                    f"首块未落盘(wc={sz}, 应≈{len(c)})——远端路径错误?")
        if done % 50 == 0 or done == n_chunks:
            rate = done * chunk / max(time.time() - t0, 1) / 1e3
            eta = (n_chunks - done) * chunk / max(rate * 1e3, 1) / 1e3
            print(f"  {done}/{n_chunks} ({rate:.1f}KB/s, ETA {eta:.0f}s)",
                  flush=True)
    s.run(f"base64 -d {tmp} {pipe.format(rp=remote_path)}", timeout=60)
    s.run(f"rm -f {tmp}", timeout=15)
    out = s.run(f"md5sum {remote_path}", timeout=20)
    remote_md5 = out.split()[0] if out.split() else "?"
    local_md5 = hashlib.md5(raw).hexdigest()
    if remote_md5 != local_md5:
        print(f"[FAIL] md5 不一致 local={local_md5} remote={remote_md5}")
        print(f"  (若为大 chunk 截断,用更小 --chunk 重试)")
        return False
    print(f"[ok] md5 一致 {local_md5} ({time.time()-t0:.0f}s)", flush=True)
    return True


def selftest():
    s = open_session()
    ok = True
    for chunk in (65536, 24576):
        data = os.urandom(chunk * 2)
        lp = os.path.join(HERE, "up_test.bin")
        open(lp, "wb").write(data)
        ok &= upload(s, lp, f"/tmp/up_test_{chunk}.bin", chunk=chunk,
                     compress=False)
    s.run("rm -f /tmp/up_test_*.bin", timeout=15)
    os.unlink(lp)
    s.close()
    print("[selftest]", "PASS" if ok else "FAIL")


def main():
    args = sys.argv[1:]
    if args and args[0] == "--selftest":
        selftest()
        return
    local, remote = args[0], args[1]
    chunk = 24576
    compress = True
    if "--chunk" in args:
        chunk = int(args[args.index("--chunk") + 1])
    if "--no-gzip" in args:
        compress = False
    s = open_session()
    ok = upload(s, local, remote, chunk=chunk, compress=compress)
    s.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
