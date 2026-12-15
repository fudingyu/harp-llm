# -*- coding: utf-8 -*-
"""探针：连接算家云跳板，只列出菜单选项，不做选择。
用法: python vps_menu_list.py
"""
import os
import re
import time
import threading

from winpty import PtyProcess

HERE = os.path.dirname(os.path.abspath(__file__))
PLINK = os.path.join(HERE, "plink.exe")
CRED_FILE = r"C:\MyData\Development\ZCode\4090D VPS.txt"

fields = {}
with open(CRED_FILE, "r", encoding="utf-8") as f:
    for line in f.read().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
HOST, PORT, USER, PASSWORD = fields["Host"], fields["Port"], fields["User"], fields["Password"]

import tempfile
_fd, _pwf = tempfile.mkstemp(prefix="vps_pw_", suffix=".txt", dir=HERE)
with os.fdopen(_fd, "w", encoding="utf-8", newline="") as f:
    f.write(PASSWORD)

p = PtyProcess.spawn(
    f'{PLINK} -ssh -t -P {PORT} -l {USER} -pwfile {_pwf} {HOST}',
    dimensions=(60, 200),
)

buf = []
lock = threading.Lock()


def reader():
    while True:
        try:
            d = p.read(4096)
        except Exception:
            break
        if not d:
            break
        with lock:
            buf.append(d)


threading.Thread(target=reader, daemon=True).start()


def snap():
    with lock:
        return "".join(buf)


def clean(s):
    s = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", s)
    s = re.sub(r"\x1b\][^\x07]*\x07", "", s)
    s = re.sub(r"\x1b\[\?[0-9]*[hl]", "", s)
    return s.replace("\r\n", "\n").replace("\r", "")


# 等认证 -> 发 Return -> 等菜单
t0 = time.time()
while time.time() - t0 < 60 and "Access granted" not in snap():
    if not p.isalive():
        print("[断开]"); print(clean(snap()[-800:])); os.unlink(_pwf); raise SystemExit(1)
    time.sleep(0.2)
p.write("\r")

t0 = time.time()
while time.time() - t0 < 60:
    s = snap()
    if "GT1xYUO0" in s or "服务器序号" in s or ">" in s[-200:]:
        break
    time.sleep(0.3)
time.sleep(2)

print("=" * 70)
print("菜单全文（已清洗控制序列）:")
print("=" * 70)
print(clean(snap()[-3000:]))

p.write("q\r")   # 退出，不选任何实例
time.sleep(1.5)
try:
    p.terminate()
except Exception:
    pass
os.unlink(_pwf)
