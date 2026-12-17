# -*- coding: utf-8 -*-
"""算家云 VPS 批量执行器（ConPTY + plink）——唯一验证可用的连接方案。

登录链路: plink 认证 -> "Access granted. Press Return" 补发 Return
        -> 菜单「请选择操作服务器」选 0 -> 容器 shell -> 逐条执行命令
每条命令用唯一标记同步（事件驱动，不盲睡）。

用法:
  python vps_run.py "cmd1" "cmd2" ...                 # 顺序执行
  python vps_run.py --timeout 900 "long cmd"          # 长命令给足超时
凭据自动从 C:\\MyData\\Development\\ZCode\\4090D VPS.txt 解析（密码不落盘不回显）。
依赖: pip install pywinpty；plink.exe 与本脚本同目录。
"""
import os
import re
import sys
import time
import uuid
import threading
import atexit

from winpty import PtyProcess

HERE = os.path.dirname(os.path.abspath(__file__))
PLINK = os.path.join(HERE, "plink.exe")
CRED_FILE = r"C:\MyData\Development\ZCode\4090D VPS.txt"
# 菜单序号可用临时环境变量 VPS_SERVER_INDEX 覆盖（默认 "0"，单实例在跑时行为不变）。
# 多实例同时开机时菜单会有多行，必须显式指定序号，避免把命令/上传发到错误的实例。
SERVER_INDEX = os.environ.get("VPS_SERVER_INDEX", "0")
SERVER_ANCHOR = rf"{SERVER_INDEX} [A-Za-z0-9]{{8}}-"   # 菜单项 "0 RfzSDv1R-..."（通用，换实例不用改）

# --- 解析凭据（密码只进内存，不落盘不回显）---
fields = {}
with open(CRED_FILE, "r", encoding="utf-8") as f:
    for line in f.read().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
HOST, PORT, USER = fields["Host"], fields["Port"], fields["User"]
PASSWORD = fields["Password"]

# 密码经临时 pwfile 传给 plink(-pwfile 不回显)；用后即删
import tempfile
# 硬杀(atexit 不触发)会遗留 pwfile;启动时清扫 >60s 的陈旧文件
try:
    import time as _t
    for _n in os.listdir(HERE):
        if _n.startswith("vps_pw_") and _n.endswith(".txt"):
            _p = os.path.join(HERE, _n)
            if _t.time() - os.path.getmtime(_p) > 60:
                try:
                    os.unlink(_p)
                except OSError:
                    pass
except OSError:
    pass
_fd, _pwf = tempfile.mkstemp(prefix="vps_pw_", suffix=".txt", dir=HERE)
with os.fdopen(_fd, "w", encoding="utf-8", newline="") as f:
    f.write(PASSWORD)
# 进程正常退出/被终止时也清掉密码临时文件；不读取或回显其内容。
@atexit.register
def _remove_pwfile():
    try:
        os.unlink(_pwf)
    except OSError:
        pass

args = sys.argv[1:]
timeout_s = 300
if args and args[0] == "--timeout":
    args.pop(0)
    timeout_s = int(args.pop(0))
cmds = args
if not cmds:
    print("需要至少一条命令。用法: python vps_run.py [--timeout N] \"cmd1\" \"cmd2\" ...")
    sys.exit(2)

cmdline = f'{PLINK} -ssh -t -P {PORT} -l {USER} -pwfile {_pwf} {HOST}'
p = PtyProcess.spawn(cmdline, dimensions=(300, 200))

buf = []
lock = threading.Lock()
stop = threading.Event()


def reader():
    while not stop.is_set():
        try:
            data = p.read(4096)
        except (EOFError, Exception):
            break
        if not data:
            break
        with lock:
            buf.append(data)


threading.Thread(target=reader, daemon=True).start()


def snap():
    with lock:
        return "".join(buf)


def sanitize(s):
    """去掉终端控制序列，便于阅读"""
    s = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", s)
    s = re.sub(r"\x1b\][^\x07]*\x07", "", s)
    s = re.sub(r"\x1b\[\?[0-9]*[hl]", "", s)
    return s.replace("\r\n", "\n").replace("\r", "")


def wait_for(pattern, timeout, label):
    rx = re.compile(pattern)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if rx.search(snap()):
            return True
        if not p.isalive():
            raise RuntimeError(f"连接已断开（等待 {label}）\n{sanitize(snap()[-1200:])}")
        time.sleep(0.2)
    return False


def cleanup(code):
    stop.set()
    try:
        p.terminate()
    except Exception:
        pass
    try:
        os.unlink(_pwf)  # 密码临时文件用后即删
    except OSError:
        pass
    sys.exit(code)


# --- 登录握手 ---
try:
    if not wait_for(r"Access granted", 60, "认证"):
        print("[FAIL] 认证未通过（若多次失败可能触发服务端节流，等 90s 再试）:")
        print(sanitize(snap()[-1500:]))
        cleanup(1)
    p.write("\r")  # 服务端要求：Press Return to begin session

    if not wait_for(SERVER_ANCHOR, 60, "菜单"):
        print("[FAIL] 菜单未出现:")
        print(sanitize(snap()[-1500:]))
        cleanup(1)
    p.write(SERVER_INDEX + "\r")

    if not wait_for(r"root@[^\s:]+:[^#\n]*#\s", 90, "容器shell"):
        print("[FAIL] 未进入容器 shell:")
        print(sanitize(snap()[-2000:]))
        cleanup(1)
    print("[ok] 已进入容器 shell")
    p.write("stty -echo\r")  # 关掉回显，减少噪声与输出错位
    time.sleep(0.6)

    # --- 逐条执行 ---
    rc_all_ok = True
    for i, c in enumerate(cmds, 1):
        mark = f"DONE{uuid.uuid4().hex[:10]}END"
        time.sleep(0.3)          # 让上一条的尾巴先落进缓冲
        start = len(snap())
        print(f"\n{'='*70}\n[{i}/{len(cmds)}] $ {c}\n{'='*70}")
        p.write(f'{c}; echo "{mark}:$?"\r')
        ok = wait_for(re.escape(mark), timeout_s, f"命令 {i} 完成")
        time.sleep(0.6)          # 标记后再收一次，防止 PTY 输出滞后
        out = sanitize(snap()[start:])
        for suffix in (":0", ":1", ":2"):
            out = out.replace(mark + suffix, "")
        out = out.replace(mark, "")
        print(out.strip()[-20000:])
        if not ok:
            print(f"[TIMEOUT] 命令 {i} 超过 {timeout_s}s 未完成")
            rc_all_ok = False
            break

    p.write("stty echo\r")
    p.write("exit\r")
    time.sleep(1.5)
    print("\n[会话结束]")
    cleanup(0 if rc_all_ok else 1)
except KeyboardInterrupt:
    cleanup(130)
