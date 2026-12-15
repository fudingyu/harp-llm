# -*- coding: utf-8 -*-
"""O1 Gate 0:基座存在性检查(零训练)。

问题:候选基座对 HARP 三族任务是否存在"步级推理可教"的证据?
方法:llama.cpp(Vulkan)加载本机 GGUF,冻结 pilot_v2 切分抽样,zero-shot 与
2-shot(答案格式由 gold 示例钉死),贪心解码,parse_answer+verify_answer 判分
(与 pilot 评测同款口径)。

判读(O1-BASE-DECISION §4.1):
  成功率>0 → 步级推理存在,LoRA-SFT 有东西可放大
  =0 但格式命中 → 格式会推理不会 → LoRA 教学必要性成立,继续 Gate 1
  连格式都乱 → tokenizer/模板适配问题,回设计桌

用法:
  python -m harpll.o1_gate0 --out out/o1_gate0.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request

import numpy as np

from . import pilot as cpu_pilot

SERVER = r"C:\Users\fdy10\Downloads\LLM\llama-b12465-bin-win-vulkan-x64\llama-server.exe"
MODEL = r"C:\Users\fdy10\Downloads\LLM\Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
PORT = 8147

FORMAT_HINT = {
    "T1": "答案格式：逗号分隔的方向字母（如 D,D,R），无解输出 IMPOSSIBLE。",
    "T2": "答案格式：转移序列，用容器编号（如 0>1:2），多个转移用分号分隔，无解输出 IMPOSSIBLE。",
    "T4": "答案格式：一个整数。",
}


def _post(messages, max_tokens=96):
    body = json.dumps({
        "messages": messages, "temperature": 0, "max_tokens": max_tokens,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def _ask(messages):
    out = _post(messages)
    ch = out["choices"][0]
    txt = ch["message"].get("content") or ""
    # 思考段兜底:若 content 意外为空且有 reasoning_content,取后者
    if not txt.strip():
        txt = ch["message"].get("reasoning_content") or ""
    return txt, ch.get("finish_reason")


def start_server(model, ctx=4096):
    cmd = [SERVER, "-m", model, "-c", str(ctx), "-ngl", "99", "-np", "1",
           "--host", "127.0.0.1", "--port", str(PORT)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server 提前退出(code {proc.returncode})")
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return proc
        except Exception:
            time.sleep(2)
    proc.kill()
    raise RuntimeError("llama-server 健康检查超时")


def build_tasks(data_dir, n_ood=10, n_iid=5, seed=20261113):
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    rng = np.random.default_rng(seed)
    tasks = []
    for split, n in (("ood_comp", n_ood), ("iid_test", n_iid)):
        pool = [r for r in recs if r["split_role"] == split]
        for fam in ("T1", "T2", "T4"):
            fpool = [r for r in pool if r["family"] == fam]
            idx = rng.choice(len(fpool), size=min(n, len(fpool)), replace=False)
            tasks += [(fpool[i], split) for i in idx]
    # few-shot 示例:train 固定抽样(每族 2 条,与测试样本无重叠约束——
    # train 与 iid/ood 本就零交集,审计 A3 保证)
    shots = []
    tr = [r for r in recs if r["split_role"] == "train"]
    for fam in ("T1", "T2", "T4"):
        fpool = [r for r in tr if r["family"] == fam]
        idx = rng.choice(len(fpool), size=2, replace=False)
        shots += [(fpool[i], "train") for i in idx]
    return tasks, shots


def run(model, data_dir, out_json, max_tokens=96):
    tasks, shot_pool = build_tasks(data_dir)
    proc = start_server(model)
    try:
        result = {}
        for k_shot in (0, 2):
            rows = []
            for r, split in tasks:
                fam = r["family"]
                msgs = [{"role": "system",
                         "content": "你是精确的推理助手。只输出答案本身，不要解释。"}]
                # 取该族 2 条示例
                for s in [x for x in shot_pool if x[0]["family"] == fam][:k_shot]:
                    msgs.append({"role": "user",
                                 "content": s[0]["views"]["nl"] + "\n" + FORMAT_HINT[fam]})
                    msgs.append({"role": "assistant",
                                 "content": cpu_pilot.answer_text(s[0])})
                msgs.append({"role": "user",
                             "content": r["views"]["nl"] + "\n" + FORMAT_HINT[fam]})
                t0 = time.time()
                txt, fin = _ask(msgs)
                cand = cpu_pilot.parse_answer(fam, txt)
                ok = cpu_pilot.verify_answer(r, cand)
                rows.append({"sample_id": r["sample_id"], "family": fam,
                             "split": split, "ok": bool(ok), "raw": txt[:120],
                             "finish": fin, "sec": round(time.time() - t0, 1)})
                print(f"[{k_shot}shot {fam} {split}] ok={ok} "
                      f"({time.time() - t0:.1f}s) {txt[:60]!r}")
            agg = {}
            for split in ("ood_comp", "iid_test"):
                sub = [x for x in rows if x["split"] == split]
                agg[split] = {
                    "success": round(float(np.mean([x["ok"] for x in sub])), 4),
                    "per_family": {f: round(float(np.mean(
                        [x["ok"] for x in sub if x["family"] == f])), 4)
                        for f in ("T1", "T2", "T4")},
                    "n": len(sub)}
            result[f"{k_shot}shot"] = {"agg": agg, "rows": rows}
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"model": model, "result": result}, f,
                      ensure_ascii=False, indent=2)
        for k, v in result.items():
            a = v["agg"]
            print(f"== {k}: ood_comp={a['ood_comp']['success']} "
                  f"iid={a['iid_test']['success']} "
                  f"分族={a['ood_comp']['per_family']}")
        return result
    finally:
        proc.kill()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--out", default="out/o1_gate0.json")
    args = ap.parse_args(argv)
    run(args.model, args.data, args.out)


if __name__ == "__main__":
    main()
