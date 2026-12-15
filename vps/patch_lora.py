# -*- coding: utf-8 -*-
"""补丁: LoraLine.forward 的 base 分支按 base 权重 dtype 对齐输入。
真实训练(bf16 base + bf16 输入)路径不变; 修复 fp32 base + bf16 输入(install_check 用例)。
"""
p = "/root/harpll_cot_env/harpll/o1_gate2.py"
s = open(p, encoding="utf-8").read()

old = """    def forward(self, x):
        # LoRA 保持 fp32(训练精度),输入按需 cast——兼容 bf16 基座与 fp32 CPU
        return self.base(x) + self.scale * \\
            (x.to(self.A.dtype) @ self.A.T @ self.B.T).to(x.dtype)"""

new = """    def forward(self, x):
        # LoRA 保持 fp32(训练精度),输入按需 cast——兼容 bf16 基座与 fp32 CPU
        # base 分支按 base 权重 dtype 对齐输入(bf16 基座路径不变;fp32 基座也能收 bf16 输入)
        xb = x.to(self.base.weight.dtype)
        return self.base(xb).to(x.dtype) + self.scale * \\
            (x.to(self.A.dtype) @ self.A.T @ self.B.T).to(x.dtype)"""

assert old in s, "pattern not found in o1_gate2.py"
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("PATCHED_OK")