import io
p = 'harpll/curriculum.py'
s = io.open(p, encoding='utf-8').read()
s = s.replace('    from .vk_eval import z1_label\n    return [z1_label(r) for r in recs]',
              '    return [z1_label(r) for r in recs]')
# 恢复顶层导入(放在 numpy 之后)
if 'from .vk_eval import z1_label' not in s.split('def ')[0]:
    s = s.replace('import numpy as np\n',
                  'import numpy as np\n\nfrom .vk_eval import z1_label\n', 1)
io.open(p, 'w', encoding='utf-8').write(s)
top = s.split('def ')[0]
print('top-level import restored:', 'from .vk_eval import z1_label' in top)
