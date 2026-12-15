import io
p = 'harpll/curriculum.py'
s = io.open(p, encoding='utf-8').read()
lines = s.split('\n')
out = [l for l in lines if not l.startswith('from .vk_eval import z1_label')]
s2 = '\n'.join(out)
s2 = s2.replace('    return [z1_label(r) for r in recs]',
                '    from .vk_eval import z1_label\n    return [z1_label(r) for r in recs]')
io.open(p, 'w', encoding='utf-8').write(s2)
print('top-level vk_eval import present:', any(l.startswith('from .vk_eval') for l in s2.split('\n')))
