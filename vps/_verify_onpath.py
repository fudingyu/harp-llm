# 验证:新探针的 on-path 是模型轨迹,本地手算用的是 canonical gold
import json
d = json.load(open('out_s0a/best_ood_len3.json', encoding='utf-8'))
s = d['summary']['onpath']
print('VPS new probe (model trajectory):')
print('  onpath_forced', s['onpath_forced'])
print('  onpath_choice', s['onpath_choice'])
print('  conflict_any', s['onpath_forced_conflict_any'])
print('  nonconflict ', s['onpath_forced_nonconflict'])
print()
print('local canonical-gold:')
print('  forced 744 err 28 (acc 0.9624)')
print('  conflict_any 276 err 24 (acc 0.9130)')
print()
print('=> totals differ: 573 vs 744 forced steps on-path')
print('   because model takes a DIFFERENT equivalent shortest route at choice steps')
