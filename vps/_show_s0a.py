import json, glob, os
print("%-24s %6s %7s %8s %8s %8s" % ("file","succ","conf_n","conf_acc","non_acc","plain_acc"))
for f in sorted(glob.glob('out_s0a/*.json')):
    d = json.load(open(f, encoding='utf-8'))
    o = d['summary']['onpath']
    ca = o['onpath_forced_conflict_any']; na = o['onpath_forced_nonconflict']
    pl = o.get('onpath_forced_plain') or {}
    print("%-24s %6.2f %7d %8s %8s %8s" % (
        os.path.basename(f), d['summary']['success'], ca['n'],
        ca['acc'], na['acc'], pl.get('acc')))
