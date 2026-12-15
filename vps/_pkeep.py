import json, glob, os
print("%-24s %8s %8s %10s %10s" % ("file","ok_med","err_med","ok_n","err_n"))
for f in sorted(glob.glob('out_s0a/*.json')):
    d=json.load(open(f,encoding='utf-8')); o=d['summary']['onpath']
    a=o.get('p_keep_conflict_ok'); b=o.get('p_keep_conflict_err')
    if not a or not b: continue
    print("%-24s %8.3f %8.3f %10d %10d" % (os.path.basename(f),a['median'],b['median'],a['n'],b['n']))
