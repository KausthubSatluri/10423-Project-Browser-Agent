import json, re, sys, statistics as st
from collections import defaultdict
def load(p): return [json.loads(l) for l in open(p)]
for path in sys.argv[1:]:
    R=[r for r in load(path) if 'error' not in r]
    tf=sum(r['tok_full'] for r in R); tr=sum(r['tok_reduced'] for r in R)
    empty=sum(r['lines_reduced']==0 for r in R)
    lost=defaultdict(lambda:[0,0]); labels_lost=0
    for r in R:
        t=r['task'].split('.')[1]
        full={s for s in re.findall(r"StaticText '([^']+)'",r['full_axtree']) if len(s.strip())>1}
        lost[t][0]+=sum(s not in r['reduced_axtree'] for s in full); lost[t][1]+=len(full)
    heavy={t:round(100*a/b) for t,(a,b) in lost.items() if b and a/b>=0.5}
    print(f"{path}: n={len(R)} errors={sum('error' in r for r in load(path))} token_reduction={100*(1-tr/tf):.1f}% "
          f"median_full={st.median(r['tok_full'] for r in R)} empty_pages={empty} tasks_losing>=50%_text={len(heavy)}")
    print('  ', dict(sorted(heavy.items(), key=lambda x:-x[1])))
