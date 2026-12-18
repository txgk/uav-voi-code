import os, json, numpy as np
from collections import defaultdict
res = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out', 'results.json')))
D = defaultdict(list)
for pol,L,seed,over,est,r in res:
    D[(pol,L,over,est)].append((seed,r))
def arr(key,m): return np.array([r[m] for s,r in sorted(D[key])])
def stats(key, m):
    v = arr(key,m); return v.mean(), 1.96*v.std(ddof=1)/np.sqrt(len(v))
def paired(a,b,L=3,over='{}',est='em'):
    va=arr((a,L,over,est),'loss'); vb=arr((b,L,over,est),'loss'); d=vb-va
    return d.mean(), 1.96*d.std(ddof=1)/np.sqrt(len(d)), (d>0).mean(), 100*d.mean()/vb.mean()
out={}
print('E1 L=3')
base = stats(('none',3,'{}','em'),'loss')[0]
for pol in ['none','random','nearest','entropy','risk','voi_local','voi_full']:
    k=(pol,3,'{}','em'); lm,lc = stats(k,'loss')
    row=dict(loss=lm,ci=lc,red=100*(1-lm/base),ver=stats(k,'ver')[0],fp=stats(k,'fp')[0],fn=stats(k,'fn')[0],miss3=stats(k,'miss_sev')[0],mae=stats(k,'mae')[0])
    out[pol]=row
    print(f"{pol:10s} loss={lm:.5f}±{lc:.5f} red={row['red']:5.2f}% ver={row['ver']:.2f} fp={100*row['fp']:.3f}% fn={100*row['fn']:.3f}% miss3={100*row['miss3']:.3f}% mae={row['mae']:.4f}")
for b in ['risk','nearest','entropy','random','voi_full']:
    print('voi vs',b, [round(x,4) for x in paired('voi_local',b)])
# парная разность долей пропущенных тяжёлых происшествий (текущий риск минус ценность информации), процентные пункты
d = 100*(arr(('risk',3,'{}','em'),'miss_sev') - arr(('voi_local',3,'{}','em'),'miss_sev'))
print('miss3 risk - voi, п.п.: %.2f ± %.2f' % (d.mean(), 1.96*d.std(ddof=1)/np.sqrt(len(d))))
print('E2')
for L in [1,2,3,4,5]:
    print(L,[round(stats((pol,L,'{}','em'),'loss')[0],4) for pol in ['random','nearest','entropy','risk','voi_local']],
          [round(stats((pol,L,'{}','em'),'ver')[0],1) for pol in ['random','nearest','entropy','risk','voi_local']])
print('E3')
for pol in ['voi_local','nearest','entropy']:
    for est in ['em','naive']:
        k=(pol,3,'{}',est); print(pol,est,[round(x,4) for x in stats(k,'loss')],[round(x,4) for x in stats(k,'mae')])
for pol,est in [('none','em'),('voi_local','em'),('voi_local','naive'),('nearest','naive'),('entropy','naive')]:
    H=np.array([r['mae_hist'] for s,r in D[(pol,3,'{}',est)]]); print(pol,est,np.round(H.mean(0),3))
print('E4')
for acc in [0.99,0.95,0.90,0.85,0.80,0.75]:
    over=json.dumps({'alpha':acc,'beta':acc},sort_keys=True)
    bl=stats(('none',3,over,'em'),'loss')[0]
    print(acc, {pol: round(stats((pol,3,over,'em'),'loss')[0],4) for pol in ['none','nearest','entropy','risk','voi_local']},
          'voi-risk', [round(x,4) for x in paired('voi_local','risk',over=over)], 'voi-ent',[round(x,4) for x in paired('voi_local','entropy',over=over)],
          'ver', round(stats(('voi_local',3,over,'em'),'ver')[0],1), round(stats(('risk',3,over,'em'),'ver')[0],1))
