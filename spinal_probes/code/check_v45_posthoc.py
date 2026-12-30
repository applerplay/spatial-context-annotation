"""Post hoc evaluation of saved v45 results only. Run from this directory or give paths.
Uses pandas + numpy. Writes only to the folder containing this independent script.
No fitting or hyperparameter choice. The two levels of "section" are distinct:
the M list's section is a v45 array sample; 93 restricts rewiring to tissue pieces.
"""
from pathlib import Path
import hashlib, json, argparse
import pandas as pd
import numpy as np
if not __debug__: raise RuntimeError("Enable assertions")
here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
packed=here/'audit_inputs'
orig=packed/'v45' if packed.is_dir() else here.parents[2]/'github_v1/results'
lists=packed/'lists' if packed.is_dir() else here.parents[1]/'results/v4a_splits'
parser.add_argument('--v45', type=Path, default=orig)
parser.add_argument('--lists', type=Path, default=lists)
args=parser.parse_args()
sources={}
def load(path):
    sources[path.name if 'sections.csv'!=path.name else path.parent.name+'/sections.csv']=hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path, dtype={'mouse':str,'section':str,'unit':str},float_precision="round_trip")
m=load(args.lists/'M/sections.csv')
q=load(args.lists/'Q/sections.csv')
assert m.section.is_unique and q.section.is_unique and len(m)==345 and m.mouse.nunique()==67
assert m[['moran_logdepth','moran_myelin']].notna().all().all()
flag=(m.moran_logdepth<.10)&(m.moran_myelin<.10)
assert (flag==m.flag_Q).all() and flag.sum()==30
assert set(m.section[~flag])==set(q.section) and len(q)==315 and q.mouse.nunique()==61
keys=['mouse','section']
def index_of(t):
    return set(map(tuple,t[keys].to_numpy()))
assert index_of(m[~flag])==index_of(q)
affected=set(m.mouse[flag])
not_in_q=set(m.mouse)-set(q.mouse)
unaffected=set(m.mouse)-affected
assert len(affected)==11 and len(not_in_q)==6 and len(unaffected)==56
raw=load(args.v45/'85_sc_persection_full_all_k8.csv')
m85=load(args.v45/'85_sc_permouse_full_all_k8.csv')
m93=load(args.v45/'93_sc_permouse_full_all_k8.csv')
c=load(args.v45/'87_context_persection.csv')
c=c[(c.dataset=='Spinal cord')&(c.k==8)].rename(columns={'unit':'mouse'})
assert index_of(c)==index_of(m)==index_of(raw)
assert (raw.section.map(m.set_index('section').n_scored)==raw.n).all()
real='expr-SAGE[real]'
strict='expr-SAGE[strict]'
piece='expr-SAGE[strictpiece]'
logi='expr-logistic'
g=raw[(raw.variant=='raw')&raw.model.isin([real,strict,logi])]
assert not g.duplicated(keys+['model','seed']).any()
for name in [real,strict,logi]:
    one=g[g.model==name]
    expect=[-1] if name==logi else [0,1,2]
    assert index_of(one)==index_of(m) and set(one.seed)==set(expect)
    assert len(one)==345*len(expect)
assert g.bAcc.notna().all()
w=g.groupby(keys+['model']).bAcc.mean().unstack('model')
ct=c.pivot(index=keys,columns='feature',values='bAcc')
assert len(ct)==345 and set(ct.columns)=={'context','smooth','self','nbr'} and ct.notna().all().all()
samples=w.join(ct,how='inner',validate='1:1')
all_m=samples.groupby(level='mouse').mean()
prev=m85[m85.variant=='raw'].pivot(index='mouse',columns='model',values='bAcc')
assert set(prev.index)==set(m.mouse)
for name in [real,strict,logi]:
    np.testing.assert_allclose(all_m[name],prev[name].reindex(all_m.index),rtol=0,atol=1e-12)
r93=m93.pivot(index='mouse',columns='model',values='bAcc')
assert set(r93.index)==set(m.mouse) and r93[[real,piece]].notna().all().all()
rows=[]
def measure(label,sub,include93):
    by=sub.groupby(level='mouse').mean()
    delta=by[real]-by[strict]
    diffs={'85_real_minus_within_array':delta,
           '87_context_minus_self':by.context-by['self'],
           '87_smooth_minus_self':by.smooth-by['self'],
           '87_context_minus_smooth':by.context-by.smooth}
    if include93:
        piece_run=r93.loc[by.index]
        diffs['93_real_minus_within_tissue_section']=piece_run[real]-piece_run[piece]
    for contrast,v in diffs.items():
        rows.append(dict(subset=label,n_mice=len(by),n_array_samples=len(sub),contrast=contrast,
                         mean_delta=v.mean(),positive=int((v>0).sum()),negative=int((v<0).sum()),zero=int((v==0).sum()),
                         rho_logistic_to_85_gain=by[logi].rank().corr(v.rank()) if contrast.startswith('85_') else None))
measure('all_original',samples,True)
# Removing complete mice permits an identical subset for the two graph controls.
# No per-array results for 93 in the local repository. Do not infer a 315-array 93 result.
measure('no_flagged_arrays_in_mouse',samples[samples.index.get_level_values('mouse').isin(unaffected)],True)
measure('retained_arrays_only',samples[samples.index.get_level_values('section').isin(q.section)],False)
res=pd.DataFrame(rows)
checks=res[res.subset=='all_original'].set_index('contrast')
for comp,expected,pos in [('85_real_minus_within_array',.17392542354458607,62),
                          ('93_real_minus_within_tissue_section',.14729209596880327,64),
                          ('87_context_minus_self',.12512650297786002,63),
                          ('87_smooth_minus_self',-.030350636384558843,12)]:
    assert abs(checks.at[comp,'mean_delta']-expected)<1e-12 and checks.at[comp,'positive']==pos
detail=pd.DataFrame(index=all_m.index)
detail['arrays']=m.groupby('mouse').size()
detail['n_flagged']=m[flag].groupby('mouse').size().reindex(detail.index,fill_value=0)
detail['low_logistic_posthoc']=all_m[logi]<.2
detail['logistic_85']=all_m[logi]
detail['delta_85']=all_m[real]-all_m[strict]
detail['delta_93']=r93[real]-r93[piece]
detail['context_minus_self_87']=all_m.context-all_m['self']
detail['smooth_minus_self_87']=all_m.smooth-all_m['self']
print(pd.crosstab(detail.n_flagged.gt(0),detail.low_logistic_posthoc))
print('Low mice by flagged status:',detail.loc[detail.low_logistic_posthoc,['arrays','n_flagged']].to_dict('index'))
print(res.round(6).to_string(index=False))
res.to_csv(here/'v45_posthoc_summary.csv',index=False)
detail.to_csv(here/'v45_qc_overlap_per_mouse.csv')
(here/'v45_audit_inputs.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
