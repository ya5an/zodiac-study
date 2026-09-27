import json,sys,importlib
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from stats_lib import homogeneous_association,pairwise_log_or,equivalence_verdict
from utils import SIGNS
p=importlib.import_module('05_analysis_primary')
root=Path(__file__).resolve().parents[2]
d=pd.read_parquet(root/'data/processed/dataset_categorized.parquet',columns=['birth_country','decade','category_primary','born_jan1','sign'])
d=d[d.category_primary.notna()&~d.born_jan1]
sub,cats=p.h1_subset(d)
g=sub.groupby(['birth_country','decade'])
ids=g.ngroup().to_numpy()
keys=list(g.groups.keys())
# Explicit association of every row's id with that key, independently of iteration order.
unique=sub[['birth_country','decade']].copy(); unique['id']=ids
unique=unique.drop_duplicates().sort_values('id')
actual=list(unique[['birth_country','decade']].itertuples(index=False,name=None))
assert keys==actual
countries=pd.factorize(pd.Series(keys).str[0])[0]
by_country=[np.flatnonzero(countries==k) for k in range(countries.max()+1)]
T=np.zeros((len(SIGNS),len(cats),len(keys)))
np.add.at(T,(pd.Categorical(sub.sign,categories=SIGNS).codes,pd.Categorical(sub.category_primary,categories=cats).codes,ids),1)
base=homogeneous_association(T); est,pairs=pairwise_log_or(base['beta'])
rng=np.random.default_rng(6721)
errors=[]
for _ in range(3):
 picks=rng.integers(len(by_country),size=len(by_country))
 selected=np.concatenate([by_country[k] for k in picks])
 # Replicated cluster columns must equal original columns with sampled cluster multiplicity.
 weights=np.bincount(picks,minlength=len(by_country))[countries]
 doubled=homogeneous_association(T[:,:,selected])['beta']
 weighted=homogeneous_association(T*weights[None,None,:])['beta']
 errors.append(float(abs(pairwise_log_or(doubled)[0]-pairwise_log_or(weighted)[0]).max()))
 assert errors[-1]<1e-8
pub=pd.read_csv(root/'results/tables/h1_multinomial.csv')
for pref,verdict in [('sim','equivalence'),('cluster','equivalence_cluster')]:
 assert np.allclose(np.log(pub[f'{pref}_ci_lo'])+np.log(pub[f'{pref}_ci_hi']),2*np.log(pub.cond_or),atol=1e-13)
 assert [equivalence_verdict(a,b) for a,b in zip(pub[f'{pref}_ci_lo'],pub[f'{pref}_ci_hi'])]==pub[verdict].tolist()
assert (pub.cond_or>=1).all()
manual={}
for j,(s,t,c,d) in enumerate(pairs):
 a,b=SIGNS[s],SIGNS[t]; v=np.exp(est[j])
 if v<1:a,b=b,a;v=1/v
 manual[(a,b,cats[c],cats[d])]=v
max_point_error=max(abs(manual[(r.sign_a,r.sign_b,r.category_a,r.category_b)]-r.cond_or) for r in pub.itertuples())
assert max_point_error<1e-12
out={'n':len(sub),'strata':len(keys),'countries':len(by_country),'ngroup_keys_equal':True,'cluster_replication_vs_weighting_max_logor_differences':errors,'point_or_max_difference':max_point_error,'model_verdicts':pub.equivalence.value_counts().to_dict(),'cluster_verdicts':pub.equivalence_cluster.value_counts().to_dict(),'all_ci_symmetric_in_log_or_and_verdicts_correct':True}
print(json.dumps(out,indent=2))
(Path.home()/'.local/share/zodiac-study/review-work/tmp/s6_v17_probe.json').write_text(json.dumps(out,indent=2))
