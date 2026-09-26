import sys,json
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from statsmodels.stats.contingency_tables import StratifiedTable
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from analysis_prep import country_iso3_map,control_sign_probs
root=str(Path(__file__).resolve().parents[2])+'/'
tax=pd.read_csv(root+'data/processed/occupation_taxonomy.csv')
engineer=set(tax.loc[tax.pantheon_occupation.isin(['ENGINEER','ARCHITECT']),'qid'])
geo=country_iso3_map().to_dict()
agg=defaultdict(lambda:np.zeros(4,dtype=np.int64))
for batch in pq.ParquetFile(root+'data/processed/dataset_categorized.parquet').iter_batches(batch_size=100000,columns=['birth_country','decade','sign','born_jan1','category_primary','occupations']):
 d=batch.to_pandas(); d=d[~d.born_jan1 & d.category_primary.notna() & d.birth_country.notna()].copy()
 d['target']=d.occupations.fillna('').map(lambda x:bool(engineer.intersection(x.split('|'))))
 d['s']=d.sign.eq('Capricorn'); d['gs']=d.target & d.s
 for key,row in d.groupby(['birth_country','decade'],observed=True).agg(N=('s','size'),S=('s','sum'),G=('target','sum'),A=('gs','sum')).iterrows():agg[key]+=row.to_numpy(dtype=np.int64)
parts={'internal_covered':[],'internal_uncovered':[],'internal_all':[]}; eligible={k:0 for k in parts}; ext_n=ext_o=0; ext_e=0.
for (qid,dec),(N,S,G,A) in agg.items():
 p=control_sign_probs(geo.get(qid),int(dec)) if geo.get(qid) else None
 if G:
  eligible['internal_all']+=G
  eligible['internal_covered' if p is not None else 'internal_uncovered']+=G
  if p is not None: ext_n+=G;ext_o+=A;ext_e+=G*p['Capricorn']
  if N>G:
   arr=np.array([[A,G-A],[S-A,N-G-S+A]],float)
   parts['internal_all'].append(arr)
   parts['internal_covered' if p is not None else 'internal_uncovered'].append(arr)
out={'external_covered':{'n':int(ext_n),'or':(ext_o/(ext_n-ext_o))/(ext_e/(ext_n-ext_e))}}
for name,tabs in parts.items():
 t=np.stack(tabs,axis=2); st=StratifiedTable(t)
 # Independently explicit MH odds ratio, rather than source mh_internal.
 or_explicit=np.sum(t[0,0]*t[1,1]/t.sum(axis=(0,1)))/np.sum(t[0,1]*t[1,0]/t.sum(axis=(0,1)))
 out[name]={'n':int(eligible[name]),'n_informative':int(t[0].sum()),'or':or_explicit,'ci':list(st.oddsratio_pooled_confint())}
pub=pd.read_csv(root+'results/tables/internal_vs_external_matched.csv'); pub=pub[pub.test.eq('battery_Capricorn_2_engineers')].set_index('comparison')
for name,v in out.items():
 assert int(pub.loc[name,'n_group'])==v['n']
 assert abs(pub.loc[name,'or']-v['or'])<1e-12
print(json.dumps(out,indent=2))
open('/tmp/zodiac_v15_matched_independent.json','w').write(json.dumps(out,indent=2))
