import sys,json
from pathlib import Path
from collections import defaultdict,Counter
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from statsmodels.stats.contingency_tables import StratifiedTable
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from analysis_prep import country_iso3_map,country_continent_map,resolve_country,control_sign_probs,PROXY_ONLY_REALMS
root=str(Path(__file__).resolve().parents[2])+'/'
tax=pd.read_csv(root+'data/processed/occupation_taxonomy.csv')
engineer=set(tax.loc[tax.pantheon_occupation.isin(['ENGINEER','ARCHITECT']),'qid'])
geo=country_iso3_map(); cont=country_continent_map()
aggs={name:defaultdict(lambda:np.zeros(4,dtype=np.int64)) for name in ['internal_all','internal_covered','internal_uncovered']}
coverage_cache={}; realm_counts=Counter(); masked=Counter(); other_diff=0; ext_n=ext_o=0; ext_e=0.
for batch in pq.ParquetFile(root+'data/processed/dataset_categorized.parquet').iter_batches(batch_size=100000,columns=['birth_country','country_source','decade','sign','born_jan1','category_primary','occupations']):
 d=batch.to_pandas(); d=d[~d.born_jan1 & d.category_primary.notna() & d.birth_country.notna()].copy()
 d['iso']=resolve_country(d,geo); d['continent']=resolve_country(d,cont)
 amb=d.birth_country.isin(PROXY_ONLY_REALMS)&d.country_source.eq('place_of_birth')
 assert d.loc[amb,'iso'].isna().all() and d.loc[amb,'continent'].isna().all()
 assert d.loc[~amb,'iso'].equals(d.loc[~amb,'birth_country'].map(geo))
 assert d.loc[~amb,'continent'].equals(d.loc[~amb,'birth_country'].map(cont))
 for (qid,source),n in d[d.birth_country.isin(PROXY_ONLY_REALMS)].groupby(['birth_country','country_source'],observed=True).size().items():realm_counts[f'{qid}:{source}']+=int(n)
 d['target']=d.occupations.fillna('').map(lambda x:bool(engineer.intersection(x.split('|'))))
 d['s']=d.sign.eq('Capricorn'); d['gs']=d.target & d.s
 for iso,dec in d[['iso','decade']].drop_duplicates().itertuples(index=False,name=None):
  if isinstance(iso,str) and (iso,int(dec)) not in coverage_cache:coverage_cache[(iso,int(dec))]=control_sign_probs(iso,int(dec))
 d['covered']=[isinstance(i,str) and coverage_cache.get((i,int(dec))) is not None for i,dec in zip(d.iso,d.decade)]
 for (iso,dec),t in d[d.target&d.covered].groupby(['iso','decade'],observed=True):
  ext_n+=len(t);ext_o+=int(t.s.sum());ext_e+=len(t)*coverage_cache[(iso,int(dec))]['Capricorn']
 for label,part in [('internal_all',d),('internal_covered',d[d.covered]),('internal_uncovered',d[~d.covered])]:
  for key,row in part.groupby(['birth_country','decade'],observed=True).agg(N=('s','size'),S=('s','sum'),G=('target','sum'),A=('gs','sum')).iterrows():aggs[label][key]+=row.to_numpy(dtype=np.int64)
out={'external_covered':{'n':int(ext_n),'or':(ext_o/(ext_n-ext_o))/(ext_e/(ext_n-ext_e))}}
for name,agg in aggs.items():
 tabs=[];eligible=0
 for N,S,G,A in agg.values():
  if G:
   eligible+=G
   if N>G:tabs.append(np.array([[A,G-A],[S-A,N-G-S+A]],float))
 t=np.stack(tabs,axis=2); st=StratifiedTable(t)
 or_explicit=np.sum(t[0,0]*t[1,1]/t.sum(axis=(0,1)))/np.sum(t[0,1]*t[1,0]/t.sum(axis=(0,1)))
 out[name]={'n':int(eligible),'n_informative':int(t[0].sum()),'or':or_explicit,'ci':list(st.oddsratio_pooled_confint())}
pub=pd.read_csv(root+'results/tables/internal_vs_external_matched.csv'); pub=pub[pub.test.eq('battery_Capricorn_2_engineers')].set_index('comparison')
for name,v in out.items():
 assert int(pub.loc[name,'n_group'])==v['n']
 assert abs(pub.loc[name,'or']-v['or'])<1e-12
out['realm_counts']=dict(realm_counts)
print(json.dumps(out,indent=2))
open('/tmp/zodiac_v16_matched_independent.json','w').write(json.dumps(out,indent=2))
