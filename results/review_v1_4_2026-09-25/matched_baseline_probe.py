from pathlib import Path
import sys,json
import numpy as np,pandas as pd,pyarrow.parquet as pq
from statsmodels.stats.contingency_tables import StratifiedTable
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from analysis_prep import control_sign_probs
from stats_lib import observed_vs_expected,offset_logit_or
T=pd.read_csv(ROOT/'data/processed/occupation_taxonomy.csv')
iso=pd.read_parquet(ROOT/'data/reference/country_iso3.parquet').drop_duplicates('country').set_index('country').iso3
specs={'engineers':(['ENGINEER','ARCHITECT'],'Capricorn'),'h4':(['MUSICIAN','SINGER','COMPOSER','CONDUCTOR','PAINTER','SCULPTOR','PHOTOGRAPHER'],'Pisces'),'actors':(['ACTOR'],'Leo')}
parts={k:[] for k in specs}
patterns={k:r'(?:^|\|)(?:'+'|'.join(T.loc[T.pantheon_occupation.isin(occs),'qid'])+r')(?:\||$)' for k,(occs,sg) in specs.items()}
cols=['occupations','sign','birth_country','decade','category_primary','born_jan1']
for batch in pq.ParquetFile(ROOT/'data/processed/dataset_categorized.parquet').iter_batches(batch_size=100000,columns=cols):
 d=batch.to_pandas();d=d[d.category_primary.notna() & ~d.born_jan1 & d.birth_country.notna()].copy()
 for k,(_,sg) in specs.items():
  g=d.occupations.fillna('').str.contains(patterns[k],regex=True);s=d.sign.eq(sg)
  x=pd.DataFrame({'country':d.birth_country,'decade':d.decade,'N':1,'S':s.astype(int),'ng':g.astype(int),'og':(s&g).astype(int)})
  parts[k].append(x.groupby(['country','decade'],observed=True)[['N','S','ng','og']].sum())

def mh(x):
 a=x.og.to_numpy(float);b=x.ng.to_numpy(float)-a;c=x.S.to_numpy(float)-a;d=x.N.to_numpy(float)-a-b-c
 keep=(a+b>0)&(c+d>0);st=StratifiedTable(np.stack([np.stack([a[keep],b[keep]]),np.stack([c[keep],d[keep]])]))
 lo,hi=st.oddsratio_pooled_confint();return {'n_group':int(x.ng.sum()),'OR':float(st.oddsratio_pooled),'CI':[float(lo),float(hi)],'p':float(st.test_null_odds().pvalue)}
result={}
for k,(_,sg) in specs.items():
 x=pd.concat(parts[k]).groupby(['country','decade'],observed=True).sum().reset_index();x['iso3']=x.country.map(iso)
 x['pc']=[(lambda p:None if p is None else float(p[sg]))(control_sign_probs(i,int(y))) for i,y in zip(x.iso3,x.decade)]
 covered=x[x.pc.notna()].copy();no=x[x.pc.isna()].copy();cs=covered[covered.ng>0]
 ext=[{'n':int(r.ng),'obs':int(r.og),'p':float(r.pc)} for r in cs.itertuples()]
 result[k]={'all_internal':mh(x),'matched_internal':mh(covered),'uncovered_internal':mh(no),'matched_external_pooled':observed_vs_expected(ext),'matched_external_offset':offset_logit_or(ext)}
print(json.dumps(result,indent=2));Path('/tmp/zodiac_matched_baseline_probe.json').write_text(json.dumps(result,indent=2))
