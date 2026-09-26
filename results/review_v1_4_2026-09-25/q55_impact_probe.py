from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from analysis_prep import control_sign_probs
from stats_lib import observed_vs_expected, equivalence_verdict

tax=pd.read_csv(ROOT/'data/processed/occupation_taxonomy.csv').set_index('qid')
occ,dom=tax.pantheon_occupation.dropna().to_dict(),tax.domain.dropna().to_dict()
iso=pd.read_parquet(ROOT/'data/reference/country_iso3.parquet').set_index('country').iso3.to_dict()
specs=[('H2_Leo_actors','Leo',{'ACTOR'}),('H3_Aries_military','Aries',{'MILITARY PERSONNEL'}),
       ('H3_Aries_athletes','Aries',None),('H4_Pisces_music_art','Pisces',
       {'MUSICIAN','SINGER','COMPOSER','CONDUCTOR','PAINTER','SCULPTOR','PHOTOGRAPHER'})]

@lru_cache(maxsize=65536)
def flags(qs):
 q=qs.split('|') if qs else []
 occupations={occ.get(v) for v in q}
 return tuple(('SPORTS' in {dom.get(v) for v in q}) if wanted is None else bool(occupations & wanted)
              for name,sign,wanted in specs)

base_n,base_obs,extra_n,extra_obs=Counter(),Counter(),Counter(),Counter()
cols=['birth_country','category_primary','born_jan1','occupations','decade','sign']
for b in pq.ParquetFile(ROOT/'data/processed/dataset_categorized.parquet').iter_batches(batch_size=100000,columns=cols):
 df=b.to_pandas();df=df[df.category_primary.notna() & ~df.born_jan1]
 for r in df.itertuples(index=False):
  if r.birth_country=='Q55': code='NLD';ns,obss=extra_n,extra_obs
  else: code=iso.get(r.birth_country);ns,obss=base_n,base_obs
  if code is None:continue
  if control_sign_probs(code,r.decade) is None:continue
  for k,selected in enumerate(flags(r.occupations or '')):
   if not selected:continue
   key=(k,code,r.decade);ns[key]+=1;obss[key]+=r.sign==specs[k][1]

result=[]
for k,(name,sign,wanted) in enumerate(specs):
 row={'hypothesis':name,'added_q55_people':sum(n for key,n in extra_n.items() if key[0]==k)}
 for scenario,ns,obss in [('current',base_n,base_obs),('with_q55_nld',base_n+extra_n,base_obs+extra_obs)]:
  strata=[{'n':n,'obs':obss[key],'p':float(control_sign_probs(key[1],key[2])[sign])}
          for key,n in sorted(ns.items()) if key[0]==k]
  out=observed_vs_expected(strata)
  out['equivalence_verdict']=equivalence_verdict(out['or_ci_lo'],out['or_ci_hi'])
  row[scenario]=out
 result.append(row)
out=Path(__file__).with_suffix('.json');out.write_text(json.dumps(result,indent=2)+'\n');print(out.read_text())
