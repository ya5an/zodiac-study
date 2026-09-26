import calendar
from collections import Counter
import json
from pathlib import Path
import sys
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from utils import date_to_sign
s=pd.read_parquet(ROOT/'data/processed/seasonal_births.parquet')
iso=pd.read_parquet(ROOT/'data/reference/country_iso3.parquet').set_index('country').iso3.to_dict()
covered=set(zip(s.iso3,s.decade))
result=Counter();unknown=Counter();years=Counter();nocontrol=Counter();smallyears=Counter()
ny=s.groupby(['iso3','decade']).n_years.first().to_dict()
cols=['person','year','month','day','decade','sign','birth_country','country_source','born_jan1','category_primary']
for b in pq.ParquetFile(ROOT/'data/processed/dataset_categorized.parquet').iter_batches(batch_size=100000,columns=cols):
 df=b.to_pandas()
 result['rows']+=len(df)
 for r in df.itertuples(index=False):
  result['invalid_calendar_dates']+=not(1<=r.month<=12 and 1<=r.day<=calendar.monthrange(r.year,r.month)[1])
  result['sign_mismatches']+=r.sign!=date_to_sign(r.month,r.day)
  result['decade_mismatches']+=r.decade!=(r.year//10)*10
  result['jan1_flag_mismatches']+=r.born_jan1!=((r.month,r.day)==(1,1))
  if pd.isna(r.category_primary) or r.born_jan1: continue
  result['analytic_rows']+=1
  code=iso.get(r.birth_country)
  if pd.isna(r.birth_country):result['analytic_missing_country']+=1
  if code is None:unknown[str(r.birth_country)]+=1
  key=(code,r.decade)
  if key in covered:
   result['analytic_with_control']+=1
   years[r.year]+=1
   if ny[key]<5: smallyears[str(key)]+=1
  else:nocontrol[str(key)]+=1
result=dict(result)
result['unknown_iso_top']=unknown.most_common(20)
result['uncontrolled_strata_top']=nocontrol.most_common(20)
result['controlled_sparse_strata_nyears_below5']=smallyears.most_common()
result['controlled_rows_year1990']=years[1990]
out=Path(__file__).with_suffix('.json');out.write_text(json.dumps(result,indent=2)+'\n');print(out.read_text())
