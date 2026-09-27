"""Independent v1.7 boundary check: separate left/right regressions on daily counts."""
from pathlib import Path
import sys,json,importlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
bd=importlib.import_module('18_boundary_discontinuity')
work=Path(__file__).parent
iso=pd.read_parquet(ROOT/'data/reference/country_iso3.parquet').drop_duplicates('country').set_index('country').iso3.to_dict()
iso.update(pd.read_csv(ROOT/'data/reference/country_overrides.csv').set_index('country').iso3.to_dict())
tax=pd.read_csv(ROOT/'data/processed/occupation_taxonomy.csv')
qs={name:set(tax.loc[tax.pantheon_occupation==occ,'qid']) for name,occ in [('actors','ACTOR'),('politicians','POLITICIAN')]}
qs['athletes']=set(tax.loc[tax.domain=='SPORTS','qid'])
counts={k:np.zeros(365,dtype=int) for k in ['total','actors','politicians','jan_total','athletes']}
off=np.r_[0,np.cumsum([31,28,31,30,31,30,31,31,30,31,30])]
cols=['born_jan1','category_primary','month','day','occupations','birth_country','country_source']
for batch in pq.ParquetFile(ROOT/'data/processed/dataset_categorized.parquet').iter_batches(batch_size=100000,columns=cols):
 for r in batch.to_pandas().itertuples(index=False):
  if r.born_jan1 or pd.isna(r.category_primary) or (r.month,r.day)==(2,29):continue
  i=off[r.month-1]+r.day-1;occs=set(r.occupations.split('|'))
  counts['total'][i]+=1
  for name in ('actors','politicians'):counts[name][i]+=bool(occs & qs[name])
  code=iso.get(r.birth_country)
  if r.birth_country in ('Q29999','Q756617') and r.country_source=='place_of_birth':code=None
  if code is not None and code not in ('GBR','JPN'):
   counts['jan_total'][i]+=1;counts['athletes'][i]+=bool(occs & qs['athletes'])

def independent(group,total,t0,bw,degree):
 x=np.arange(-bw,bw);days=(t0-1+x)%365
 keep=total[days]>0
 x=x[keep]/bw;days=days[keep]
 fits=[]
 for side in (x<0,x>=0):
  y=np.c_[group[days[side]],total[days[side]]-group[days[side]]]
  design=np.vander(x[side],degree+1,increasing=True)
  fits.append(sm.GLM(y,design,family=sm.families.Binomial()).fit())
 left,right=fits;delta=right.params[0]-left.params[0]
 phi=max(1.,(left.pearson_chi2+right.pearson_chi2)/(left.df_resid+right.df_resid))
 se=np.sqrt((left.cov_params()[0,0]+right.cov_params()[0,0])*phi)
 lo,hi=np.exp(delta+np.array([-1,1])*1.96*se)
 return {'jump_or':float(np.exp(delta)),'jump_ci_lo':float(lo),'jump_ci_hi':float(hi),'overdispersion':float(phi),'equivalence':'null_confirmed' if lo>1/1.1 and hi<1.1 else ('effect' if lo>1.1 or hi<1/1.1 else 'underpowered')}
base=pd.read_csv(ROOT/'results/tables/boundary_discontinuity.csv')
target={(r.group,r.boundary):r.doy for r in base.itertuples()}
grid=pd.read_csv(ROOT/'results/tables/boundary_spec_grid.csv');results=[]
for r in grid.itertuples():
 key='athletes' if r.group.startswith('athletes') else r.group
 total=counts['jan_total' if key=='athletes' else 'total']
 actual=independent(counts[key],total,target[r.group,r.boundary],r.bandwidth,r.trend_degree)
 expected={k:getattr(r,k) for k in actual}
 matches=all((actual[k]==expected[k] if isinstance(actual[k],str) else round(actual[k],4)==expected[k]) for k in actual)
 results.append({'group':r.group,'boundary':r.boundary,'bw':r.bandwidth,'degree':r.trend_degree,'matches':matches,'actual':actual})
assert all(r['matches'] for r in results)
summary=[]
for (group,boundary),g in grid.groupby(['group','boundary'],sort=False):
 robust='null_confirmed' if (g.equivalence=='null_confirmed').all() else ('effect' if (g.equivalence=='effect').all() else 'spec_sensitive')
 got=base[(base.group==group)&(base.boundary==boundary)].equivalence_all_specs.iloc[0]
 assert robust==got
 assert len(g)==6 and set(zip(g.bandwidth,g.trend_degree))=={(b,d) for b in (20,30,45) for d in (1,2)}
 summary.append({'group':group,'boundary':boundary,'robust_verdict':robust})
# Known piecewise-quadratic log odds, including wraparound and omitted January 1.
synthetic=[]
for t0 in (2,150):
 day=np.arange(1,366);dist=(day-t0+182)%365-182
 eta=-2+.002*dist+.0002*dist**2+(dist>=0)*(.2-.006*dist-.00015*dist**2)
 total=np.full(365,2000);total[0]=0
 hits=np.rint(total/(1+np.exp(-eta))).astype(int)
 doy=np.repeat(day,total);flags=np.concatenate([np.r_[np.ones(h,dtype=bool),np.zeros(n-h,dtype=bool)] for h,n in zip(hits,total)])
 r=bd.local_jump(flags,doy,t0,bw=45,degree=2)
 q=independent(hits,total,t0,45,2)
 assert all(np.isclose(r[k],q[k],rtol=1e-7) for k in r)
 assert abs(np.log(r['jump_or'])-.2)<.002
 assert r['jump_ci_lo']<np.exp(.2)<r['jump_ci_hi']
 synthetic.append({'t0':t0,'true_or':float(np.exp(.2)),'estimate':r})
result={'head':'ad3bf11','independent_method':'Two binomial GLMs, one per side, scaled polynomial basis; intercept contrast and sum covariance with pooled Pearson dispersion','all_42_rows_match':True,'summary':summary,'synthetic':synthetic,'rows':results}
Path(__file__).with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False,indent=2))
