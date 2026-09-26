import json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from analysis_prep import country_iso3_map,country_continent_map,control_sign_probs,resolve_country
x=pd.read_parquet(ROOT/'data/processed/dataset_categorized.parquet',filters=[('birth_country','in',['Q55','Q29999','Q35','Q756617'])])
x=x[x.category_primary.notna() & ~x.born_jan1].copy()
iso,cont=country_iso3_map(),country_continent_map()
x['iso3']=resolve_country(x,iso);x['continent']=resolve_country(x,cont)
x['had_iso']=x.birth_country.map(iso).notna()
x['has_iso']=x.iso3.notna();x['has_continent']=x.continent.notna()
x['has_control']=[control_sign_probs(c,int(d)) is not None for c,d in zip(x.iso3,x.decade)]
old=json.loads((ROOT/'results/review_v1_5_2026-09-26/country_mapping_probe.json').read_text())
ids=[r['person'] for r in old['known_greenland_examples']+old['known_faroe_examples']]
proof=x[x.person.isin(ids)].copy()
assert len(proof)==82
assert proof.iso3.isna().all() and proof.continent.isna().all() and not proof.has_control.any()
realmbirth=x[x.birth_country.isin(['Q29999','Q756617']) & (x.country_source=='place_of_birth')]
assert realmbirth.iso3.isna().all() and realmbirth.continent.isna().all()
assert x.loc[x.birth_country=='Q55','iso3'].eq('NLD').all()
raw=[]
for y,g in x[x.birth_country=='Q55'].groupby('year'):
 raw.append(pd.read_parquet(ROOT/f'data/raw/qlever_people_{y}.parquet',columns=['person','places_birth'],filters=[('person','in',g.person.tolist())]))
r=pd.concat(raw).drop_duplicates();nld=x[x.birth_country=='Q55'].merge(r,on='person',how='left')
carib=nld[nld.places_birth.isin(['Q25396','Q25528','Q26180','Q65433949','Q19713197','Q14210244'])].copy()
result={'head':'48aa626','groups':x.groupby(['birth_country','country_source']).agg(n=('person','size'),had_iso=('had_iso','sum'),has_iso=('has_iso','sum'),has_continent=('has_continent','sum'),with_control=('has_control','sum')).reset_index().to_dict('records'),'former_bad_cases':{'n':len(proof),'remaining_iso':int(proof.has_iso.sum()),'remaining_continent':int(proof.has_continent.sum()),'remaining_control':int(proof.has_control.sum())},'q55_top_places':nld.places_birth.value_counts().head(60).to_dict(),'known_bad_persons':ids,'caribbean_q55_count':len(carib),'caribbean_q55_places':carib.places_birth.value_counts().to_dict(),'caribbean_q55_examples':carib[['person','name','places_birth','iso3','continent','has_control']].to_dict('records'),'country_source_schema_verified':['place_of_birth','citizenship_proxy','missing'],'resolver_callsites':['src/analysis_prep.py:74','src/06_analysis_robustness.py:37','src/15_julian_spotcheck.py:112']}
Path('/tmp/v16_country_mapping_probe.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['q55_top_places','known_bad_persons','caribbean_q55_examples']},ensure_ascii=False,indent=2))
