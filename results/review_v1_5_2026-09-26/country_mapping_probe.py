import json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from analysis_prep import country_iso3_map,country_continent_map,control_sign_probs
x=pd.read_parquet(ROOT/'data/processed/dataset_categorized.parquet',filters=[('birth_country','in',['Q55','Q756617'])])
x=x[x.category_primary.notna() & ~x.born_jan1].copy()
isomap,contmap=country_iso3_map(),country_continent_map()
x['iso3']=x.birth_country.map(isomap);x['continent']=x.birth_country.map(contmap)
x['has_control']=[control_sign_probs(c,int(d)) is not None for c,d in zip(x.iso3,x.decade)]
raw=[]
for y,g in x[x.birth_country=='Q756617'].groupby('year'):
 p=ROOT/f'data/raw/qlever_people_{y}.parquet'
 r=pd.read_parquet(p,columns=['person','places_birth'],filters=[('person','in',g.person.tolist())]);raw.append(r)
r=pd.concat(raw).drop_duplicates();d=x.merge(r,on='person',how='left')
tax=pd.read_csv(ROOT/'data/processed/occupation_taxonomy.csv').set_index('qid');occ=tax.pantheon_occupation.to_dict();dom=tax.domain.to_dict()
for label,allowed in [('h2_actor',{'ACTOR'}),('h3_military',{'MILITARY PERSONNEL'}),('h4_music_art',{'MUSICIAN','SINGER','COMPOSER','CONDUCTOR','PAINTER','SCULPTOR','PHOTOGRAPHER'})]:
 d[label]=d.occupations.map(lambda q:bool({occ.get(i) for i in q.split('|')} & allowed))
d['h3_sports']=d.occupations.map(lambda q:'SPORTS' in {dom.get(i) for i in q.split('|')})
cols=['person','name','year','month','day','birth_country','country_source','places_birth','iso3','continent','has_control','h2_actor','h3_sports','h4_music_art']
proofplaces=['Q223','Q545767','Q1992633','Q923319','Q847691']
proof=d[d.places_birth.isin(proofplaces)].copy()
result={'head':'c74a2b1','groups':d.groupby('birth_country').agg(n=('person','size'),with_control=('has_control','sum')).reset_index().to_dict('records'),'sources':d.groupby(['birth_country','country_source']).size().to_dict(),'realm_top_birthplaces':d[d.birth_country=='Q756617'].places_birth.value_counts().head(30).to_dict(),'known_greenland_examples':proof[cols].to_dict('records'),'known_greenland_n':len(proof),'known_faroe_examples':d[d.places_birth=='Q4628'][cols].to_dict('records'),'known_faroe_n':int((d.places_birth=='Q4628').sum()),'known_territory_counts':d[d.places_birth.isin(proofplaces+['Q4628'])].groupby('country_source').size().to_dict(),'known_greenland_h4_n':int(proof.h4_music_art.sum()),'known_greenland_h3sports_n':int(proof.h3_sports.sum()),'citations':['https://um.dk/kina/en/about-denmark/the-realm','https://www.wikidata.org/wiki/Q223','https://www.wikidata.org/wiki/Q545767','https://www.wikidata.org/wiki/Q1992633','https://www.wikidata.org/wiki/Q923319','https://www.wikidata.org/wiki/Q847691','https://www.wikidata.org/wiki/Q4628','https://www.humanfertility.org/File/GetDocumentFree/Docs/DNK/DNKcom.pdf']}
result['sources']={str(k):int(v) for k,v in result['sources'].items()}
Path(__file__).with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['known_greenland_examples','known_faroe_examples']},ensure_ascii=False,indent=2));print(proof[cols].head(35).to_string(index=False))
