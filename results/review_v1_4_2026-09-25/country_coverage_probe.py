import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
iso=pd.read_parquet(ROOT/'data/reference/country_iso3.parquet')
cont=pd.read_parquet(ROOT/'data/reference/country_continent.parquet')
s=pd.read_parquet(ROOT/'data/processed/seasonal_births.parquet')
df=pd.read_parquet(ROOT/'data/processed/dataset_categorized.parquet',
    columns=['birth_country','category_primary','country_source','born_jan1','occupations','decade','sign'],
    filters=[('birth_country','in',['Q55','Q29999'])])
df=df[df.category_primary.notna() & ~df.born_jan1].copy()
tax=pd.read_csv(ROOT/'data/processed/occupation_taxonomy.csv').set_index('qid')
occ,dom=tax.pantheon_occupation.to_dict(),tax.domain.to_dict()
rows=[]
for country,g in df.groupby('birth_country'):
    counts={'country':country,'n':len(g),'country_sources':g.country_source.value_counts().to_dict()}
    for label, occupations in [
      ('h2_actor',{'ACTOR'}),('h3_military',{'MILITARY PERSONNEL'}),
      ('h4_music_art',{'MUSICIAN','SINGER','COMPOSER','CONDUCTOR','PAINTER','SCULPTOR','PHOTOGRAPHER'})]:
      counts[label]=int(g.occupations.map(lambda qs: bool({occ.get(q) for q in qs.split('|')} & occupations)).sum())
    counts['h3_sports']=int(g.occupations.map(lambda qs:'SPORTS' in {dom.get(q) for q in qs.split('|')}).sum())
    rows.append(counts)
result={
 'iso_rows':iso[iso.country.isin(['Q55','Q29999'])].to_dict('records'),
 'continent_rows':cont[cont.country.isin(['Q55','Q29999'])].to_dict('records'),
 'nld_control_decades':sorted(s.loc[s.iso3=='NLD','decade'].unique().tolist()),
 'affected_groups':rows,
 'source_entities':['https://www.wikidata.org/wiki/Q55','https://www.wikidata.org/wiki/Q29999'],
 'interpretation':'Q55 has no ISO mapping, hence excluded from external-control tests although NLD control exists for all analytical decades. Q29999 is retained, predominantly through citizenship proxies.'}
out=Path(__file__).with_suffix('.json');out.write_text(json.dumps(result,indent=2)+'\n');print(out.read_text())
