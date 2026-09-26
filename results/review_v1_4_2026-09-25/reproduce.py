import subprocess,os,json,time,pathlib
root=pathlib.Path(__file__).resolve().parents[2]; out=root/'results/review_v1_4_2026-09-25'; work=pathlib.Path('/tmp/zodiac-v14-check-20260925')
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONUNBUFFERED='1'); py='/tmp/zodiac-review-venv/bin/python'
status={}
for name,args,cwd in [('tests',['-m','pytest','-q'],root),('manifest',['src/17_data_manifest.py','--check'],root),('sensitivity',['src/13_sensitivity.py'],work)]:
 start=time.monotonic()
 with (out/(name+'.log')).open('w') as log:
  p=subprocess.run([py,*args],cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
 status[name]={'returncode':p.returncode,'seconds':round(time.monotonic()-start,2)}
 (out/'run_status.json').write_text(json.dumps(status,indent=2))
 print(name,status[name],flush=True)
