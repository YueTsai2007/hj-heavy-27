from pathlib import Path
from zipfile import ZipFile
with ZipFile('V68.zip','w',8,compresslevel=7) as z:
 for name in ['cad37.json','audit68.jpg','README68.md','inlay62.py','inlay63.py','joint64.py','dense65.py','combined65.py','scale65.py','dimensions66.py','extent66.py','rotation66.py','pose66.py','verify66.py','hex66.py','local67.py','strict67.py','flow67.py']:
  z.write(name)
 for pat in ['*68.py','*68.txt','*68-final.csv.gz','*68-held.csv.gz','*68-rebuilt.csv.gz','*67-local.csv.gz','*67-strict.csv.gz','*66-retry.csv','*66-trace.csv.gz','*66-phase?.csv.gz','*65-combined.csv.gz','*64.csv.gz','f9eG.csv','09dG.csv','recttemplate68.csv']:
  for p in Path('.').glob(pat):z.write(p)
with ZipFile('V68.zip') as z:assert z.testzip()==None;print(len(z.namelist()))
