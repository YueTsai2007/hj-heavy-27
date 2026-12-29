"""Additional confidence labels, never change measured poses."""
from spatial69 import *
def grade(panel,consistent,score,margin):
 if consistent and margin>-.10:return 'corroborated'
 if consistent:return 'conflict'
 if panel and score>3 and margin>.10:return 'visual_only'
 return 'unverified'
def run(k):
 a=read(k,'68-final.csv.gz');x=read(k,'69-spatial.csv.gz')
 states=list(csv.DictReader(gzip.open(k+'68-final.csv.gz','rt')))
 refs=read(k,'68-held.csv.gz'); mapping={int(r[0]):r for r in x}
 with gzip.open(k+'68-guarddrift.csv.gz','rt') as f:
  pressure={(int(r['frame']),r['test']):r for r in csv.DictReader(f)}
 counts=np.zeros((5,3),int);labels=[]
 with gzip.open(k+'69.csv.gz','wt') as out:
  w=csv.writer(out);w.writerow(['frame','v68','evidence','contrast','margin'])
  for i,p in enumerate(a):
   state=states[i]['panel']
   if i not in mapping:
    assert state=='lost'
    w.writerow([i,state,'lost','','']);labels.append('lost');continue
   r=mapping[i];label=grade(p[9]>.65 and p[10]>0,state=='consistent',*r[1:3])
   labels.append(label);w.writerow([i,state,label,*r[1:3]])
   for j,key in enumerate(['clean','dx','dy','scale','roll']):
    if (i,key) not in pressure:continue
    b=pressure[i,key];old=int(b['both'])
    flag=grade(int(b['panel']),old,*r[1+j*2:3+j*2])
    counts[j]+=[old,flag=='corroborated',flag=='visual_only']
 print(k,'controls [base,corroborated,visual_only]',counts.tolist())
 for label in ['corroborated','conflict','visual_only','unverified']:
  sel=np.where(np.array(labels)==label)[0];e=refs[np.isin(refs[:,0],sel),3]
  print(label,len(sel),'held',len(e),np.percentile(e,[50,95]).round(3) if len(e) else '-')
if __name__=='__main__':
 for k in ['f9e','09d']:run(k)
