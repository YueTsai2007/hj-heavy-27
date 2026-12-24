import numpy as np,shutil
from pathlib import Path
Path('isolated').mkdir(exist_ok=True)
shutil.copyfile('lights.json','isolated/lights.json')
d=dict(np.load('scene.npz'))
a=d['0'].reshape(-1,3,9)
xyz=a[:,:,:3]
a=a[((xyz>[-.25,-.14,-.38])&(xyz<[.25,.56,.39])).all((1,2))]
d['0']=a.reshape(-1,9)
np.savez('isolated/scene.npz',**d)
