from track import *
# Hand clicks on unannotated, contrast-enhanced 320x280 crops at (600,200).
marks={60:[[94,53],[83,70],[196,55],[204,73]],72:[[77,56],[63,77],[203,58],[212,79]],84:[[77,73],[60,97],[227,76],[237,101]],96:[[99,109],[80,137],[262,114],[273,141]]}
bolts=np.array([[-45.83,36.54],[-55.93,20.06],[45.37,38.38],[55.54,21.59]])
for path in ['full.json','live.json']:
    e=[]
    for i,a in marks.items():
        p=np.array(json.load(open(path))[i]['pts'] if path=='full.json' else json.load(open(path))['frames'][i]['points'])
        H=cv.findHomography(XYZ[:6,:2],p[:6])[0]
        xy=cv.perspectiveTransform(bolts[None],H)[0]
        err=xy-a-[600,200]
        print(path,i,err.round(1).tolist())
        e.extend(np.linalg.norm(err[[1,3]],axis=1))
    print(np.median(e),np.max(e))
