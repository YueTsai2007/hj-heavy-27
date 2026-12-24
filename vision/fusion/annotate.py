"""Collect independent manual labels. No model coordinates are prefilled."""
import cv2 as cv,numpy as np,json,sys
from pathlib import Path

def selection(tag):
    limits={'f9e':[(275,339),(345,455),(462,509),(514,559)],'09d':[(375,590),(620,1020),(1060,1390),(1430,1819)]}
    negative={'f9e':[(0,55),(62,117),(124,189),(571,602)],'09d':[(1920,2280),(2320,2700),(2750,3180),(3200,3699)]}
    for typ,groups,counts in [('candidate',limits,[30]*4),('background',negative,[13,12,13,12])]:
        for (a,b),split,count in zip(groups[tag],['train','train','val','test'],counts):
            for i in np.linspace(a,b,count).round().astype(int):
                yield dict(tag=tag,frame=int(i),split=split,group=typ,reviewed=False)
def intersect(lines):
    corners=[]
    for a,b in zip(lines[-1:]+lines[:-1],lines):
        if a is None or b is None:corners.append(None);continue
        q=np.cross(a,b)
        corners.append((q[:2]/q[2]).tolist() if abs(q[2])>1e-5 else None)
    return corners
def review(video,tag):
    path=Path(tag+'_review.json')
    rows=json.loads(path.read_text()) if path.exists() else list(selection(tag))
    cap=cv.VideoCapture(video)
    cv.namedWindow('review',cv.WINDOW_NORMAL)
    for row in rows:
        if row['reviewed']:continue
        cap.set(1,row['frame'])
        ok,im=cap.read();assert ok
        clicks=[]
        cv.setMouseCallback('review',lambda e,x,y,flags,param:clicks.append((x,y)) if e==cv.EVENT_LBUTTONDOWN and len(clicks)<13 else None)
        while True:
            a=im.copy()
            for p in clicks:
                if p:cv.circle(a,p,3,(0,230,255),-1)
            cv.putText(a,f"frame {row['frame']} | {len(clicks)}/13 | u undo, x invisible, n absent, s save, q quit",(8,22),0,.55,(125,255,255),1)
            cv.imshow('review',a)
            k=cv.waitKey(25)&255
            if k==ord('q'):return
            if k==ord('u') and clicks:clicks.pop()
            if k==ord('x') and len(clicks)<13:clicks.append(None)
            if k==ord('n'):row.update(reviewed=True,absent=True);break
            if k==ord('s') and len(clicks)==13:
                lines=[np.cross([*u,1],[*v,1]) if u and v else None for u,v in zip(clicks[:12:2],clicks[1:12:2])]
                row.update(reviewed=True,absent=False,points=intersect(lines)+[clicks[12]],clicks=clicks);break
        path.write_text(json.dumps(rows))
if __name__=='__main__':
    if len(sys.argv)>1:review(sys.argv[1],Path(sys.argv[1]).stem[:3])
    else:Path('selection.json').write_text(json.dumps([r for t in ['f9e','09d'] for r in selection(t)]))
