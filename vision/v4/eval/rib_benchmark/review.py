from score import *
runs=preds('benchmark')
pred=np.array([[r['points'] if r['points'] is not None else np.full((7,2),np.nan) for r in run] for run in runs])
shared=np.isfinite(pred).all((0,2,3))
cam=np.array(cad['front_fastener_holes'])[[10,9,1,2],:2].copy()
bolts=np.array([r['bolts'] for r in rows])
print('missing',np.where(~shared))
with open(D/'paired.csv','w') as f:
 w=csv.writer(f);w.writerow('split N model center_med center_p95 outer_med outer_p95 width_bias bolt_med'.split())
 for title,idx in [('A',good&shared),('all',shared),('B',~good&shared),('late',shared&(np.arange(108)>=60))]:
  for model,p in zip(['V3-RT','V4','V4-fixed'],pred):
   err=np.linalg.norm(p[idx]-gt[idx],axis=2)
   projected=np.array([c.perspectiveTransform(cam[None],c.findHomography(hexagon,pt[:6])[0])[0] for pt in p[idx]])
   w.writerow([title,idx.sum(),model,*np.round([*np.percentile(err[:,6],[50,95]),*np.percentile(np.median(err[:,:6],axis=1),[50,95]),np.median(np.ptp(p[idx,:6,0],axis=1)-np.ptp(gt[idx,:6,0],axis=1)),np.median(np.linalg.norm(projected-bolts[idx],axis=2))],2)])
out=c.VideoWriter(str(D/'compare.avi'),c.VideoWriter_fourcc(*'MJPG'),30,(1440,500));sheet=[]
for i,im in enumerate(ims):
 tiles=[]
 for name,p,col in zip(['V3 realtime','V4 original','V4 fixed'],pred[:,i],[(255,180,40),(0,170,255),(50,245,100)]):
  x,y=np.rint(gt[i,6]).astype(int);y=int(np.clip(y,160,im.shape[0]-160));tile=c.resize(im[y-160:y+160,x-160:x+160],(480,480))
  tile=c.copyMakeBorder(tile[20:],40,0,0,0,c.BORDER_CONSTANT)
  for points,color in [(gt[i],(245,70,255)),(p,col)]:
   if not np.isfinite(points).all():continue
   q=np.int32(np.rint((points-[x,y])*1.5+[240.25,260.25]))
   c.polylines(tile,[q[:6]],True,color,2,c.LINE_AA);c.drawMarker(tile,q[6],color,c.MARKER_CROSS,17,2)
  c.putText(tile,f"{name}   #{i}  {'A' if good[i] else 'B'}",(15,28),0,.7,col,2,c.LINE_AA);tiles.append(tile)
 pair=np.hstack(tiles);out.write(pair)
 if i in [12,48,96]:sheet.append(pair)
out.release();c.imwrite(str(D/'review.jpg'),c.resize(np.vstack(sheet),(1008,1050)))
