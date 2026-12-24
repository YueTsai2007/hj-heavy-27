from ribs import *
import hashlib
# Manually picked upper screw pairs and lower rim endpoints in 300px review crops.
controls=np.array([
[95,91,81,110,223,96,235,119,95,240,205,246],
[92,85,79,108,224,91,236,115,96,240,205,244],
[89,88,76,109,217,94,228,116,94,238,199,242],
[93,88,80,111,223,94,233,116,94,240,198,244],
[94,87,80,110,225,91,236,115,94,239,201,244],
[92,86,78,110,228,90,239,115,93,239,202,243],
[92,88,76,112,229,93,240,117,95,240,201,244],
[89,86,75,111,232,90,242,114,90,239,201,242],
[90,88,74,113,232,91,243,115,90,239,200,241],
[85,86,70,113,236,89,246,114,86,238,199,240],
[89,90,73,115,237,95,247,119,88,241,200,243],
[88,86,71,111,237,92,247,116,85,235,199,239],
[89,86,72,112,235,93,245,117,85,235,198,240]])
bolts=np.array(cad['front_fastener_holes'])[[10,9,1,2],:2]
def proj(H,p):return c.perspectiveTransform(np.float64(p)[None],H)[0]
def plane(i,a,h):
 guess=np.array([np.interp(i,list(anchors),u) for u in controls.T]).reshape(-1,2)
 peaks=[];errors=[]
 dog=c.GaussianBlur(a,(5,5),1)-c.GaussianBlur(a,(19,19),4)
 for x,y in np.rint(guess[:4]).astype(int):
  roi=dog[y-6:y+7,x-6:x+7];Y,X=np.mgrid[-6:7,-6:7]
  weights=np.maximum(roi-0.45*roi.max(),0)**2*np.exp(-(X*X+Y*Y)/25)
  weights*=((h[y-6:y+7,x-6:x+7]==0)&(a[y-6:y+7,x-6:x+7]<220))
  ok=weights.sum()>0 and roi.max()>8
  peaks.append([x,y]+np.array([(X*weights).sum(),(Y*weights).sum()])/max(weights.sum(),1) if ok else [x,y])
  errors.append(not ok)
 peaks=np.array(peaks)
 top=[]
 for x in range(130,191,5):
  yy=40+np.argmax(a[38:72,x]-a[42:76,x])
  if a[yy-2,x]-a[yy+2,x]>38:top.append([x,yy])
 top=np.array(top)
 def solve(bottom,omit=None):
  def H(v):return np.array([[v[0],v[1],v[2]],[v[3],v[4],v[5]],[v[6]/100,v[7]/100,1.]])
  def cost(v):
   M=H(v);p=proj(M,hexagon);b=proj(M,bolts)-peaks
   if omit is not None:b[omit]=0
   dy=top[:,1]-np.interp(top[:,0],p[1:3,0],p[1:3,1])
   return np.r_[b.ravel()/2,dy/5,((p[[5,4]]-bottom)/[9,5]).ravel(),v[6:]/.13,(v[0]+v[4])/.24,(v[1]-v[3])/.23]
  return H(least_squares(cost,[1.5,0,155,0,-1.5,150,0,0],loss='soft_l1').x)
 M=solve(guess[4:]);p=proj(M,hexagon)
 deviations=[np.linalg.norm(proj(solve(guess[4:],k),hexagon)-p,axis=1) for k in range(4)]
 for sign in [-1,1]:
  deviations.append(np.linalg.norm(proj(solve(guess[4:]+sign*np.array([7,4])),hexagon)-p,axis=1))
 return M,p,peaks,np.max(deviations,0),sum(errors),np.linalg.norm(proj(M,bolts)-peaks,axis=1)
rows=[];tiles=[]
for i in range(108):
 a,h=patch(i);M,p,peaks,sens,miss,err=plane(i,a,h)
 center,N,ds,q=ribfit(a,h)
 variants=[ribfit(a,h,j)[0] for j in [-1,1]]
 for k in range(3):
  keep=np.arange(3)!=k
  variants.append(150+np.linalg.solve(N[keep],ds[keep]))
 s=A[i][0,0];unc=np.max(np.linalg.norm(variants-center,axis=1))*s
 gap=np.linalg.norm(center-proj(M,[[0,0]])[0])*s
 pts=proj(A[i],np.vstack([p,center]))
 good=min(q)>=8 and unc<=5 and gap<=6 and not miss and max(err)*s<=4 and max(sens)*s<=9
 rows.append(dict(frame=i,points=pts.tolist(),bolts=proj(A[i],peaks).tolist(),rib_support=q,weak_bolts=miss,center_sensitivity=unc,corner_sensitivity=(sens*s).tolist(),cad_gap=gap,bolt_max_error=max(err)*s,primary=bool(good),rib_normals=N.tolist(),rib_offsets=ds.tolist(),crop_to_image=A[i].tolist()))
 tile=c.cvtColor(np.uint8(np.clip((a/65)**.65*200,0,255)),c.COLOR_GRAY2BGR)
 c.polylines(tile,[np.int32(p.round())],True,(0,210,255),1,c.LINE_AA)
 for u in peaks:c.circle(tile,tuple(np.int32(u)),4,(255,130,30),1)
 for n,d,t in zip(N,ds,angles):
  start=150+n*d/(n@n);u=np.array([np.cos(t),np.sin(t)]);u-=n*(u@n)/(n@n)
  c.line(tile,tuple(np.int32(start)),tuple(np.int32(start+68*u)),(70,250,80),1,c.LINE_AA)
 c.drawMarker(tile,tuple(np.int32(center)),(255,0,255),c.MARKER_CROSS,13,2)
 c.putText(tile,str(i)+(' A' if good else ' B'),(6,22),0,.65,(0,255,255),2);tiles.append(tile)
for k in range(0,108,12):c.imwrite(str(D/f'sheet{k:03}.jpg'),np.vstack([np.hstack(tiles[j:j+4]) for j in range(k,k+12,4)]))
c.imwrite(str(D/'overview.jpg'),np.vstack([np.hstack(tiles[j:j+36:9]) for j in (0,36,72)]))
(D/'labels.json').write_text(json.dumps(rows,indent=1))
print(sum(r['primary'] for r in rows))
for k in ['center_sensitivity','cad_gap','bolt_max_error','corner_sensitivity','weak_bolts']:print(k,np.percentile([r[k] for r in rows],[50,90,100]))
