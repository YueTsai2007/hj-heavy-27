import cv2 as cv,numpy as np,json,hashlib
from pathlib import Path
from station_mesh import StationMesh
cv.setNumThreads(1)
root=Path('model')
land=json.loads((root/'visual_landmarks.json').read_text())
hex3=np.array(land['front_hex_corners']+[[0.,0.,0.]])
def extract():
    z=np.load(root/'front.npy')
    _,l,stats,c=cv.connectedComponentsWithStats((z<-1).astype('uint8'))
    recess=[];holes=[];centers=[]
    for i,area in enumerate(stats[:,4]):
        xy=(c[i]-360)*[.25,-.25]
        if 180<area<260:holes.append([*xy,0.])
        if 30000<area<50000:
            centers.append([*xy,np.median(z[l==i]).item()])
            line=cv.findContours(np.uint8(l==i),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0][0][:,0]
            recess.append(np.c_[(line[::4]-360)*[.25,-.25],np.full(len(line[::4]),-1.)].tolist())
    assert len(recess)==3 and len(holes)==12
    geo=dict(unit='mm',source_hash=hashlib.sha256((root/'mining_station_blue_local.glb').read_bytes()).hexdigest(),outer_virtual=hex3[:6].tolist(),recess_centers=centers,recess=recess,holes=holes,origin_offset_xy=np.mean(centers,axis=0)[:2].tolist())
    (root/'features.json').write_text(json.dumps(geo,indent=1))
    print(centers,geo['origin_offset_xy'])
def features():
    j=json.loads((root/'features.json').read_text())
    return [np.array(r) for r in j['recess']],np.array(j['holes'])
def project(x,r,t,k):
    return cv.projectPoints(np.asarray(x,float),r,t,k,None)[0][:,0]
def visible(x,r,t,k,depth):
    uv=project(x,r,t,k)
    a,b=np.floor(uv).astype(int).T
    ok=(a>=0)&(b>=0)&(a<depth.shape[1])&(b<depth.shape[0])
    z=(x@cv.Rodrigues(r)[0].T+t)[:,2]
    ok[ok]=abs(z[ok]*depth[b[ok],a[ok]]-1)*z[ok]<6
    return uv,ok
def audit():
    regions,holes=features()
    rows=[];tiles=[]
    for v in json.load(open('views/truth.json')):
        i=v['index'];T=np.array(v['T']);K=np.array(v['K'],float)
        r=cv.Rodrigues(T[:3,:3])[0].ravel();t=T[:3,3]
        img=cv.imread(f'views/view{i}.png')
        mesh=StationMesh({j+1:np.eye(4) for j in range(v['units'])})
        depth=mesh.render(img.shape[:2],r,t,K).inverse_depth
        e=np.linalg.norm(project(hex3,r,t,K)-v['uv'],axis=1)
        field=cv.distanceTransform(255-cv.Canny(cv.cvtColor(img,6),12,30),cv.DIST_L2,5)
        d=[]
        for pts in regions+[holes]:
            uv,vis=visible(pts,r,t,K,depth)
            for a,b in np.int32(uv[vis]):
                if pts is not holes:d.append(float(field[b,a]))
                cv.circle(img,(a,b),1 if pts is not holes else 2,(30,245,105) if pts is not holes else (0,210,255),-1,16)
        row=dict(view=i,projection_max_px=float(e.max()),visible_samples=len(d),edge_median_px=float(np.median(d)),edge_p90_px=float(np.percentile(d,90)))
        print(row);rows.append(row)
        cv.imwrite(f'views/overlay{i}.jpg',img)
        tiles.append(cv.resize(img[90:450,180:540],(300,300)))
    cv.imwrite('projection.jpg',np.vstack([np.hstack(tiles[j:j+3]) for j in (0,3)]))
    Path('views/audit.json').write_text(json.dumps(rows,indent=2))
    assert len(rows)==7 and max(x['projection_max_px'] for x in rows)<.01
if __name__=='__main__':extract();audit()
