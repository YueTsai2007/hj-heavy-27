from render_arena_batch import *
cv2.setNumThreads(1)
r=Renderer(Path('isolated'))
rng=np.random.default_rng(11763)
u=rng.uniform
pts=np.array([k['xyz_mm'] for k in json.load(open('keypoints.json'))])/1000
world=pts[:,[0,2,1]]*[1,-1,1]
base=r.energy.copy()
Path('cut').mkdir(exist_ok=True)
i=0
while i<920:
    yaw=u(-46,46); pitch=u(-24,24); roll=u(-12,12)
    if i%3: yaw=u(-19,19); pitch=u(-13,18); roll=u(-6,6)
    a,b,c=np.deg2rad([yaw,pitch,roll])
    z=np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
    x=np.array([np.cos(a),np.sin(a),0]);y=np.cross(z,x)
    f=u(730,1160);d=u(.31,.61) if i<40 else u(.56,1.65)
    M=np.eye(4);M[:3,:3]=[x*np.cos(c)+y*np.sin(c),y*np.cos(c)-x*np.sin(c),z]
    M[:3,3]=[u(-210,210)*d/f,u(-57,57)*d/f,-d]
    p=world@M[:3,:3].T+M[:3,3]
    uv=p[:,:2]*[-f,f]/p[:,2:]+[480,222]
    if i<40 and np.ptp(uv[:,0])<195:continue
    if (uv<12).any() or (uv>[948,432]).any() or np.ptp(uv[:,0])<52:continue
    powers=u(.5,1.6,6); mode=rng.choice(['blue','spot','green','dim','warm','white','side','back'])
    e=u(-1,.4);r.energy=base.copy()
    if mode=='blue':r.energy*= [.45,.82,1.7]
    if mode=='spot':powers[1]*=4
    if mode=='green':powers[3]*=5
    if mode=='dim':e=u(-2.6,-1.5)
    if mode=='warm':r.energy*=[1.5,.84,.58]
    if mode=='side':powers[2]*=7;powers[1]*=.23
    if mode=='back':powers[[0,5]]*=6;powers[1]*=.3
    v=dict(index=i+5000,yaw=yaw,pitch=pitch,roll=roll,distance=d,focal=f,world_to_camera=M.tolist(),installed=rng.choice(np.arange(1,7),int(rng.choice([0,1,2,3,4,5,6,6,6,6])),replace=False).tolist(),powers=powers.tolist(),exposure=e,profile=mode,points=[dict(pixel=q.tolist()) for q in uv])
    im=r.render(v)
    depth=np.frombuffer(r.frame.read(attachment=-1,components=1,dtype='f4'),np.float32).reshape(444,960)[::-1]
    zz=.08/(2.004-2*depth)
    delta=-p[:,2]-zz[uv[:,1].astype(int),uv[:,0].astype(int)]
    if max(delta)>.005:continue
    v['occlusion_mm']=(delta*1000).tolist()
    cv2.imwrite(f"cut/{i}.png",np.uint8(depth<.99999)*255)
    cv2.imwrite(f'cut/{i}.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,97])
    Path(f'cut/{i}.json').write_text(json.dumps(v))
    i+=1
    if i%50==0:print(i,flush=True)
