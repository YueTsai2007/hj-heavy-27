from optimize import *
tests=json.load(open('views/truth.json'))
for kind in ['raw','gamma','log','clahe','retinex','full']:
    errors=[];start=[];fail=0
    for view in tests:
        f=cv.imread('views/view%d.png'%view['index'])
        K=np.array(view['K'],float);T=np.array(view['T'])
        truth=np.array(view['uv'])
        for sign in [1,-1]:
            t=T[:3,3]+sign*np.array([3.,-2.,5.])
            r=cv.Rodrigues(T[:3,:3])[0].ravel()+sign*np.array([.015,.012,.012])
            seed=project(hex3,r,t,K)
            out=refine(f,seed,K,r,t,kind)
            if out is None:fail+=1;continue
            errors.append(np.linalg.norm(project(hex3,*out[:2],K)-truth,axis=1))
            start.append(np.linalg.norm(seed-truth,axis=1))
    print(kind,'fail',fail,'before',round(np.median(start),2),'after',np.percentile(errors,[50,95]).round(2),flush=True)
