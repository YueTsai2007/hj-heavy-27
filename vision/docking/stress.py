from simulate import *
rng=np.random.default_rng(28)
for noise in [.35,1.,3.34]:
    done=good=0
    errs=[]
    for k in range(20):
        initial=rng.uniform([0,-130,-.2],[370,130,.2])
        ready,i,e=trial(initial,noise,k,k%2==0)
        if ready:
            done+=1
            errs.append(abs(e))
            if np.all(abs(e)<=[10.,8.,np.deg2rad(1.5)]):good+=1
    print(noise,'ready',done,'within tolerance',good,'worst',np.max(errs,axis=0) if errs else '-',flush=True)
