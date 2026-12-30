from bench104 import run,trial,np
if __name__=='__main__':
    for bias in [.018,.05]:
        run('mix'+str(int(bias*1000)),lambda i:trial(i,focal_limit=bias,mix=True),range(100))
    for k in ['f9e','09d']:
        d=np.load(k+'trace104.npz')
        run(k+'mix',lambda i:trial(i,mix=True,available=d['strict'][i:i+100],
            bearing=d['bearing'][i:i+100],window=True),d['starts'])
