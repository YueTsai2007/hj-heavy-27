from bench104 import run,trial
if __name__=='__main__':
    run('changed',lambda i:trial(i,mix=True,focal_limit=.05,drift=.05,live_key='zoomed'),range(100))
    run('holdout',lambda i:trial(i,mix=True,focal_limit=.05),range(100,300))
