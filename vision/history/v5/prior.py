from fusion import *
def correct(q,raw,g,hist):
    mask=np.zeros_like(g)
    cv.fillConvexPoly(mask,np.int32(q[:6]),1)
    occluded=np.mean(g[mask>0]>65)>.007
    if not occluded:
        hist.append((q[6]-raw[6])/size(raw))
        del hist[:-40]
    if len(hist)>=8 and occluded:
        prior=np.median(hist,axis=0)*size(raw)+raw[6]
        delta=prior-q[6]
        if np.linalg.norm(delta)<size(q)*.15:
            # limit influence of noisy vertical predictor
            q=q+np.clip(delta,-.055*size(q),.055*size(q))*[.60,.35]
    return q
