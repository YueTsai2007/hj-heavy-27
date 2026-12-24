from fusion import *
def bars(g,q):
    s=size(q)/160
    b=cv.warpAffine(g,np.c_[np.eye(2)*s,q[6]-150*s],(301,301),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    out=[]
    for c in cv.findContours(np.uint8(b>68),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        (x,y),(u,v),t=cv.minAreaRect(c)
        if u<v:u,v,t=v,u,t+90
        if 90<u<145 and 10<v<.55*u and abs(x-150)<45 and 38<y<86 and abs(np.sin(np.deg2rad(t)))<.18:
            out.append((x-150,y-150))
    if out:
        x,y=min(out,key=lambda xy:abs(xy[1]+90))
        return q+np.array([x*s,0])
