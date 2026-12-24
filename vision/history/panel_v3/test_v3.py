import sys
from panel_v3 import cv,np,Tracker
cv.setNumThreads(1)
c=cv.VideoCapture(sys.argv[1])
c.set(1,990)
tr=Tracker(np.array([[1094.4,0,480],[0,1094.4,224],[0,0,1.]]))
states=[]
for i in range(30):
    g=cv.cvtColor(c.read()[1],cv.COLOR_BGR2GRAY)
    if i in (10,11,12) or 19<=i<25:g[:]=0
    states.append(tr.step(g,1/30)[0])
print(states)
assert states[10:14]==['predict']*3+['measured']
assert states[23:25]==['lost']*2
assert 'measured' in states[25:]
