from run import *
import numpy as np
cv.setNumThreads(1)
torch.set_num_threads(1)
cap=cv.VideoCapture('benchmark.mp4')
tracker=StationTracker((int(cap.get(3)),int(cap.get(4))),cap.get(5))
timings=[]
for i in range(108):
 ok,f=cap.read()
 assert ok
 r=tracker.step(f)
 if i==0:torch.set_num_threads(1)
 timings.append([r['ms'],int(r['confirmed']),*(r['points'][6] if r['points'] is not None else [np.nan]*2)])
import sys
np.savetxt(sys.argv[1],timings)
print('median,p95',np.percentile(np.array(timings)[5:,0],[50,95]))
