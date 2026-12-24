from v5 import *
cv.setNumThreads(1)
cap=cv.VideoCapture('test.mp4')
for i,rows in enumerate(json.load(open('best.json'))):
    f=cap.read()[1]
    if i%12==0:
        o=Registration(1280,592,30).step(f,rows)
        a=np.array(json.load(open("manual.json"))[str(i)]["manual_pixels"][:6])
        c=cv.perspectiveTransform(np.zeros((1,1,2)),cv.findHomography(XYZ[:6,:2],a)[0])[0,0]
        print(i,o["mode"],round(np.linalg.norm(o["pts"][6]-c),2) if "pts" in o else None)
