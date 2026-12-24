from fusion import *
cap=cv.VideoCapture('test.mp4')
out=cv.VideoWriter('compare.mp4',cv.VideoWriter_fourcc(*'mp4v'),30,(1200,504))
for i,(a,b) in enumerate(zip(json.load(open('best.json')),json.load(open('fused.json')))):
    frame=cap.read()[1]
    tiles=[]
    for row,title,col in [(a[0],'YOLO26n-Pose',(30,190,255)),(b,'YOLO + OpenCV    '+b['mode'],(80,248,105))]:
        img=frame.copy()
        if 'pts' in row:
            p=np.rint(np.array(row['pts'])[:,:2]).astype('i')
            cv.polylines(img,[p[:6]],True,col,1,cv.LINE_AA)
            for j in (1,3,5):
                cv.line(img,p[6],np.int32(.42*p[6]+.58*p[j]),col,2,cv.LINE_AA)
            for x in p:cv.circle(img,x,3,col,-1,cv.LINE_AA)
        tile=cv.resize(img[52:512,425:1025],(600,460))
        tile=cv.copyMakeBorder(tile,44,0,0,0,cv.BORDER_CONSTANT,value=(24,21,18))
        cv.putText(tile,f'{title}    #{i}',(14,30),0,.74,col,2,16)
        tiles.append(tile)
    out.write(np.hstack(tiles))
out.release()
