"""Render audited traces; privileged state is used only in this evaluation view."""
from vision105 import *
import subprocess,csv,sys
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache
root=Path('/dev/shm/scene105')
@lru_cache(None)
def font(n):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n,index=2)
teal='#55e4c3';white='#f3f6fa';gray='#a3b4c4'
def display(j,rows,i):
    row=rows[i];state=row['state']
    path=root/('%02d_%03d.jpg'%(j,i))
    im=cv.imread(str(path))
    if path.with_suffix('.npy').exists() and state!='LOST':
        p=np.load(path.with_suffix('.npy'))
        q=np.rint(p[:,:2]).astype('i')
        cv.polylines(im,[q[30:36]],True,(202,221,255),1,cv.LINE_AA)
        for k in range(6):
            if p[5*k,2]>.55:
                cv.circle(im,tuple(q[5*k]),4,(50,199,255),-1,cv.LINE_AA)
        for k in [1,3,5]:
            cv.line(im,tuple(q[36]),tuple(np.rint(q[36]+.27*(q[30+k]-q[36])).astype(int)),(116,255,87),2,cv.LINE_AA)
    page=Image.new('RGB',(1024,640),'#0f1924')
    page.paste(Image.fromarray(im[:,:,::-1]),(0,0))
    draw=ImageDraw.Draw(page)
    def text(x,y,t,n=18,c=white,anchor='lt'):draw.text((x,y),str(t),font=font(n),fill=c,anchor=anchor)
    def rule(y):draw.line((670,y,993,y),'#304051',1)
    text(670,24,'V10.5   /   CAD    +    YOLO-POSE',16,teal)
    text(670,56,'取矿站对位  ·  离线仿真',25)
    states=dict(LOST='观测丢失',ACQUIRE='重新确认' if i else '初始确认',ALIGN='近距精调',APPROACH='接近目标',HOLD='停车复核',READY='确认到位')
    color='#ffad75' if state in ['LOST','ACQUIRE'] else teal
    if state=='READY' and row['status']=='false_ready':
        states[state]='误报到位';color='#ff8269'
    if state=='READY' and j>=10:color='#ff8269'
    text(670,104,states[state],26,color)
    text(993,111,'场景 %02d  /  %d 块单元'%(j+1,int(row['units'])),16,gray,'rt')
    rule(149)
    text(670,167,'相对目标',16,gray);text(885,167,'视觉估计',16,gray,'rt');text(993,167,'仿真真值',16,gray,'rt')
    for k,(key,name,scale,offset) in enumerate([('forward','前后 mm',1,500),('side','横向 mm',1,0),('yaw','偏航 °',1/D,0)]):
        for x,field in ((885,'obs_'+key),(993,key)):
            v=float(row[field])*scale-offset
            text(x,201+k*37,'—' if not np.isfinite(v) else '%+.2f'%v,19,white if x==885 else teal,'rt')
        text(670,201+k*37,name)
    rule(312)
    text(670,330,'俯视轨迹  /  仿真真值',16,gray)
    def pos(x,y):return 832+float(y)*1.14,370+(float(x)-500)*.45
    for u in [0,100,200,300,400]:
        yy=pos(500+u,0)[1];draw.line((680,yy,990,yy),'#20374a')
    draw.line((832,360,832,560),'#405567')
    draw.rectangle((821,364,843,376),outline=teal,width=2)
    coords=[pos(r['forward'],r['side']) for r in rows[:i+1]]
    if i:draw.line(coords,fill='#5ea9ff',width=3)
    x,y=coords[-1];draw.ellipse((x-5,y-5,x+5,y+5),fill=white)
    rule(565)
    text(670,580,'帧 %02d / %02d    匹配 %s 块嵌条'%(i+1,len(rows),row['inserts']),16)
    text(670,608,('焦距偏差 %+.0f%%    ·    压力测试'%(4 if j==10 else -4)) if j>=10 else '黄色点为网络输出    ·    按 6 帧/秒回放',14,'#ffad75' if j>=10 else gray)
    return page

def movie(ids):
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1024x640','-r','6','-i','-','-c:v','libx264','-threads','2','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart','demo105.mp4'],stdin=subprocess.PIPE)
    for j in ids:
        rows=list(csv.DictReader(open('case%02d_105.csv'%j)))
        for i in range(len(rows)):
            page=display(j,rows,i)
            proc.stdin.write(page.tobytes()*(7 if i==len(rows)-1 else 1))
    proc.stdin.close()
    if proc.wait():raise RuntimeError('encoding failed')
if __name__=='__main__':movie(list(map(int,sys.argv[1:])))
