"""Make offline blind annotation page, or evaluate exported annotations."""
import base64,json,sys
from pathlib import Path
import cv2 as cv,numpy as np
if len(sys.argv)>1:
    data=json.load(open(sys.argv[1]))
    pred=json.load(open('live.json'))['frames']
    for name,indices in [('corners',range(6)),('junction',[6])]:
        errors=[np.linalg.norm(np.array(p)-pred[int(i)]['points'][j]) for i,row in data.items() for j,p in enumerate(row['pts']) if j in indices and p is not None]
        print(name,len(errors),np.percentile(errors,[50,95]) if errors else 'no marks')
    sys.exit()
cap=cv.VideoCapture('test.mp4')
imgs=[]
while True:
    ok,f=cap.read()
    if not ok:break
    imgs.append(base64.b64encode(cv.imencode('.png',f[:,400:1150])[1]).decode())
Path('review.html').write_text("""<!doctype html><meta charset=utf-8><title>七点独立复核</title>
<style>body{background:#202327;color:white;font:16px sans-serif}canvas{display:block;cursor:crosshair;width:min(100%,1150px)}button{margin:6px}</style>
按左、左上、右上、右、右下、左下、三线交点依次点击。圆角取邻边延长线交点。看不清请跳过。
<div id="info"></div><button onclick="go(-1)">上一帧</button><button onclick="go(1)">下一帧</button>
<button onclick="add(null)">跳过一点</button><button onclick="row().pts.pop();paint()">撤销</button>
<button onclick="row().blocked=!row().blocked;paint()">切换遮挡</button>
<button onclick="gain=gain==1?5:1;paint()">切换暗部增强</button>
<button onclick="save()">导出 JSON</button>恢复<input type=file onchange="restore(this)">
<canvas id="c" width=1500 height=1184></canvas><script>
const frames="""+json.dumps(imgs)+""",ctx=c.getContext('2d'),im=new Image()
let i=0,marks={},gain=1
function row(){return marks[i]??={pts:[],blocked:false}}
function go(n){i=Math.min(frames.length-1,Math.max(0,i+n));im.src='data:image/png;base64,'+frames[i]}
im.onload=paint
function paint(){
 let r=row()
 info.textContent='帧 '+i+' / '+(frames.length-1)+'　'+(r.blocked?'遮挡':'无遮挡')+'　'+(['左','左上','右上','右','右下','左下','三线交点'][r.pts.length]||'完成')
 ctx.filter='brightness('+gain+')';ctx.drawImage(im,0,0,c.width,c.height);ctx.filter='none'
 ctx.fillStyle='yellow';r.pts.forEach(p=>{if(p)ctx.fillRect((p[0]-400)*2-3,p[1]*2-3,6,6)})
}
function add(p){if(row().pts.length<7)row().pts.push(p);paint()}
c.onclick=e=>{if(im.complete)add([400+750*e.offsetX/c.clientWidth,592*e.offsetY/c.clientHeight])}
function save(){let a=document.createElement('a');a.download='marks.json';a.href=URL.createObjectURL(new Blob([JSON.stringify(marks)]));a.click()}
async function restore(el){marks=JSON.parse(await el.files[0].text());paint()}
go(0)</script>""",encoding='utf8')
