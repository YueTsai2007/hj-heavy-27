"""Render continuous arena approaches and project CAD annotations in pixel centres."""
import json
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import moderngl as gl
import numpy as np

from vision.render.engine import VERTEX
from vision.v4.cad_model import RENDER_DIR, load_station_geometry, gl_view_to_cv_pose

W, H, F = 1280, 592, 930.
N = 72
SCENES = ('approach', 'crossing', 'glare')
K = np.array([[F, 0, (W-1)/2], [0, F, (H-1)/2], [0, 0, 1.]])
cv.setNumThreads(1)


def smooth(t):
    return t*t*(3-2*t)


def camera(scene, t):
    s = t*t*(3-2*t)
    wave = np.sin(2*np.pi*t)
    yaw, pitch, distance, dx, dy = (
        (9-19*s, -4-7*s, 1.38-.86*s, 140-70*s-80*wave, -102+185*s),
        (-36+68*s, 9-15*s, 1.08-.32*np.sin(np.pi*t), -210+410*s, 16+25*wave),
        (26-18*s, -14+10*s, 1.2-.62*s, 155*wave, -60+120*s)
    )[scene]
    a,b,c = np.deg2rad([yaw,pitch,2*wave])
    z = np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
    x = np.array([np.cos(a),np.sin(a),0])
    y = np.cross(z,x)
    M = np.eye(4)
    M[:3,:3] = [x*np.cos(c)+y*np.sin(c),y*np.cos(c)-x*np.sin(c),z]
    M[:3,3] = [dx*distance/F,-dy*distance/F,-distance]
    return M.astype('f')


def labels(M, geom):
    R,t,_ = gl_view_to_cv_pose(M,F)
    # Direct GL clip -> window mapping, including the half pixel convention.
    xyz = geom.keypoints7_mm[:,[0,2,1]] * [1,-1,1] / 1000
    p = xyz @ M[:3,:3].T + M[:3,3]
    uv = p[:,:2]*[-F,F]/p[:,2:] + K[:2,2]
    check = cv.projectPoints(geom.keypoints7_mm,cv.Rodrigues(R)[0],t,K,None)[0][:,0]
    err = np.linalg.norm(uv-check,axis=1).max()
    assert err < .001 and np.all(p[:,2]<0)
    assert (uv>=0).all() and (uv<[W,H]).all()
    return dict(points=uv.tolist(),R=R.tolist(),t_mm=t.tolist(),
                view=M.tolist(),projection_check_px=float(err))


class Arena:
    def __init__(self):
        ctx = gl.create_standalone_context(backend='egl')
        self.ctx = ctx
        ctx.enable(gl.DEPTH_TEST)
        self.vertex = VERTEX.replace('224., p.y*focal/224.', '640., p.y*focal/296.')
        self.prog = ctx.program(vertex_shader=self.vertex,fragment_shader=Path(__file__).with_name('arena.frag').read_text())
        self.fb = ctx.simple_framebuffer((W,H),components=4,samples=4)
        self.resolved = ctx.simple_framebuffer((W,H),components=4)
        self.vaos = []
        for j in range(7):
            with np.load(RENDER_DIR/f'{j}.npz') as m:
                v,idx = m['v'],m['i'].reshape(-1,3)
                # Open the far wall for a stadium backplate. Keep the support and floor.
                if not j:
                    idx = idx[v[idx,1].min(1)<1.]
                self.vaos.append(ctx.vertex_array(self.prog,[(ctx.buffer(v.tobytes()),
                    '3f 3f 3f','vertex','normal','attribute_data')],ctx.buffer(idx.tobytes())))
        lights = json.loads((RENDER_DIR/'lights.json').read_text())
        self.prog['lamps'].value = [l['position'] for l in lights]
        self.prog['directions'].value = [l['direction'] for l in lights]
        self.power = np.array([np.array(l['color'])*l['power'] for l in lights])
        self.prog['focal'].value = F
        logo = np.zeros((42,344),np.uint8)
        cv.putText(logo,'ROBOMASTER',(2,36),cv.FONT_HERSHEY_DUPLEX,1.45,255,3,cv.LINE_AA)
        self.tex = ctx.texture((344,42),1,logo.tobytes())
        self.tex.build_mipmaps()
        self.tex.use(0)
        cap = cv.VideoCapture('vision/cad/empty.mp4')
        self.plates = []
        for i in range(21):
            ok,im = cap.read()
            assert ok
            if i in (6,12,20):
                self.plates.append(cv.GaussianBlur(im[114:321,284:763],(5,5),1.1))
        cap.release()

    def frame(self,scene,i,view=None):
        t = i/(N-1)
        M = camera(scene,t) if view is None else view
        slots = [list(range(1,7)),[1,3,5],[]][scene]
        gain = [.48+.28*smooth(t),.68, .6+2.5*np.sin(np.pi*t)**4][scene]
        power = self.power.copy()
        power[3] *= [.55,.76,.57]
        if scene==1:
            power[2] *= [1.2,1.9,3.]
        if scene==2:
            power[4] *= 3
        self.prog['emission'].value = (power*.115*gain).tolist()
        self.prog['camera'].write(M.T.tobytes())
        self.prog['eye'].value = tuple(np.linalg.inv(M)[:3,3])
        self.fb.use()
        self.fb.clear(0,0,0,0)
        for j in [0,*slots]:
            self.prog['slot'].value = j
            self.vaos[j].render()
        self.ctx.copy_framebuffer(self.resolved,self.fb)
        rgba = np.frombuffer(self.resolved.read(components=4),np.uint8).reshape(H,W,4)[::-1]
        # A photographic plane behind the station, projected by the same camera.
        corners = np.array([[-3,1.8,1.2],[3,1.8,1.2],[3,1.8,-1.35],[-3,1.8,-1.35]])
        cam = corners@M[:3,:3].T+M[:3,3]
        dst = cam[:,:2]*[-F,F]/cam[:,2:]+K[:2,2]
        hom = cv.getPerspectiveTransform(np.float32([[0,0],[478,0],[478,206],[0,206]]),dst.astype('f'))
        bg = cv.warpPerspective(self.plates[scene],hom,(W,H),borderMode=cv.BORDER_REFLECT_101)
        alpha = rgba[:,:,3]
        im = cv.add(rgba[:,:,2::-1],cv.multiply(bg,cv.cvtColor(255-alpha,cv.COLOR_GRAY2BGR),scale=1/255))
        im = cv.subtract(im,(7,7,7,0))
        halo = cv.GaussianBlur(cv.subtract(im,(155,155,155,0)),(0,0),5)
        im = cv.addWeighted(im,1,halo,.42,0)
        im = cv.GaussianBlur(im,(9,9),1.45-.45*t)
        noise = np.random.default_rng(1000*scene+i).normal(0,1.6,(H,W)).astype('f')
        im = np.clip(im.astype('f')+noise[:,:,None],0,255).astype('uint8')
        if scene!=1:
            cv.polylines(im,[np.int32([[350,592],[440,425],[693,425],[751,592]])],
                         False,(210,245,145),2,cv.LINE_AA)
            cv.drawMarker(im,(640,382),(220,236,212),cv.MARKER_CROSS,18,1)
        info = labels(M,self.geom)
        info.update(scene=SCENES[scene],frame=i,slots=slots,gain=gain,K=K.tolist(),
                    background_fraction=float((alpha==0).mean()))
        return im,info

    geom = load_station_geometry()


def encode(path):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
        '-s',f'{W}x{H}','-r','30','-i','-','-an','-c:v','libx264','-threads','2','-crf','16',
        '-pix_fmt','yuv420p','-movflags','faststart',str(path)],stdin=subprocess.PIPE)


if __name__=='__main__':
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    arena = Arena()
    for scene,name in enumerate(SCENES):
        proc = encode(out/f'{name}.mp4')
        with (out/f'{name}.jsonl').open('w') as f:
            for i in range(N):
                im,info = arena.frame(scene,i)
                proc.stdin.write(im.tobytes())
                print(json.dumps(info),file=f)
        proc.stdin.close()
        assert proc.wait()==0
        print(name,flush=True)
