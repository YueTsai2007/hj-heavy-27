"""Check every landmark against actual GL clip coordinates via transform feedback."""
import json
from pathlib import Path
import sys

import cv2 as cv
import moderngl as gl
import numpy as np

from vision.v4.arena.render import W, H, F, N, SCENES, Arena

out = Path(sys.argv[1])
arena = Arena()
ctx = arena.ctx
arena.fb.use()
# Same vertex shader as the RGB pass. Stream clip coordinates before rasterization.
program = ctx.program(vertex_shader=arena.vertex, varyings=['gl_Position'])
program['focal'].value = F
xyz = arena.geom.keypoints7_mm[:,[0,2,1]] * [1,-1,1] / 1000
vao = ctx.vertex_array(program,[(ctx.buffer(xyz.astype('f').tobytes()),'3f','vertex')])
buf = ctx.buffer(reserve=7*16)
for name in SCENES:
    cap = cv.VideoCapture(str(out/f'{name}.mp4'))
    rows = [json.loads(line) for line in (out/f'{name}.jsonl').read_text().splitlines()]
    assert len(rows)==N and cap.get(5)==30
    errors = []
    for i,row in enumerate(rows):
        ok,im = cap.read()
        assert ok and im.shape==(H,W,3) and row['frame']==i and row['scene']==name
        program['camera'].write(np.float32(row['view']).T.tobytes())
        vao.transform(buf, mode=gl.POINTS,vertices=7)
        clip = np.frombuffer(buf.read(),np.float32).reshape(7,4).astype(float)
        pixels = (clip[:,:2]/clip[:,3:]*[1,-1]+1)*[W/2,H/2]-.5
        errors.extend(np.linalg.norm(pixels-row['points'],axis=1))
    assert not cap.read()[0] and np.max(errors)<.001
    cap.release()
    print(name,len(rows),'GPU max px',max(errors),'CV max px',max(r['projection_check_px'] for r in rows))
