"""Rasterize the Blender arena export with Mesa and record seven-point YOLO labels."""
import argparse
import json
import os
from pathlib import Path
import time

import cv2
import moderngl
import numpy as np

from finish_arena_pose import camera_response
from station_pose_labels import dataset_yaml, face_box, yolo_label

WIDTH, HEIGHT = 960, 444

VERTEX = """
#version 330
uniform mat4 camera;
uniform float focal;
in vec3 vertex, normal, attribute_data;
out vec3 position, n, data;
void main() {
    vec4 p = camera * vec4(vertex, 1);
    gl_Position = vec4(p.x*focal/480., p.y*focal/222., -1.004*p.z-.08, -p.z);
    position = vertex;
    n = normal;
    data = attribute_data;
}
"""

FRAGMENT = """
#version 330
uniform vec3 lamps[6], emission[6], directions[6], eye;
uniform int slot;
in vec3 position, n, data;
out vec4 fragment;
void main() {
    vec3 view = normalize(eye-position);
    vec3 norm = normalize(n);
    if(dot(norm,view)<0.) norm = -norm;
    vec3 albedo = data;
    bool cap = false;
    if(slot>0) {
        float rib = cos(6.*atan(data.x,data.z));
        float sleeve = smoothstep(33.,35.,data.y)*(1.-smoothstep(109.,112.,data.y));
        vec3 plastic = slot==1 ? vec3(.038,.041,.048) : vec3(.20,.21,.235);
        albedo = mix(vec3(.009,.010,.013),plastic,sleeve*(1.-smoothstep(.73,.81,rib)));
        cap = data.y > 115.;
    }
    vec3 light = vec3(.018,.023,.028);
    vec3 highlights = vec3(0.);
    for(int i=0;i<6;i++) {
        vec3 ray = lamps[i]-position;
        float d2 = dot(ray,ray);
        vec3 l = normalize(ray);
        float direct = max(dot(-l, directions[i]),0.);
        float wrap = i==1 ? .16 : .08;
        float cosine = max(0.,(dot(norm,l)+wrap)/(1.+wrap));
        vec3 flux = emission[i]*direct/(d2+.026);
        if(i==1 && position.y>.13 && position.z<.3) flux *= .33;
        if(i==1 && position.z < -.04) flux *= .58;
        light += flux*cosine;
        if(cap || slot==0) {
            float shine = max(dot(norm,normalize(l+view)),0.);
            highlights += flux*(cap ? .085 : .0025)*pow(shine,cap ? 39. : 35.);
        }
    }
    vec3 c = albedo*light + highlights;
    if(slot==0 && albedo.r>2.) c=albedo;
    vec3 display = sqrt(c/(c+vec3(.43)));
    fragment = vec4(display,1.);
}
"""


class Renderer:
    def __init__(self, source):
        ctx = moderngl.create_standalone_context(backend="egl")
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.frame = ctx.simple_framebuffer((WIDTH,HEIGHT), components=3)
        self.frame.use()
        ctx.enable(moderngl.DEPTH_TEST)
        self.objects = {}
        with np.load(source/"scene.npz") as meshes:
            for slot in meshes:
                buffer = ctx.buffer(meshes[slot].tobytes())
                self.objects[int(slot)] = ctx.vertex_array(self.program, [
                    (buffer, "3f 3f 3f", "vertex", "normal", "attribute_data")])
        lights = json.loads((source/"lights.json").read_text())
        self.program["lamps"].value = [lamp["position"] for lamp in lights]
        self.program["directions"].value = [lamp["direction"] for lamp in lights]
        self.energy = np.array([np.array(lamp["color"])*lamp["power"] for lamp in lights])

    def render(self, view):
        self.frame.clear(.027,.034,.043)
        camera = np.asarray(view["world_to_camera"])
        self.program["camera"].write(camera.T.astype("f4").tobytes())
        self.program["eye"].value = tuple(np.linalg.inv(camera)[:3,3])
        self.program["focal"].value = view["focal"]
        power = np.array(view["powers"])[:,None]*2**view["exposure"]
        self.program["emission"].value = (self.energy*power*.115).tolist()
        for slot in [0,*view["installed"]]:
            self.program["slot"].value = slot
            self.objects[slot].render()
        pixels = self.frame.read(components=3,alignment=1)
        frame = np.frombuffer(pixels,dtype=np.uint8).reshape(HEIGHT,WIDTH,3)[::-1,:,::-1].copy()
        rng = np.random.default_rng(view["index"]+488)
        noise = rng.normal(0.,rng.uniform(2.,6.),(HEIGHT,WIDTH)).astype(np.int16)
        frame = np.clip(frame.astype(np.int16)+noise[:,:,None],0,255).astype(np.uint8)
        return camera_response(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--limit",type=int,default=2000)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    renderer = Renderer(args.source)
    out = args.out
    views = json.loads((args.source/"views.json").read_text())
    start = time.monotonic()
    for split in ("train","val"):
        for kind in ("images","labels"):
            (out/kind/split).mkdir(parents=True,exist_ok=True)
    for view in views[:args.limit]:
        name = f"station_{view['index']:04d}"
        image = out/"images"/view["split"]/(name+".jpg")
        label = out/"labels"/view["split"]/(name+".txt")
        if image.exists() and label.exists():
            continue
        points = view["points"]
        box = face_box(points, WIDTH, HEIGHT, target_visible=True)
        frame = renderer.render(view)
        if not cv2.imwrite(str(image),frame,[cv2.IMWRITE_JPEG_QUALITY,90]):
            raise OSError(image)
        temporary = label.with_suffix(".tmp")
        temporary.write_text(yolo_label(box,points,WIDTH,HEIGHT))
        temporary.replace(label)
        if view["index"]%100==0:
            print(name,round(time.monotonic()-start,2),flush=True)
    (out/"data.yaml").write_text(dataset_yaml())
    (out/"keypoints.json").write_bytes((args.source/"keypoints.json").read_bytes())


if __name__ == "__main__":
    main()
