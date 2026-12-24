import bpy, json, hashlib,math,sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view
from pathlib import Path
path=Path('model/mining_station_blue_local.glb').resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(path))
scene=bpy.context.scene
hub=bpy.data.objects['hub_and_mount']
tree=BVHTree.FromObject(hub,bpy.context.evaluated_depsgraph_get())
inv=hub.matrix_world.inverted()
def hit(x,y):
    p=tree.ray_cast(inv@Vector((x/1000,-.1,y/1000)),inv.to_3x3()@Vector((0,1,0)))[0]
    return -1000*(hub.matrix_world@p).y if p else -1000
np.save('model/front.npy',np.array([[hit(x/4,-y/4) for x in range(-360,361)] for y in range(-360,361)],'f'))
cam=bpy.data.objects.new('observer',bpy.data.cameras.new('camera'))
scene.collection.objects.link(cam);scene.camera=cam
cam.data.lens=41;cam.data.sensor_width=36
scene.render.resolution_x=720;scene.render.resolution_y=540;scene.render.resolution_percentage=100
scene.render.engine='BLENDER_WORKBENCH'
scene.display.render_aa='5'
scene.display.shading.show_cavity=True
scene.display.shading.cavity_type='BOTH'
scene.display.shading.light='STUDIO'
scene.display.shading.color_type='MATERIAL'
pts=json.load(open('model/visual_landmarks.json'))['front_hex_corners']+[[0,0,0]]
data=[]
for i,(yaw,pitch,d,count) in enumerate([(0,0,.52,6),(-30,10,.68,3),(32,-14,.72,0),(52,15,.86,4),(-48,-12,.6,2),(0,20,.36,5),(12,0,1.4,1)]):
    for j in range(6):bpy.data.objects[f'energy_unit_{j+1:02d}'].hide_render=j>=count
    a,b=map(math.radians,[yaw,pitch])
    cam.location=Vector((math.sin(a)*math.cos(b),-math.cos(a)*math.cos(b),math.sin(b)))*d
    cam.rotation_euler=(-cam.location).to_track_quat('-Z','Y').to_euler()
    bpy.context.view_layer.update()
    mat=np.diag([1,-1,-1,1])@np.array(cam.matrix_world.inverted())@np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]])
    mat[:3,3]*=1000
    uv=[]
    for x,y,z in pts:
        p=world_to_camera_view(scene,cam,Vector((x,-z,y))/1000)
        uv.append([p.x*720,(1-p.y)*540])
    data.append(dict(index=i,angles=[yaw,pitch],units=count,K=[[820,0,360],[0,820,270],[0,0,1]],T=mat.tolist(),uv=uv))
    Path('views/truth.json').write_text(json.dumps(data))
    scene.render.filepath=str(Path(f'views/view{i}.png').resolve())
    bpy.ops.render.render(write_still=True)
