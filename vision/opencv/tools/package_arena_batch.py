"""Validate the Blender export against serialized YOLO labels and package one dataset."""
import sys, json, hashlib, zipfile
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

root, downloads = map(Path, sys.argv[1:3])
dataset = root/'station_face7'
views = json.loads((root/'views.json').read_text())
landmarks = json.loads((root/'keypoints.json').read_text())
world = np.array([p['xyz_mm'] for p in landmarks])[:,[0,2,1]] * [.001,-.001,.001]
size = np.array([960,444])
hashes, cameras = set(), set()
splits, counts = Counter(), Counter()
errors, widths = [], []
cv2.setNumThreads(1)
for i,v in enumerate(views):
    split = v['split']
    assert v['index']==i and split==('train' if i<1800 else 'val')
    name = f'station_{i:04d}'
    jpg = dataset/'images'/split/(name+'.jpg')
    if not jpg.exists() and '--partial' in sys.argv: break
    buf = jpg.read_bytes()
    assert cv2.imdecode(np.frombuffer(buf,np.uint8),1).shape==(444,960,3),name
    hashes.add(hashlib.sha256(buf).digest())
    row = (dataset/'labels'/split/(name+'.txt')).read_text().strip()
    data = np.array(list(map(float,row.split())))
    assert '\n' not in row and data.shape==(26,) and data[0]==0 and np.isfinite(data).all(),name
    points = data[5:].reshape(7,3)
    assert (points[:,2]==2).all() and all(p['status']=='visible' for p in v['points']),name
    xy = points[:,:2]
    assert (xy>0).all() and (xy<1).all(),name
    lo,hi = xy[:6].min(axis=0),xy[:6].max(axis=0)
    assert np.allclose(data[1:5],np.r_[(lo+hi)/2,hi-lo],rtol=0,atol=3e-7),name
    pixels = xy*size
    polygon = pixels[:6].astype('f4')
    assert cv2.isContourConvex(polygon) and cv2.pointPolygonTest(polygon,tuple(pixels[6]),False)>0,name
    camera = np.asarray(v['world_to_camera'])
    cameras.add(camera.tobytes())
    q = world @ camera[:3,:3].T + camera[:3,3]
    assert (q[:,2]<0).all()
    projected = size/2 + q[:,:2]*[v['focal'],-v['focal']]/(-q[:,2:])
    err = np.linalg.norm(projected-pixels,axis=1)
    assert err.max()<.01,(name,err)
    errors.extend(err)
    widths.append(data[3]*960)
    splits[split]+=1
    counts[len(v['installed'])]+=1
print(splits, counts, len(hashes), max(errors),flush=True)
if '--partial' in sys.argv: sys.exit()
assert len(hashes)==len(cameras)==len(views)==2000
assert splits=={'train':1800,'val':200}
assert counts=={i:250 if i<6 else 500 for i in range(7)}
for folder,ext in [('images','jpg'),('labels','txt')]:
    assert len(list((dataset/folder).glob('*/*.'+ext)))==2000
stats = dict(images=len(hashes),unique_camera_transforms=len(cameras),splits=splits,installed_counts=counts,
    size_px=size.tolist(),visible_points=len(errors),max_label_reprojection_difference_px=float(max(errors)),
    median_label_reprojection_difference_px=float(np.median(errors)),box_width_px=[min(widths),max(widths)],
    near_views=sum(v['distance']<=.82 for v in views),
    ranges={k:[min(v[k] for v in views),max(v[k] for v in views)] for k in ('yaw','pitch','roll','distance','focal')})
(dataset/'validation.json').write_text(json.dumps(stats,indent=2))
(dataset/'views.json').write_bytes((root/'views.json').read_bytes())
(dataset/'data.yaml').write_text('train: images/train\nval: images/val\nnames: [station_front_face]\nkpt_shape: [7, 3]\n')
(dataset/'README.txt').write_text("""取矿站中央面板 | YOLO Pose 七点合成数据集
2000 张 960×444 JPG，训练 1800 张，验证 200 张。每张图对应同名 TXT，单目标，类别 0。
每行前五项为类别、框中心 x y、框宽高，接着是七组 x y v。坐标以图像左上为原点，按宽高归一化，v=2。
按模型正面顺序依次为左、左上、右上、右、右下、左下、中央三条凸棱交点。框仅包围前六点，不含能量单元。
使用解压后 data.yaml 的绝对路径。建议 fliplr=0 和 flipud=0，保留凸棱朝向及点序。
使用 Blender 场景导出的网格、材质参数和灯位，经 Mesa 光栅化近似渲染。无刻意遮挡，外围可能出画。
keypoints.json 提供模型坐标（毫米）。views.json 的 index 对应四位图号，installed 为已装单元编号。
yaw、pitch、roll 是角度，distance 为相机到取景目标的距离（米）。world_to_camera 使用 Blender 坐标，相机朝 -Z。
模型 (x,y,z) 毫米转世界 (x,-z,y)/1000 米。主点 (480,222)，focal 为像素焦距。
validation.json 统计标签与三维重投影的数值差异，仅反映标注一致性。验证集也是合成图，真实赛场精度需另行实测。
""")
downloads.mkdir(parents=True,exist_ok=True)
tiles=[]
for i in [504,601,848,1386,995,1484,1621,614,687]:
    frame=cv2.imread(str(dataset/'images/train'/f'station_{i:04d}.jpg'))
    tiles.append(cv2.resize(frame,(480,222),interpolation=cv2.INTER_AREA))
sheet=np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,9,3)])
assert cv2.imwrite(str(downloads/'station_face7_2000_preview.jpg'),sheet)
out=downloads/'station_face7_2000.zip'
tmp=out.with_suffix('.tmp')
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for f in sorted(dataset.rglob('*')):
        if f.is_file():
            z.write(f,f.relative_to(root),compress_type=zipfile.ZIP_STORED if f.suffix=='.jpg' else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None and len(z.namelist())==4005
tmp.replace(out)
print(out,out.stat().st_size)
