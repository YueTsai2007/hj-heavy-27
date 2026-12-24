from arena import *
import hashlib
zipname=out/'Inlays_Arena_2000.zip'
def put(path,data):
    archive.writestr(path,data,compress_type=zipfile.ZIP_DEFLATED)
stats=[];seen=set()
with zipfile.ZipFile(zipname,'w') as archive:
    for i in range(2000):
        im,labels,polys,v=generate(i)
        assert 1<=len(labels)<=6
        split='train' if i<1600 else 'val' if i<1800 else 'test'
        name=f'inlay_{i:04d}'
        quality=83-i%8
        img=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,quality])[1].tobytes()
        key=hashlib.sha256(img).hexdigest()
        assert key not in seen
        seen.add(key)
        archive.writestr(f'images/{split}/{name}.jpg',img)
        put(f'labels/{split}/{name}.txt','\n'.join(labels)+'\n')
        put(f'polygons/{split}/{name}.txt','\n'.join(polys)+'\n')
        stats.append(dict(name=name,split=split,**v))
        if i%100==0:print(i,archive.fp.tell(),flush=True)
    put('views.json',json.dumps(stats))
    put('data.yaml','train: images/train\nval: images/val\ntest: images/test\nnames: [inlay]\n')
    for file in ['README.md','train.py','verify.py']:put(file,Path(file).read_bytes())
