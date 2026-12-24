# 取矿站 CAD 实验分支
在解压目录运行。Python 3.12，安装 numpy scipy opencv-python ultralytics==8.4.234 和对应平台 torch。建议 Linux 和 gcc。Blender 仅用于重建合成参考。
- P0–1 使用 blender -b -t 2 -P reference.py 后运行 python geometry.py。已附产物，可跳过。views/audit.json 区分同一点的投影一致性和轮廓到图像边缘距离。三块凹槽取深度 -1 mm 等值线，外六角为延长线交点。深度测试只含站体网格。
- P2 运行 python review.py 后用浏览器打开 review.html。固定裁切原片，无预测叠加。关闭前导出记录。python review.py marks.json 统计可见点相对 live.json 的中位和 P95 像素距离。manual.json 是旧参考，不能作为独立中心真值。python bolts.py 比较 V7 与新算法，仅统计四帧的第二和第四颗螺钉。未完成百帧独立手标。
- P3 python ablation.py 测七个合成视角各两次，CLAHE 中位数最低。样本少，未证明泛化。
- P4–7 python track.py test.mp4 --name fresh 完整运行。python track.py test.mp4 --cache best.json --name match 回放同一视频的检测缓存。python compare.py 输出 compare.mp4。res8.json 是 V8 基线。live.json 为加入降级路径之前的完整推理记录，原片全部正常命中。字标不参与匹配。python track.py empty.mp4 --cache negcache.json --name negative 测无目标片段。
- python partial.py 在第40至69帧遮住面板左起指定宽度，固定原检测缓存，对照原片估计。DEGRADED 表示失去常规定位后靠预测附近至少两块凹槽跟踪，可能漂移。OCCLUDED 和 LOST 不输出测量。所有状态均禁止直接控制底盘。
- P8 python calibrate.py folder --grid 9 6 --square-mm 25 是示例，请按实际棋盘内角点数和边长设置。实测后同分辨率运行 python track.py test.mp4 --camera camera.json。没有标定时使用估计内参。不可将去畸变后坐标与原片手标直接比较。
- P9 python validate.py 和 python -m unittest test_docking。仅仿真及人工黑帧测试，未实测相机到底盘外参、定位距离或停车误差。仿真结果不能用于实车验收。
