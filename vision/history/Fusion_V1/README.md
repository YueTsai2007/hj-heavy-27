# 取矿站 Fusion V1 七点跟踪与短时恢复

建议 Python 3.11，安装适配显卡的 PyTorch 和 torchvision，再运行以下命令。默认优先使用 CUDA，缺少 CUDA 时用 CPU。生成视频需要 PATH 中有 FFmpeg 和 libx264，也可以加 --no-video 跳过编码。

```
python -m pip install -r requirements.txt
python test.py --video sample.mp4 --out results
```

可用 --weights 指定同点序的模型。输出同名 CSV、JSONL、MP4。像素坐标相对原始视频左上角，帧号从 0 开始。x0 到 x5 为面板六角，x6,y6 为中心，点序见 keypoints.json。视频顶部新增 48 像素状态栏。紫色旧版轮廓仅在发布的对比录像中出现。黄色为当前输出，蓝框为搜索区域。绿色中心表示 confirmed=1，橙色为临时输出。

- INIT 为初始化。TRACK 为主路跟踪。RECOVER 为上沿配准引导的多尺度 YOLO 重检，通过几何和外观检查后输出。
- TEMPLATE 为短时模板辅助跟踪，最长 0.5 秒。FLOW_ONLY 为光流续跟。两种状态均无当前帧有效模型观测，不确认。LOST 和 VERIFY 不输出坐标。
- confirmed 需要连续两次有效观测，INIT 重新开始计数。accepted_score 是检测分数，不能代替 confirmed。使用时请忽略未确认帧，确认也不保证几何精度。尚无相机标定，不能直接将像素作为底盘位移。

本次对两个完整视频使用 Precision A11 的缓存坐标，在原始画面执行 fusion.Fusion.step。test.py 从头推理，无缓存依赖。两个 npz 文件是第一段第354和450帧外壳模板。中央区域置零。四尺度相关搜索后用 ECC 做仿射配准，分离平移和外形修正，平滑修正量。目标宽度小于60像素时停止模板搜索，低于48像素清除修正。双模板增加计算开销，未验证实车实时性。

metrics.txt 每段依次为旧版与新版。中心参考由人工六角与 CAD 单应投影得到，评估帧为366、378、390、402、414、426、438。模板帧未计入，评估帧参与过算法开发，不能代表独立测试。第二段缺少手标。d2 是所有连续有效三帧坐标二阶差分模长的中位数及95分位，包含真实运动。shift 为修改距离。summary.txt 数字行依次为首帧、末帧、区间长度、有输出、光流、最长缺失、确认数、重检数、模板续跟数。CSV 为完整逐帧坐标。运行 python verify.py 可从 CSV 重算误差。
## 在线调用
```python
from run import StationTracker
tracker = StationTracker((1280,592),30)
# 对每一帧调用
result = tracker.step(frame_bgr)
if result['confirmed']:
    center = result['points'][6]
```

每路固定分辨率视频单独实例化，切换视频重建实例。points 为 7x2 数组或 None。E 后显示通过检测的边数。edges.py 复用旧版 station_precision 的透视展开、法线梯度、Huber 拟合和鲁棒法向优化，去掉内部字标区域的特征搜索。至少三条边可靠才更新修正量。edge_weight 是质量系数，乘 0.38 后再按中心和相对形变分配。光流用于运动补偿。极端角度、强遮挡、距离很远时可能回退或失效。新增层不补造丢失帧。

## 标定位姿
默认无位姿。标定后运行 python test.py --video input.mp4 --camera camera.json。JSON 需包含 size 数组 [宽,高]、K 三行三列像素内参矩阵和 distortion 一维 OpenCV 畸变系数数组。在线调用传 camera 字典。仅支持常规针孔畸变模型。按输入分辨率标定，避免二次去畸变。

pose.py 对原图像素做 IPPE 双解检查，约束正深度、可见面朝向、重投影误差和历史转角。歧义、未确认或 EKF 拒绝时 pose 为 None。有效值依次为面板坐标系原点在相机系中的 XYZ 毫米、面板到相机的 Rodrigues 旋转向量弧度、滤波前重投影 RMSE 像素。相机系右下前，面板系右上外。station_ekf.py 来自旧版，解耦了线框依赖。python checks.py 包含合成投影和状态测试。真实位姿需实机验证，未接入底盘。

## 复核
两段旧版 CSV 为 previous.csv 和 previous09d.csv。视频紫色为 Precision A11。第二段有两个孤立 INIT 未获确认。离线完整回放只计新增层开销。20帧样例从头运行，CPU 未达到30 FPS。不要直接用本工程驱动机器人。
