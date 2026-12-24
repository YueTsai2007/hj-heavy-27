# 取矿站 Fusion V2 七点跟踪与短时恢复

建议 Python 3.11，安装适配显卡的 PyTorch 和 torchvision，再运行以下命令。默认优先使用 CUDA，缺少 CUDA 时用 CPU。生成视频需要 PATH 中有 FFmpeg 和 libx264，也可以加 --no-video 跳过编码。

```
python -m pip install -r requirements.txt
python test.py --video sample.mp4 --out results
```

可用 --weights 指定同点序的模型。输出同名 CSV、JSONL、MP4。像素坐标相对原始视频左上角，帧号从 0 开始。x0 到 x5 为面板六角，x6,y6 为中心，点序见 keypoints.json。视频顶部新增 48 像素状态栏。紫色旧版轮廓仅在发布的对比录像中出现。黄色为当前输出，蓝框为搜索区域。绿色中心表示 confirmed=1，橙色为临时输出。

- INIT 为初始化。TRACK 为主路跟踪。RECOVER 为上沿配准引导的多尺度 YOLO 重检，通过几何和外观检查后输出。
- TEMPLATE 为短时模板辅助跟踪，最长 0.5 秒。FLOW_ONLY 为光流续跟。两种状态均无当前帧有效模型观测，不确认。LOST 和 VERIFY 不输出坐标。
- confirmed 需要连续两次有效观测，INIT 重新开始计数。accepted_score 是检测分数，不能代替 confirmed。使用时请忽略未确认帧，确认也不保证几何精度。尚无相机标定，不能直接将像素作为底盘位移。

本次对两个完整视频使用 Recovery A11 的缓存坐标，在原始画面重新执行双模板配准和融合。test.py 从头推理，无缓存依赖。两个 npz 文件是第一段第354和450帧外壳模板。中央区域置零。四尺度相关搜索后用 ECC 做仿射配准，分离平移和外形修正，平滑修正量。目标宽度小于60像素时停止模板搜索，低于48像素清除修正。双模板增加计算开销，未验证实车实时性。

audit.txt 每段依次为旧版与新版。中心参考由人工六角与 CAD 单应投影得到，评估帧为366、378、390、402、414、426、438。模板帧未计入，评估帧参与过算法开发，不能代表独立测试。第二段缺少手标。d2 是所有连续有效三帧坐标二阶差分模长的中位数及95分位，包含真实运动。summary.txt 数字行依次为首帧、末帧、区间长度、有输出、光流、最长缺失、确认数、重检数、模板续跟数。CSV 为完整逐帧坐标。运行 python verify.py 可从 CSV 重算误差。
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
两段旧版 CSV 为 previous.csv 和 previous09d.csv。视频紫色为 Fusion V1。第二段有两个孤立 INIT 未获确认。完整回放不用于推断速度。108 帧样例从头运行，CPU 未达到30 FPS。不要直接用本工程驱动机器人。

## V2 变更与测试
双模板共享四种尺度的频域计算，缓存固定模板和掩膜的变换。光流仅在包围面板的区域搜索角点，保留图像边界余量。跳过快速移动时不会采用的第二次光流。上沿明暗变化小、纹理充分且七点最大变化小于 1.5 像素时，对输出做额外平滑。此修正不会反馈到下一帧的原始跟踪状态。

请在工程根目录运行以下命令。

- python checks.py 运行合成位姿、丢失、尺寸、掩膜相关一致性检查。
- python audit.py 从两版 CSV、帧对文件、手标和计时文件重新生成统计。
- python paired.py local.txt 在本机计时。用 108 帧 benchmark.mp4 从 YOLO 开始，计时包含识别、跟踪和融合，排除解码、文件写入、渲染和前五帧。计时文件四列是毫秒、确认位、中心 x 和 y。CPU 单线程，云端负载会波动。
- python replay.py 原视频路径 用随包的 Recovery 缓存复测后处理。仅适用于原始 f9e 和 09d 录像。自行采集的视频用 test.py。

.pairs 三列分别是后一帧编号和上沿局部模板的整数水平、垂直位移。依据 V1 的上一帧坐标裁剪宽 0.72 倍面板宽、高 0.39 倍面板宽的上沿区域，在下一帧搜索半径 0.35 倍面板宽，归一化相关大于 0.85 且峰值不在搜索窗口边缘才保留。两版使用同一批帧对。near static 指整数位移为零，仍可能包含亚像素运动和重复帧。all matched 是中心位移减去模板位移后的模长。上沿也参与新版平滑判断，结果不能当作独立定位真值。高动态片段仍有偏差，主检测丢失无法由这一级恢复。
