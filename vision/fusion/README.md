# 取矿站 Fusion V3 研究版

推荐 Python 3.11 或 3.12，先安装匹配设备的 PyTorch 和 torchvision，再安装依赖。输出视频需要 ffmpeg 和 libx264，可用 --no-video 仅导出数据。

```
python -m pip install -r requirements.txt
python checks.py
python test.py --video sample.mp4
python benchmark.py
python compare.py
python metrics_v3.py
```

默认 balanced，优先 CUDA。--mode accurate 额外调用多视角 CAD 约束，实验中尾部误差变大。--mode realtime 跳过双模板精修，未保证达到实时帧率。可传 --weights 指定同点序权重。导出时用 python export.py --format onnx，也支持 engine 和 openvino。需要对应的运行时与编译工具。当前只验证了 CPU PyTorch。切换推理后端需要重新测量动态输入尺寸兼容性和精度。

## 接口
```python
from run import StationTracker
tracker = StationTracker((1280,592),30)
result = tracker.step(frame_bgr,timestamp=seconds)
```
每个连续视频创建一个 tracker。时间戳需单调增加，单位秒。大于 0.3 秒的间断清除历史。stream.track 提供单帧缓冲的摄像头读取示例，丢弃积压帧。未实测相机采集。默认不发送运动指令。

points 为原始像素七点，顺序左、左上、右上、右、右下、左下、三肋中心。confirmed 表示连续有效观测。observed 表示当前有模型观测。tracking_state 是对外状态，state 保留内部状态。COAST 只表示短时光流补位，TEMPLATE 和 FLOW_ONLY 同样不确认。不要把绿色中心当作实车就绪信号。visibility 来自纹理与界面遮罩，confidence 和 point_covariance 为启发式质量与方差估计，未校准。latency_ms 排除解码、渲染和传输。CSV 使用原始图像坐标，第 0 帧开始。录像紫色为 V2，黄色为 V3，橙点为未确认，绿点为连续确认。顶部状态栏额外增加 48 像素。

## 相机与坐标
```
python calibrate.py "calibration/*.jpg" --cols 9 --rows 6 --square-mm 25
python test.py --video input.mp4 --camera camera.fit.json
```
棋盘参数仅示例，使用真实内角点数和实测边长，至少 10 张多角度图。标定 JSON 为 size、K、distortion，可另加实测的 T_base_camera 四阶刚体矩阵，平移毫米。原图未经矫正时使用对应畸变参数。面板坐标系向右、向上、向外，相机向右、向下、向前。pose 是板到相机的平移毫米、Rodrigues 弧度、滤波前 RMSE 像素。pose_covariance 为 EKF 六维局部误差协方差，T_base_station 为底盘系下的面板变换。时间历史用于 IPPE 候选排序，多解差异不明确或未确认则拒绝输出。未标定时不返回位姿。不提供未经实测的底盘目标偏置。

## 数据与复核
两段原始录像逐帧重新执行 YOLO 和 Recovery，输出 live 目录，再按相同顺序从原画面计算后处理。未复用旧版检测。python replay.py 原录像路径 可复测后处理。f9e 与 09d 的 CSV/JSONL 对应完整录像，previous 与 previous09d 为 V2。*_cad.jsonl 仅对确认帧额外比较 CAD，计时不包含额外实验计算。report.txt 中位数和 P95 基于首段 7 帧历史六角参考，中心由手标单应推算。354、450 用于建模板，排除在误差统计之外。两段视频参与过开发。*.pairs 是 V2 上沿模板的整像素帧间位移，零位移只表示近静止。summary.txt 各列为首尾帧、总数、输出、纯光流、最长缺失、连续确认、重检和模板帧数。

selection.json 按时间分块列出 240 个目标候选与 100 个背景候选，缩略图为 *_sheet.jpg。尚未逐帧手标。用 python annotate.py 原录像路径 打开独立标注工具。沿左至左上开始顺时针，每边取两个直线段内点，最后点击三肋交点，x 标记不可见，u 撤销，s 保存，n 标明无目标，q 退出。保留人工线段点击和延长线交点。已有 reference.json 与新评估集分开，不将预测当标签。

## CAD 和训练
bank.npz 来自官方简化网格，945 视角，含深度毫米、部件、方向、七点和可见性。python synthetic.py bank 可重建。当前 CAD 分支用几何近邻和投影外缘距离筛选固定结构，尚未完整解算可拆卸单元状态。简化光栅器在 Linux 使用 cc 自动编译，其他环境可用较慢的 NumPy 回退。

解压 V3_Pilot.zip 到项目根目录形成 pilot/。也可 python synthetic.py 2000 重建。用 python validate_data.py 检查投影数值。仅合成 ROI，近似材质，几何可见性未计入叠加界面线，非实拍真值。默认训练命令 python train.py --epochs 60 --device cuda --out local.pt。网络包含热力图与方向投票头。refiner.pt 仅为 CPU 三轮短训实验，真实误差见 learned.txt，未接入默认跟踪。不得替换 best.pt。未扩展到一万张，需先解决渲染域差异。
