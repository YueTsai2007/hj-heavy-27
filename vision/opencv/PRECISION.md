# 取矿站纯 OpenCV 增强版

在解压后的目录执行。只需要 Python 3.10+、NumPy、OpenCV。Linux 和 macOS 有 cc 时可加速网格投影。其他环境有 Python 回退路径，处理时间可能更长。

```bash
python -m pip install -r requirements.txt
python -m unittest discover
python detect_station.py samples/field.mp4 --video --templates match_video/templates.json --wireframe --precision --roi 494 52 696 527 --wire-ignore 120 0 1055 96 --wire-ignore 925 426 236 166 --wire-ignore 116 177 265 293 --wire-ignore 1024 110 157 24 --wire-ignore 1024 236 109 57 --output output.mp4 > precise.jsonl
```

上面的 ROI 和排除区仅用于随包转播视频。换成自己的画面时先去掉这些参数。去掉 --precision 使用原版。--wire-slots 1 3 5 表示已知只有这三个单元，空站可单独传 --wire-slots。未指定时按六个槽位投影。

## 输出和用法

- --precision 在旧版整站模板基础上匹配肩部浅色嵌条。用估算内参和 SQPnP 求解后，只有至少五条嵌条和原投影一致时才校正中心。中央面板单应展开，在六边法向上插值定位梯度峰值，Huber 拟合直线，校验凸棱。过大的修正会被拒绝。随后在深度可见的单元轮廓上做六方向距离变换，按 5、2 像素搜索半径迭代。保留一个刚体位姿。
- --plate-only 独立寻找至少四条嵌条，适合没有视频模板时测试单帧七点。运行 python detect_station.py samples/plate.jpg --plate-only --output plate_result.jpg。该模式不做时序跟踪。嵌条半径 81.72 mm、深度 -21.7 mm 来自合成场景的嵌条近似值，真实外观改变时可能失效。
- 七点字段为 cad_pose.face7，独立模式为 face7。顺序为左、左上、右上、右、右下、左下和中心。整站模式中的点由刚体投影得到，不保证每点都可见。
- cad_pose.regions 按面板 0 和已配置单元 1 至 6 记录双向光流内点与边缘证据。possibly_empty 表示持续缺少支持，不能区分长期遮挡和已取走，不会自动删除槽位。
- EKF 用毫米、弧度建模平移、旋转误差和速度，测量为像素位置、对数深度和姿态差。光流提供相对运动，绝对更新用马氏距离平方 nis 检验。跟踪用固定视频帧率。measured 和 tracked 表示测量或跟踪，predicted 仅供显示，lost 停止输出。机器人端应检查 found 和状态。未标定时不能把估算深度直接用于精确停车。
- 对比视频左侧 baseline，右侧 precision。实线有局部边缘支持，虚线是模型补全。实拍只在 9 帧有标注，中心参考由手标六角点单应推导，同一视频用于开发与复查。P95 在小样本下不稳定。暗光遮挡视频是合成序列。

## 复查结果

```bash
python tools/evaluate_station_pose.py field results/baseline.jsonl results/precise.jsonl samples/manual.json samples/field.mp4 --precision --comparison compare.mp4
python detect_station.py samples/dark.mp4 --video --templates dark_atlas/templates.json --wireframe --precision > darkprecise.jsonl
python tools/precision_summary.py results samples/ground_truth.json
```

独立检测器的合成图片评测使用之前的 station_face7 数据集，需单独解压。命令如下。views.json 只用于选择图片、计算误差和分组，检测器不读真值。检测成功数包含误检，需同时查看 within_5px 和最大误差。

```bash
python tools/bench_precision.py station_face7 train.json --split train
python tools/bench_precision.py station_face7 val.json --split val
```
