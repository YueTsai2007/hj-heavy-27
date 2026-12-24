# 取矿站中心识别

用单目图像估计六辐机构的中心像素坐标。程序检测辐条的成对长边，用不同方向的辐条轴线交会生成候选，再按支持辐条数量和几何一致性筛选。各辐条的夹角可以随透视变化。

## 安装

需要 Python 3.10 或更高版本。在本目录的 Python 虚拟环境内安装依赖。

```bash
python -m pip install -r requirements.txt
```

## 图片和录像

```bash
python detect_station.py station.png --roi 130 50 390 390 --output station_debug.png
python detect_station.py approach.mp4 --video --roi 130 50 390 390 --output approach_debug.mp4 > detections.jsonl
```

把示例的 ROI 改成实际画面上的 `左上角 x 左上角 y 宽 高`。初次试跑时框住整个辐轮和少量周边，尽量让至少三根不同方向的辐条完整入框。省略 `--roi` 会搜索整幅图。省略 `--output` 只输出 JSON。视频每帧单独检测，使用同一个 ROI，输出视频只包含画面。

灰线是候选轴线，黄色短线和圆点标记实测单元的轴线与中点，暖黄色线连接单元与中心。带面板标注的模板使用三条绿色短线标记正面凸棱；普通辐条模式用绿点标记轴线交会中心。橙框标记 ROI。

```json
{"frame":250,"found":true,"center":{"x":867.55,"y":232.53},"spokes":3,"method":"template_geometry","template_score":0.9957,"units":[{"id":1,"x":870.27,"y":156.25},{"id":2,"x":919.39,"y":187.47},{"id":3,"x":910.64,"y":269.44}]}
{"frame":1,"found":false,"center":null,"spokes":0,"units":[]}
```

`center` 和 `units` 使用原始画面的像素坐标，原点在左上角。`spokes` 等于实测单元数量。普通辐条模式的单元 `id` 为 `null`。默认最少要有三个单元支持一个中心，普通辐条模式可用 `--min-spokes 4` 提高门槛。

## 在 Python 中调用

```python
from detect_station import StationDetector

detector = StationDetector()
# frame 是 cv2.imread 或 cv2.VideoCapture 读取的 BGR 图像。
detection = detector.detect(frame, roi=(130, 50, 390, 390))
if detection.found:
    x, y = detection.center
```

## 验证

```bash
python -m unittest -v
```

测试用合成图验证正视、斜视、遮挡、ROI 坐标换算以及杂乱背景拒检。参数尚待机器人相机的原始画面验证。应分别抽查远处和最后靠站时能看到的辐条，并用手标中心检查像素误差。当前输出支持图像中心定位，实际停车还需要站体固定特征、相机标定和位姿解算。

## 赛场录像模板模式

使用 `--templates` 时，程序先通过多尺度模板匹配找到机构，再在每个单元的预期区域内查找实测长边，用至少三个轴线交会做几何校验。只有通过校验的单元才画线和输出坐标。模板得分低或实测轴线不足时输出 `found: false`。模板框用细线标记，输出包含 `method` 和 `template_score`。旧模板文件若省略 `units`，继续输出模板参考点。

```bash
python detect_station.py match.mp4 --video --roi 494 52 696 527 --templates match_video/templates.json --output match_debug.mp4 > detections.jsonl
```

`match_video/` 的模板来自本次 1280 × 592 录像中的七个参考帧，帧号从 0 开始。更换相机时用新画面截取若干距离和角度的模板，并设置相应参数。

- `image` 是模板图片，路径相对于 JSON 文件。
- `anchor` 是人工参考中心相对于模板图像左上角的坐标，用来约束拟合的搜索范围。
- `units` 的键是从上方开始顺时针的单元编号 1 至 6，值为预期轴线的两个端点。端点同样相对于模板左上角，可以落在局部模板图像外。每张用于精定位的模板至少标注三个在该视角可见的单元。
- `face` 是正面六边形面板的六个角点，从最左侧按左上、右上、最右、右下、左下的顺序填写。坐标相对于模板左上角。程序用这些角点计算面板透视投影，单独定位前面板上的三线交点。
- `face_patch` 是可选的前面板纹理补丁。其 `image` 为图片路径，`origin` 为这个补丁左上角相对于模板左上角的坐标。程序用正向和反向光流复核纹理对应点，再拟合局部变换。凸棱两侧边缘清楚时会进一步修正交点。
- `scales` 是目标相对于模板大小的搜索范围，1 表示原始大小。
- `min_score` 是归一化相关分数下限。样例的 0.65 根据当前录像确定，换相机或场地后要用独立素材验证。

### 正面标记与视频滤波

带 `face` 的模板输出正面三线交点 `center` 和三个端点 `marker`，并将外圈轴线交会位置单独保存在 `axis_center`。用 `face_source` 判断三线定位用到的证据。

正面参考几何来自用户提供的 SOLIDWORKS `visual.glb`，它表示能量单元全部取走后的底座。[`model/visual_landmarks.json`](model/visual_landmarks.json) 保存毫米坐标，其中包含正面六边形角点、三条凸棱的交点和显示端点，以及 12 个安装孔的正面投影中心。运行时用模型角点与当前图像中的面板角点计算单应矩阵。图像角点仍来自模板投影及当前帧校正。

缺少外圈轴线时，只有较高的模板分数加上当前帧纹理配准或三凸棱边缘证据，才允许继续输出正面中心。此时 `axis_center` 为空，`spokes` 为 0。`spokes` 和 `units` 描述外圈的几何观测，外露安装柱和装有能量单元的安装位需要用实拍外观区分，当前程序没有输出库存数量。

组委会公开的 2027 能量单元为独立 STEP 文件。校验后保存在 [model/official/能量单元.stp](model/official/能量单元.stp)。图纸的轴向尺寸为 150 mm，主要套孔为 Ø40 mm。空底座 GLB 上可量到的外露柱端面约 Ø38 mm。两者提供了轴线配准的参照，装配深度仍需单独确认。[RoboMaster 2027 官方发布帖](https://bbs.robomaster.com/article/1970956)

官方 RMUC 2027 场地 STEP 中，红方资源区（`0016_ASM`）和蓝方资源区（`0018_ASM`）分别引用同一空底座（`_0013`）与六个独立能量单元（`0017`）。提取文件保存在 [model/official/stations](model/official/stations)。STEP 保留原装配位姿，蓝方 GLB 的局部原点设在正面三线交点，六个能量单元各为一个网格。 `placements.json` 提供红蓝双方在同一局部基准下的六个装配位姿，可用于分别投影安装位或生成满载、部分取走和空载的渲染样本。

| 值 | 检测依据 |
| --- | --- |
| `rib_edges` | 当前帧通过验证的三条凸棱双边缘 |
| `face_holes` | 用当前帧的安装孔和 CAD 孔位拟合面板单应矩阵 |
| `face_texture` | 通过当前帧的正面纹理配准后投影 |
| `face_edges` | 通过当前帧的面板外沿校正后投影 |
| `face_projection` | 从同视角模板标注投影，位置依赖模板 |

视频默认对正面标记运行扩展卡尔曼滤波。状态量包含二维交点、大小的对数和各自的变化速度，观测大小由指数函数映射到像素。滤波使用置信门限拒绝突跳，连续两帧的大位移相互一致时允许重新捕获。对照原始观测时可以用 `--no-filter`。

`track_state` 为 `measured` 表示滤波器接受了当前帧视觉结果，此时可同时读取 `raw_center` 与滤波后的 `center`。短时丢测时最多外推 0.10 秒，虚线标记仅出现在预览中，JSON 的 `found` 为 false、`center` 为空，外推坐标放在 `prediction`。更长的丢测输出 `lost`。录像来自带叠加图层的画面，实际车载精度还需要独立画面和标定数据验证。

### 装载状态验证

模板中使用 `face_only: true` 时，可省略 `units`。搜索掩膜限制在固定面板附近，并排除明显的青色叠加线条。确认中心仍需当前帧的安装孔、凸棱或面板纹理证据。样本的能量单元开关来自 GLB 网格节点，`installed` 是渲染设置提供的标注。

```bash
blender --background --threads 4 --python tools/render_station_dataset.py -- --output /tmp/station_dataset
python tools/check_station_dataset.py /tmp/station_dataset
```

数据集包含五张独立的模板参考图，以及不同视角和距离下的 15 张留出图，满载、部分取走、清空各五张。另有三张移除机构的背景图。标注包含绿线交点、端点、安装孔像素坐标、虚拟相机内参和毫米坐标系下的外参。程序用留出图评估并打包，结果保存在 `results.json`。

赛场录像继续使用 `match_video/templates.json`。`match_video/templates_face_only.json` 是从同一段实拍生成的仅面板实验模板，低对比度帧仍会漏检。CAD 渲染模板的像素误差只适用于合成验证。

### 立体线框

视频和单图都可以使用 `--wireframe`。全站模板先确定搜索区域，面板角点和交点给出初始姿态。单元轴线提供方向约束。端盖与筒体侧边在各自区域内搜索，可靠的面板交点限制拟合过程中允许的中心偏移。最后根据原 GLB 网格的部件和深度，细化可见轮廓的匹配。端盖、筒身、中央外壳和绿色三线均由同一个三维位姿投影。

`model/station_raster_mesh.npz` 由官方 GLB 减面导出，保留六个单元、中央机构及固定支撑。深度缓冲剔除被其他 CAD 部件挡住的边及出画边界。端盖内部可见的圆环使用 STEP 尺寸。运行时有 C 编译器的 Linux 或 macOS 可自动启用编译后的光栅器，其余环境使用 NumPy。变更 GLB 时可以用下面的命令重建轻量网格。

```bash
blender --background --python tools/export_station_mesh.py
```

黄色表示能量单元，绿色表示中央机构。实线附近有方向一致的图像边缘，虚线显示其余的 CAD 预估轮廓。默认按六个单元均安装投影。已知取走状态时可用 `--wire-slots 1 3 5` 指定剩余安装位，空站传入 `--wire-slots` 且不跟编号。

```bash
python detect_station.py match.mp4 --video --templates match_video/templates.json --roi 494 52 696 527 --wireframe --wire-ignore 120 0 1055 96 --wire-ignore 925 426 236 166 --output wireframe.mp4 > wireframe.jsonl
```

`--wire-ignore X Y W H` 可以重复指定，用于在边缘匹配和光流选点时排除计分栏、地图和其他直播叠加层。输出 `wireframe` 包含各单元编号、像素折线与逐段的 `observed` 标志。`unit_id: null` 表示中央机构。`cad_pose` 包含公共位姿、投影交点及三线端点、假定的安装位和图像边缘支持率。当前投影采用近似焦距，实际毫米位姿仍需实车相机标定。

### 暗光与遮挡视频

对于已定位的单元，在模板指引的杆身两端寻找跨杆身宽度一致的亮度变化。至少三个单元的观测通过一致性检查时，与中央面板一起约束姿态。优先使用双端可见时的杆身中点。中点不足时，仍可用可见的外壳端或端盖端补充，并降低单端观测的权重。图像边缘和 `--wire-ignore` 区域内的采样会被排除。`shaft_observations` 中的 `axial_mm` 标识对应的模型位置，`cad_pose.shaft_slots` 记录当前绝对测量采用的单元。端点证据变弱时，可暂时沿用仍有效的光流。

双端可见时，`shaft_observations.endpoints` 同时记录外壳端和端盖端。求解使用两点沿杆轴的像素距离来约束投影尺度。杆身在画面中的角尺寸较小时，降低长度项的权重，减少端点定位误差的影响。各单元的距离先和当前姿态下的 CAD 投影比较，确认长度明显不一致时，降低该单元的中点和长度权重，减少遮挡形成的短杆身片段对姿态的影响。

视频线框模式按当前帧视觉证据平滑整个三维位姿。低光时增强特征提取用的灰度图。全站匹配较弱时尝试单独匹配面板，再用安装孔、纹理或凸棱验证。已建立跟踪后，用网格深度把图像特征反投影到面板和单元表面。双向光流和 RANSAC 筛选仍然可见的点。有足够的三维对应点时用 PnP 更新位姿，否则用图像的平移、尺度和面内旋转近似更新。相对更新最多持续 1.25 秒。失去可用图像观测后，使用衰减的速度短时预测，最多 0.25 秒，然后停止输出线框。

`track_state` 中的 `measured` 表示融合了当前帧的 CAD 测量，`tracked` 表示由当前帧光流更新，`predicted` 表示短时外推，`lost` 表示丢失。外推时 `found` 为 `false`，轮廓全为虚线。`--no-filter` 可用于生成逐帧拟合基线。先遮挡后进入画面的目标仍需可靠的面板或整站观测来初始化。

```bash
blender --background --threads 3 --python tools/render_station_occlusion.py -- --output /tmp/station_occlusion
ffmpeg -framerate 20 -i /tmp/station_occlusion/frames/%04d.png -vf 'noise=c0s=6:c0f=t:c0_seed=471' -c:v libx264 -crf 18 -pix_fmt yuv420p /tmp/station_occlusion/dark_blender.mp4
```

渲染输出包含每帧的相机真值、曝光和遮挡状态。场景包含曝光变化、前景局部遮挡，以及两段不同长度的全遮挡。编码步骤加入固定随机种子的亮度噪声。

## CPU 版合成数据与 YOLO Pose

Blender 4.3 在后台读取官方 GLB 的中央机构和六个独立能量单元。每张图保留相机内外参、已安装单元、遮挡状态，以及前盖六角和三线交点的 7 个 CAD 点投影。前盖目标框由六角投影得到，并检查 Blender 实例掩膜和点可见性。可见点写入 YOLO Pose 标签，遮挡或裁出画面时将对应点标为不可见。具体原因记录于 `meta`。

在独立环境安装训练依赖，避免混装两个 OpenCV 包：

```bash
python -m venv .venv-pose
. .venv-pose/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ultralytics==8.3.168 opencv-python==4.14.0.94 numpy==2.5.5
curl -fL -o yolo11n-pose.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt
```

```bash
blender -b --threads 2 --python-exit-code 1 --python tools/render_station_pose.py -- --out pose_data --counts 320 40 40
python tools/prepare_station_pose.py pose_data
python tools/train_station_pose.py pose_data --weights yolo11n-pose.pt --out runs/pose/station_cpu --epochs 20
python tools/evaluate_station_pose.py synthetic pose_data runs/pose/station_cpu/weights/best.pt
```

设为 `--counts 38 5 5` 和 `--epochs 2` 可做流程冒烟。渲染使用固定种子并支持同目录补齐样本。已有使用相同前盖坐标的渲染集可用 `python tools/prepare_station_pose.py pose_data --reuse-renders previous_pose_data` 生成七点标签。各划分种子独立。图像后处理加入轻微运动模糊、噪声、暗角、背景灯点、压缩和目标上方的模拟计分栏，复查已生成的标注和相机投影。台座保留、中央机构移除的图像用作背景负样本，中央机构保留且六个单元全部移除时，前盖可见的图像仍为正样本。

实验模式通过两个参数开启：

```bash
python detect_station.py test_clip_108_frames.mp4 --video --templates match_video/templates.json \
  --wireframe --roi 494 52 696 527 \
  --wire-ignore 120 0 1055 96 --wire-ignore 925 426 236 166 \
  --wire-ignore 116 177 265 293 --wire-ignore 1024 110 157 24 --wire-ignore 1024 236 109 57 \
  --pose-model runs/pose/station_cpu/weights/best.pt --pose-keypoints pose_data/keypoints.json \
  --output hybrid.mp4 > hybrid.jsonl
```

至少 5 个前盖点通过检查且包含至少 4 个角点时，用带异常点筛除的平面 PnP 求解，并将整站 CAD 投影回图像。关键点置信度、几何内点和当前图像边缘均通过检查才把 YOLO 位姿交给跟踪器。证据不足时走原 OpenCV 检测，现有光流和有时限的预测负责连续帧。JSONL 的 `measurement_source` 表示交给跟踪器的绝对测量候选，最终状态由 `track_state` 给出。YOLO 候选同时记录内点编号、数量和重投影 RMS。定位数据里的毫米位姿仍使用现有近似相机内参。

用相同视频、ROI 和忽略区运行基线后，对比同一组手标点：

```bash
python tools/evaluate_station_pose.py field baseline.jsonl hybrid.jsonl manual_results.json \
  test_clip_108_frames.mp4 --comparison comparison.mp4 > field_evaluation.json
```

实拍评估在同帧手标上分别计算前盖角点和杆身中点的中位数与 p95。交点参考位置由手标角点的平面单应计算。评估同时统计全部视频帧中可用的绝对测量和光流跟踪覆盖。只有 p95 下降、覆盖不下降且实际采纳了 YOLO 测量，评估才会判定有启用依据。

下载版的七点权重和坐标位于 `weights/`。原测试视频、两版逐帧输出、手标和评估结果位于 `verification/`。将项目包和 GLB 模型包解压到同一目录，使两个 `mining_station/` 目录合并。
