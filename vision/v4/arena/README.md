# 赛场合成视频基准

在 vision-v4 根目录使用带 PyTorch、Ultralytics、OpenCV、NumPy、SciPy 和 ModernGL 的环境。需要 EGL、FFmpeg 和 libx264。以下命令在 Bash 中执行，输出目录要与源码分开。重复运行会覆盖同名产物。

```bash
export PYTHONPATH=.
A="$PWD/vision/v4/arena"
D="$PWD/../arena-output"
python "$A/render.py" "$D"
python "$A/verify.py" "$D"
python "$A/appearance.py" "$D"
python "$A/infer.py" "$D" v3
git worktree add --detach "$D/base" 91a035d4
(cd "$D/base" && python "$A/infer.py" "$D" original)
python "$A/infer.py" "$D" current
python "$A/pose.py" "$D"
python "$A/report.py" "$D"
```

## 场景和光学模型

取矿站、可拆单元、安装框架和地板使用 vision/render 的 Blender 场景导出网格。使用 4× MSAA 和六盏有方向衰减的灯，按 CAD 材质区分黑色面板与凸筋、上方灰色外壳、扩散嵌条、套筒和端盖。在筋上使用程序绘制的字标。高光使用半角向量及宽条反射近似。摄像机加入光晕、离焦、传感器噪声和 H.264 压缩。

三段各 72 帧，1280×592，30 fps。approach 满载，从 1.38 m 接近至 0.52 m；crossing 装 1、3、5 号单元，横移视角从 −36° 到 +32°；glare 空载，照明先增强再减弱。距离为相机坐标系 Z 分量。第一、三段有青色 HUD。每段使用 vision/cad/empty.mp4 第 6、12、20 帧之一的局部照片作为远景，固定在三维平面，越界以镜像延拓。无实拍取矿站贴图或训练。场景是面向视觉的近场模型，未加载完整 Gazebo 场地。未测量现场 BRDF、遮光和灯具功率。appearance.py 仅对照三组相近尺度的照片亮度，不能证明材质与赛场等同。

## 参考和指标

每段同名 JSONL 中每行一个零基帧，points 为左、左上、右上、右、右下、左下和三筋交点。坐标单位为像素，左上像素中心 (0,0)。参考直接使用 station_geometry.json 的毫米坐标。view 为米制世界到 OpenGL 相机矩阵，R 与 t_mm 是标志系到 OpenCV 相机的刚体变换。K 主点 (639.5,295.5)，焦距 930 px，无畸变。verify.py 使用与渲染相同的顶点程序读取裁剪空间坐标，并检查 OpenCV 投影及视频帧数。角点为虚拟直边交点，即使被遮挡也保留投影。数值一致性不涵盖 CAD 定义误差、像素采样、真实镜头或遮挡。

infer.py 只读视频。V3 realtime 跳过静态模板构造，原版与当前 V4 均用 Hybrid 和 HUD 遮罩，均不提供内参。每段重置跟踪器。summary.csv 中 available 为有输出帧，common 要求三者均有输出，confirmed 仅计该算法确认帧。observed、confirmed 和 frames 是筛选前的计数，scored 为计分分母。外角误差先取每帧六点欧氏距离中位数。pose.py 单独为当前 V4 提供 K，三维误差仅计实际输出位姿的帧。comparison.mp4 是以参考中心裁切的展示画面，粉色为 CAD，仅用于回放。arena.mp4 无重编码拼接三段源视频。

## 首次运行记录

场景实现 baa08ab5，校验和评估脚本 59b31044，识别基线为 91a035d4 与 bcd116ac。每段跟踪器独立初始化。共 216 帧、1512 个点，着色器输出与参考投影最大差异 0.000030 px。对共同的 210 帧，中心和外角误差中位数分别为 V3 realtime 2.86 / 3.09 px，原版 V4 1.77 / 1.96 px，当前 V4 5.18 / 5.62 px。横移时当前版中心中位误差 12.77 px，原版 2.08 px。该对比同时改变了原始七点保护和光流融合，不能单独归因。

当前版使用已知内参时输出了 213 帧位姿。平移误差中位数 4.17 mm、P95 22.97 mm，旋转误差中位数 3.87°、P95 7.15°。强光空载段平移 P95 28.90 mm。此处评估相机系位姿，未测试底盘闭环。训练与渲染共用 CAD 网格，不能把该精度外推至真实赛场。
