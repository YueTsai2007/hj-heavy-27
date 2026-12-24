# A11 取矿站七点数据集

完整解压到新目录，保留旧工程便于对照。训练请在 A11 目录执行。环境沿用 StationPose，先安装适配 CUDA 的 PyTorch 和 torchvision，再安装 requirements.txt。工程使用相对路径，训练时自动写本机配置。

    python -m pip install -r requirements.txt
    python train.py --check
    python train.py
    python test.py
    python evaluate.py --split val

默认从随包 stage2.pt（之前用户提供的第二阶段权重）微调，GPU 0、768、batch 8、最多 20 轮、初始学习率 0.00012、早停 8。显存不够加 --batch 4。保留了 --epochs2 选项，默认不进行第二阶段。参数是起始建议，尚未训练 A11。建议先在同一环境分别用 --weights stage2.pt 和新 best.pt 比较。test.py 和 evaluate.py 未指定权重时优先读 latest.txt，否则读 stage2.pt。新视频请用 --video 指定，不要覆盖 test.mp4。

## 文件
- data/images 和 data/labels 各有 train、val、test。单类别，960×444。空文件是无目标负样本，别删除。data/audit.json 提供逐图来源、相机矩阵、关键点和遮挡信息。keypoints.json 为毫米坐标。A11.jpg 为抽样预览，彩色点仅在右侧放大图。黄色外点，绿色中心，红色为界面遮挡点。
- 左、左上、右上、右、右下、左下、三棱交点。外角按圆角相邻直边延长交点定义，可能位于圆角外。YOLO 每行 class cx cy w h 后跟七组 x y v，坐标归一化。v=1 表示已知位置被新增青色线覆盖或紧邻其边缘，v=2 为未标遮挡。薄线、运动模糊和亮度不等于光学可见性真值。Ultralytics 对 1、2 都使用坐标监督。
- cad 为 A10 重处理，保留原划分，未把旧验证或测试图片挪去训练。close、arena 为新相机视角渲染。composite 为独立渲染的站体叠加真实比赛背景。empty 与 hard_negative 均无站，后者专门加入圆环或六边形，部分 empty 也带圆环。背景来自另一段 09d1 开头的赛场录像，按时间段划分并留有空隙。背景会裁切、缩放、变亮或变暗，部分镜像。复用同一帧只限同一划分。无新增实拍人工七点标签。
- audit.py 对投影、标注结构、几何顺序、背景隔离、完整图片 SHA256 及 256 位缩略图哈希距离做检查。近似哈希只能筛查相似图，不能保证场景彼此独立。几何误差不代表真实场地精度。
- evaluate.py 单独输出无站误报、遮挡、近距等分组指标。建议只在最终选定权重后执行 python evaluate.py --split test。test.py 中的 108 帧原片没有加入本数据集。它用于之前的问题分析，且只有九帧人工外角参考，不能作为盲测。已有起始权重的历史数据与本次背景素材可能同源。
