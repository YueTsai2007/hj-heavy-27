# 取矿站七点融合 V4

用 Python 3.12、与设备匹配的 torch 和 torchvision、ultralytics==8.4.234、numpy、opencv-python。解压后在本目录执行。

    python fusion.py test.mp4
    python score.py
    python compare.py
    python -c "from fusion import run;run('empty.mp4',output='negative.json')"

换视频时执行 python fusion.py 文件路径，输出 fused.json，覆盖同名文件。score.py 和 compare.py 仅用于随包的 test.mp4，原始检测为 best.json。compare.mp4 为左右裁切对比。使用缓存复测可执行 python fusion.py test.mp4 best.json。

best.pt 是上一版三轮微调的 YOLO26n-Pose。每帧按 512 推理，候选置信度至少 0.25。初始锁定依赖嵌条几何，随后用最近 45 次有效匹配估计相对 YOLO 偏差的中位数，用面板单应性、双向光流约束七点。无足够几何历史时已锁定的短时回退可能标为 yolo。连续丢失超过三帧清空历史。IPPE 比较平面候选并用 EKF 创新筛选，缺测时只保留内部预测，不发布预测位姿。

pts 为左、左上、右上、右、右下、左下、中心，单位为原图像素。视频三条短线为中心方向示意。pose 是单独的相机相对位姿，t 为毫米，r 为 Rodrigues 旋转向量，fit_px 是滤波前重投影 RMS。位姿缺失用 null 表示。七点图显示二维融合结果，非 EKF 重投影。默认焦距为画宽的 1.14 倍，零畸变，推算距离不可作为实际闭环控制依据。

9 帧手标的中心由六角点单应性推导。手标仅用于开发评估和选方案，未输入运行时。此片段用于调试，非盲测。empty.mp4 是另一段比赛转播的离场抽样，92 帧非连续，来源视频其他帧参与过微调。无目标测试从清空历史开始。需另测场景切换、严重遮挡及极近距离冷启动。metrics.txt 的 jumps 含真实运动，不能当作静止抖动。
