# 取矿站 V5 开发版
安装与设备匹配的 torch、torchvision，另装 ultralytics==8.4.234、numpy、opencv-python。Python 3.12。解压后在本目录运行。

    python v5.py test.mp4
    python score5.py
    python compare5.py
    python cold5.py
    python -c "from v5 import run;run('empty.mp4',output='negative5.json')"

任意视频用 python v5.py 视频路径，默认写 v5.json。用 python v5.py test.mp4 best.json 可从检测缓存重新运行。score5.py 和 compare5.py 仅限随附 test.mp4，V4 结果为 fused.json。cold5.py 每次清空历史，使用 YOLO 缓存。negative5.json 为 92 张离场抽样，源视频其他帧用于微调。三栏视频同一裁切区域由 V4 中心选定，不体现相对整帧的绝对运动，绿色三线为根据七点投影得到的示意。

V5 继承 V4。近距离可用上部亮片和暗面轮廓辅助初始化。fit5.py 对正面 CAD 特征点做带约束的二维拟合，使用六边和三条凸棱边缘的方向距离场，非完整三维网格渲染。亮线覆盖时有限度使用清晰帧偏差修正。适合接近正面且上沿可见的目标。cad 表示采用配准，fallback 表示保留 V4，lost 无输出。
pts 为左、左上、右上、右、右下、左下、中心的原图像素。pose 为独立 IPPE + EKF 估计，t 毫米、r 旋转向量弧度，fit_px 为滤波前重投影误差。估算焦距 1.14 倍画宽、零畸变，禁止依赖该假设判断实车精度。没有运动控制。
手标九帧只用于开发与评估，中心由六角点推导，不是独立凸棱交点真值。result5.txt 两组依次为 V4 和 V5，数组为逐帧中心误差，随后是中心、角点中位数。jumps 是帧间位移（含实际运动）。cold5.txt 为帧号、模式、冷启动中心误差。未测静止抖动及实车距离精度。
