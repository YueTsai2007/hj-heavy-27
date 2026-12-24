# V6 面板凸棱配准实验版
Python 3.12，匹配硬件的 torch、torchvision，ultralytics==8.4.234、numpy、opencv-python。解压后在本目录执行。

    python v6.py test.mp4
    python compare6.py
    python score6.py
    python bolts6.py
    python quality6.py
    python v6.py empty.mp4 negcache.json neg6.json

自有视频用 python v6.py 输入.mp4，默认覆盖 res6.json。复测可用 python v6.py test.mp4 best.json 读取缓存。对比脚本只适用于附带的 test.mp4 与原有 V5 数据，输出 side6.mp4 与 frames6.jpg，三个窗口均以 V5 中心裁切。仅运行 v6.py 做识别，不需要手标或旧结果。

YOLO26n-Pose 提供候选区域和粗尺度。利用 GLB 凸字区域的局部坐标估计交点及水平轴，测量上沿和下沿的亮度变化。用上方左右各一枚螺钉的亮斑约束单应性，其他螺钉不参与。三条凸棱中横棱及至少一条斜棱需通过局部对比度检查。每帧独立计算二维点。IPPE 与 EKF 沿用 Fusion.pose。字标不亮、侧视或遮挡时可能漏检。近似共面模型，未做相机标定，焦距按图宽 1.14 倍估算，没有实际底盘控制。

pts 是左、左上、右上、右、右下、左下、中心像素。tips 是投影的三条短线末端。mode 为 bolts 或 relief，lost 无测量。pose 为独立位姿估计，相机坐标 t 单位毫米，r 为旋转向量弧度。第 36 帧 pose 为空，不可视作运动依据。

score6.py 按旧九帧手标计算，中心为六角点推算值。bolts6.py 中的四帧点由助手在增亮画面上点读，坐标相对裁剪原点 (600,200)，统计第 2、4 个未参与配准的点。每版末行是中位数、最大误差。quality6.py 是亮度检查，不是真值误差。开发时看过上述画面，非盲测。92 张背景来自另一段视频的离场抽样，其他帧参与过微调。不能推断实车精度。
