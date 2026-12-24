# 取矿站相机相对位姿 V3

Python 3.10+，安装 numpy 和 opencv-python。解压后在当前目录运行。原视频和旧版回放另备。

    python final3.py 原视频.mp4
    python metrics_v3.py
    python test_v3.py 原视频.mp4
    python compare_v3.py 原视频.mp4 field09.mp4

final3.py 按帧读取原视频，生成 final3.csv。其余三个工具用于本次 960×448、30fps 的 09d1 视频，依次统计、注入黑帧测试、生成左右比较视频 /tmp/v3view.mp4。template09.csv 是此前同视频第 690 帧模板匹配的二维参考，仅用于对照统计。field09.csv 是旧版日志。

- measured 为当前帧 IPPE 解经 EKF 更新。fit_px 是滤波前嵌条重投影 RMS，u,v 为滤波后中心。x,y,z 为目标原点在 OpenCV 相机坐标系的位置估计，单位毫米，rx,ry,rz 为 Rodrigues 旋转向量，单位弧度。
- predict 为短时外推，panel 为模板跟踪，confirm 为待确认，lost 为无可用输出。panel_x,y 在观测帧来自几何投影，缺测时来自模板。缺值留空。
- 仅在画面中间一半宽度寻找初始嵌条组合，首次确认需要至少五条。模板覆盖面板及邻近边缘，搜索尺度和图像内旋转，不包含大侧视透视模板。完全看不到嵌条时无法冷启动。
- 默认焦距为画宽的 1.14 倍，零畸变。未标定，未接入运动指令。实际应用前需替换内参、去畸变并标定相机到底盘变换。不能把预测当作实测。
