# 七点实时稳像
在原 A11 的 Python 环境运行 python test_stable.py。默认权重是本次上传的 best.pt。输入原片 test.mp4，其他原片使用 python test_stable.py --video "D:/clip.mp4" --out check2。不要输入已经画线的 result.mp4。
python test_stable.py --replay 只回放随附原片和同一权重 768 推理的 best.json，不重新调用模型。python measure.py 复算报告。
output/stable.mp4 保留原画幅。compare.mp4 左与中使用相同裁切，右侧额外将画面锁定在滤波中心，只用于观看。points.csv 中 raw 和 stable 均为原始像素，顺序为左、左上、右上、右、右下、左下、中心。每次执行会覆盖同名结果。
Tracker.step(frame, pts) 输入当前 BGR 图像和 7×2 像素数组，缺失传 None。以面板边缘附近 LK 前后向光流和 RANSAC 估计移动、旋转及缩放，结合单应投影约束和自适应更新。INIT 为初始化或重置，TRACK 为融合，FLOW_ONLY 表示没有可用检测的短时光流外推，最多两帧，LOST 返回 None。此为视觉实验，不能单凭状态驱动底盘。
report.txt 中前后两组为原始与滤波结果。d2 是逐帧二阶差分，受相机运动影响。motion residual 是中心位移减去上方白色壳体局部模板位移的模长，受透视及模板误差影响。lag 相关只检验整帧时移，不测系统耗时。九帧参考中心由手标角点推导。所有测量只针对这段视频。
