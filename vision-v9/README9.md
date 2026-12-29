# V9 单目区域跟踪实验

使用 DLR 原版 M3T 的 RegionModel、RegionModality、颜色直方图、渲染和导数计算。自写 C++ 摄像头适配、阻尼六自由度更新与 Python 离线融合，未使用完整 Tracker。上游 https://github.com/DLR-RM/3DObjectTracking/tree/f02106186a1e756450226b3b793e309506817c58/M3T 。上游源码、二进制、权重和原视频不在包内。

将 V8.zip、V81.zip、V9.zip 解压至同一目录。已有逐帧结果，可直接复核，不需要编译。

    python compare9.py 9free 9prior 9single
    python audit9.py 9fit
    python audit9.py 9lock
    python jitter9.py

## 完整重跑

Linux 需 g++、pkg-config、OpenCV4 开发包、Eigen3、OpenMP、GLEW、GLFW3、OpenGL、Python numpy 与 opencv-python。上游源码需含 third_party。以下是标准安装环境的构建入口。本次云端使用 Debian 13 临时展开的开发包、显式链接 OpenCV 4.10 和虚拟显示器，未在另一台机器验证 pkg-config 脚本。

    git clone https://github.com/DLR-RM/3DObjectTracking.git
    git -C 3DObjectTracking checkout f02106186a1e756450226b3b793e309506817c58
    bash build9.sh 3DObjectTracking/M3T
    LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a bash replay9.sh clips
    python preview9.py clips

clips 下按 V8 约定放置两个子目录及原片。只支持现有录像缓存。首次运行生成 162 视角模型。修改几何后需换新工作目录，给两个 shell 脚本传入相同的第二参数。不要复用旧 inlays.bin。没有执行器接口。

## 读取结果

*9free.csv.gz 为每连续四个有效帧用首帧初始化，其余三帧不读取位姿更新，缺失帧重置。该实验不代表无条件全程跟踪。第一段中心与 V8.1 相差 P95 48.01 px，差异最大集中于 256、270、273–275。第二段 1.73 px。V8.1 并非真值。不要用 free 替换主检测。

*9prior 和 *9single 每次有当前帧观测都重置位姿，分别沿用和重新初始化颜色。报告的 ms 仅含 M3T 初始化或迭代，不含解码和检测。候选轨迹只对有基线观测的帧做融合。缺失时的延续仅作诊断，16 个候选只有 f9e 472、521 和 09d 428 通过附加检查，均没有写入正式有效位姿。详见 gap9.txt。

*9fit 在六边形对角长至少 100 px 时按区域响应、面板支持和嵌条对比选择候选。第一段采用单帧颜色 123 次，沿用颜色 62 次。两个 C++ 分支计算与后续选择耗时之和的中位数 3.41 ms，P95 6.57 ms，不是整机端到端延迟。第二段最大约 87 px，全部保留基线。直接采用 fit 导致低运动中心位移 P95 由 0.372 上升至 1.713 px，故未选用。

*9lock 是建议查看的试验输出。保持原中心视线，旋转与相对深度修正按运动自适应平滑。valid=1 仅表示有有限候选，绝非可执行信号。原置信状态见 *81final.csv.gz，未提升任何状态。低运动 133 对相邻帧中心位移 P95 保持 0.372 px，嵌条角点位移 P95 0.530→0.537 px。第一段有复核的 84 帧中 62 改善、16 变差、6 不变。单块可见嵌条中心偏差中位数/P95 从 2.834/4.741 降至 2.487/4.418 px。第 275 帧从 0.74 变为 1.04 px。第二段 89 帧不变。

这些是已用于研发的 V8 复核样本，非独立测试。用 V8 的 CAD 37 点扩展轮廓生成六块 1 mm 厚代理薄片，厚度是渲染假设，未加载整站实体网格。单目未标定，子像素变化可能小于标注不确定度。没有证明真实深度或底盘对位精度提升。near9.mp4 显示第一段第 249–556 帧，左右共用同一裁剪，所有投影含不可见边，未显示置信等级。
