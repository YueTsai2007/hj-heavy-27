# RoboMaster 取矿站视觉定位

本分支在原有重装仿真项目下增加独立视觉实验。建议先用录像检查七点定位，再运行对位仿真。各目录是独立实验快照，请在对应目录运行，避免混用同名模块。

| 目录 | 内容 |
|---|---|
| [fusion](fusion/README.md) | Fusion V3 七点跟踪、光流恢复、几何精修、两段赛场录像输出及逐帧结果 |
| [docking](docking/DOCKING.md) | V3.1 平面 PnP 多解处理、EKF、相机到车体变换和速度建议 |
| [A11](A11/README.md) | 七点训练集、生成脚本、训练与视频核验 |
| [inlays](inlays/pilot/README.txt) | YOLO26n-Seg 嵌条分割试训、权重与实测记录，data 存放 2000 张标注图 |
| [render](render/RENDER.md) | 场景和灯光生成器、原六块嵌条改白的 GLB |
| [opencv](opencv/README.md) · [cad](cad) | 传统视觉、CAD 投影和早期匹配实验 |
| [logs](logs) | A11 逐帧坐标、人工参考和诊断数据 |

## 开始

安装与硬件匹配的 PyTorch 和 torchvision，建议 Python 3.11，视频编码需要 FFmpeg。以下命令从仓库根目录执行。

```bash
cd vision/fusion
python -m pip install -r requirements.txt
python checks.py
python test.py --video sample.mp4
cd ../docking
python -m pip install -r requirements.txt
python dock_checks.py
python simulate.py
```

## 分割实验

![合成图](render/arena_inlay_preview.jpg)
![赛场抽帧](inlays/pilot/real.jpg)

分割与七点跟踪分开评估。局部输入为面板宽约 2.5 倍的方形裁图。试训用 400 张、192 像素、5 轮。独立合成测试集 200 张，掩膜 mAP50 为 0.899，mAP50–95 为 0.509。真实录像只评估已有定位的 603 帧，阈值 0.25 下 340 帧超过六个预测。中央横条、强光及重复分割会产生误检，数量不能作为定位正确率。

## 使用边界

未标定实车相机和安装外参。仿真参数仅作示例，未连接电机，需独立验证停车距离和失效保护。历史生成及评估脚本可能依赖原始工作目录、录像或外部 CAD。未打包原始 STEP。Ultralytics 权重、RoboMaster 模型及赛事画面的权利归各自权利人，使用前请核对适用许可。

## 版本与复测

[历史版本](history) 保留早期 V5–V8 匹配、A11 稳定性与恢复实验、Fusion V1/V2 等代码与结果，省略部分重复媒体。历史脚本所需输入文件见各目录说明。建议从 fusion 和 docking 开始。

在已安装对应 PyTorch 的环境中，从仓库根目录运行以下命令测试嵌条局部视频。

```bash
cd vision/inlays/pilot
python -m pip install -r requirements.txt
python predict_roi.py /path/to/cropped.mp4 --conf 0.5
```

七点数据共 5700 张，嵌条数据共 2000 张。二者标签定义不同，训练时请分开使用。
