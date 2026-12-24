# 取矿站 A11 七点跟踪与短时恢复

建议 Python 3.11，安装适配显卡的 PyTorch 和 torchvision，再运行以下命令。默认优先使用 CUDA，缺少 CUDA 时用 CPU。生成视频需要 PATH 中有 FFmpeg 和 libx264，也可以加 --no-video 跳过编码。

```
python -m pip install -r requirements.txt
python test.py --video sample.mp4 --out results
```

可用 --weights 指定同点序的模型。输出同名 CSV、JSONL、MP4。像素坐标相对原始视频左上角，帧号从 0 开始。x0 到 x5 为面板六角，x6,y6 为中心，点序见 keypoints.json。视频顶部新增 48 像素状态栏。紫色旧版轮廓仅在发布的对比录像中出现。黄色为当前输出，蓝框为搜索区域。绿色中心表示 confirmed=1，橙色为临时输出。

- INIT 为初始化。TRACK 为主路跟踪。RECOVER 为上沿配准引导的多尺度 YOLO 重检，通过几何和外观检查后输出。
- TEMPLATE 为短时模板辅助跟踪，最长 0.5 秒。FLOW_ONLY 为光流续跟。两种状态均无当前帧有效模型观测，不确认。LOST 和 VERIFY 不输出坐标。
- confirmed 需要连续两次有效观测，INIT 重新开始计数。accepted_score 是检测分数，不能代替 confirmed。使用时请忽略未确认帧，确认也不保证几何精度。尚无相机标定，不能直接将像素作为底盘位移。

本次回归复用上一版两个完整视频主路逐帧输出，对原画面运行新增恢复分支。test.py 则从原视频开始重新推理。summary.txt 各区间含首尾，out 为选取的连续输出区间。f9e 和 09d 对应原视频文件名前缀。两段录像参与调参，部分背景用于训练，缺少完整手标，统计只说明连续性。check.jpg 为开发时裁剪检查图，绿色小点仅表示坐标位置，确认情况以 CSV 为准。
