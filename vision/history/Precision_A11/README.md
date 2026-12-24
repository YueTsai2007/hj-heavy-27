# 取矿站 Precision A11 七点跟踪与短时恢复

建议 Python 3.11，安装适配显卡的 PyTorch 和 torchvision，再运行以下命令。默认优先使用 CUDA，缺少 CUDA 时用 CPU。生成视频需要 PATH 中有 FFmpeg 和 libx264，也可以加 --no-video 跳过编码。

```
python -m pip install -r requirements.txt
python test.py --video sample.mp4 --out results
```

可用 --weights 指定同点序的模型。输出同名 CSV、JSONL、MP4。像素坐标相对原始视频左上角，帧号从 0 开始。x0 到 x5 为面板六角，x6,y6 为中心，点序见 keypoints.json。视频顶部新增 48 像素状态栏。紫色旧版轮廓仅在发布的对比录像中出现。黄色为当前输出，蓝框为搜索区域。绿色中心表示 confirmed=1，橙色为临时输出。

- INIT 为初始化。TRACK 为主路跟踪。RECOVER 为上沿配准引导的多尺度 YOLO 重检，通过几何和外观检查后输出。
- TEMPLATE 为短时模板辅助跟踪，最长 0.5 秒。FLOW_ONLY 为光流续跟。两种状态均无当前帧有效模型观测，不确认。LOST 和 VERIFY 不输出坐标。
- confirmed 需要连续两次有效观测，INIT 重新开始计数。accepted_score 是检测分数，不能代替 confirmed。使用时请忽略未确认帧，确认也不保证几何精度。尚无相机标定，不能直接将像素作为底盘位移。

本次对两个完整视频使用 Recovery A11 的缓存坐标，在原始画面执行 align.Precision.step。test.py 从头推理，无缓存依赖。两个 npz 文件是第一段第354和450帧外壳模板。中央区域置零。四尺度相关搜索后用 ECC 做仿射配准，分离平移和外形修正，平滑修正量。目标宽度小于60像素时停止模板搜索，低于48像素清除修正。双模板增加计算开销，未验证实车实时性。

metrics.txt 每段依次为旧版与新版。中心参考由人工六角与 CAD 单应投影得到，评估帧为366、378、390、402、414、426、438。模板帧未计入，评估帧参与过算法开发，不能代表独立测试。第二段缺少手标。d2 是所有连续有效三帧坐标二阶差分模长的中位数及95分位，包含真实运动。shift 为修改距离。summary.txt 数字行依次为首帧、末帧、区间长度、有输出、光流、最长缺失、确认数、重检数、模板续跟数。CSV 为完整逐帧坐标。运行 python verify.py 可从 CSV 重算误差。comparison.jpg 为第一段九帧的手标红线与新版黄线，顺序从左到右、从上到下，首尾是模板帧。
