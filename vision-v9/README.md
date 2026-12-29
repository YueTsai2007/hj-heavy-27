# 取矿站单目视觉 V9

本目录独立于原有 V5 C++ 工程。V9 在 V8.1 的投影上使用 DLR M3T 区域跟踪，测试六块嵌条的近景修正。当前版本只用于离线实验，不能直接驱动底盘。

- [近景对比视频](near9.mp4) 左侧 V8.1，右侧 V9，第一段录像第 249–556 帧。
- [实验结果与完整构建说明](README9.md)
- [C++ 区域跟踪接入](m3t9.cpp) · [融合策略](fuse9.py) · [中心约束](lock9.py)
- [V8 评测条件](README8.md) · [V8.1 图像验证](README81.md)

## 使用已保存的逐帧数据复核

在本目录执行以下命令。需要 Python 3、NumPy 和 OpenCV，复核无需原视频或 GPU。三个压缩包按顺序解压到同一临时目录，避免覆盖源码。

```bash
sha256sum -c SHA256SUMS
work=$(mktemp -d)
for f in V8.zip V81.zip V9.zip; do unzip -oq "$f" -d "$work"; done
cd "$work"
python compare9.py 9free 9prior 9single
python audit9.py 9lock
python jitter9.py
```

第一段 84 个复核样本中，单块嵌条中心偏差中位数由 2.834 降至 2.487 px。第二段因目标较小沿用原解。复核样本参与过开发，未验证绝对位姿精度。原始录像、模型权重、第三方 M3T 源码和编译产物未随包发布。

## V9.1 可选圆角网格实验

[说明](README91.md) · [增量包](V91.zip) · [断跟复核图](review91.jpg)。V9 仍为默认。复核时在上面三个 ZIP 后解压 V91.zip，详见 README91.md。

## V9.2 中央面板短时跟踪

[实验说明](README92.md) · [增量包](V92.zip)。在 V9.1 基础上解压，运行 `python check92.py` 复核。只提供二维预测与一致性检查，未放宽对位条件。
