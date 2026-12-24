# Vision V4 — 零模板、曝光自适应 3D CAD 识别与对位（WIP）

> 本分支新增 [Guided 运行方式、实拍回放和仿真评估](GUIDED.md)，使用 `--fusion guided` 启用。

> 当前默认恢复原版 V4。新版平移修正可用 `--fusion adaptive` 开启，详见[五组消融及视频评估](eval/ablation/README.md)。

> **分支与隔离说明**：本版本独立开发于 Git 分支 `vision-v4`，所有代码、权重与评估产物仅位于 `vision/v4/` 下，**未修改**原有 `vision/fusion/`、`vision/docking/`、`vision/cad/`、`vision/render/` 等任何目录（`git diff --stat vision -- ':!vision/v4'` 为空）。  
> **纯仿真约束**：不使用任何实拍训练集或实拍静态模板（区别于 Fusion V3 的 `354.npz` / `450.npz`）；实拍视频（`benchmark.mp4`、`empty.mp4`、`sample.mp4`）仅作零样本评估。  
> **当前状态**：ROI 网络已续训至第 20 轮。训练、实拍、合成和闭环结果见 [基准报告](BENCHMARK.md)。

---

## 架构与模块清单

- **3D 几何与投影桥接**
  - [`cad_model.py`](cad_model.py) & [`station_geometry.json`](station_geometry.json)：从 `vision/fusion/visual_landmarks.json` 与 `vision/render/0.npz` 提取统一 3D 模型（前面板六边形 6 角点 + 中心筋节点 + 12 螺钉孔 + 6 非共面斜面灯条 `z ≈ -28.2 mm`），并实现 `gl_view_to_cv_pose`（对 `vision/render/engine.py` 校验：中位质心误差 `0.268 px`，中位 IoU `0.931`）。
- **纯仿真渲染与 Stage-2 轻量化网络**
  - [`synth/renderer.py`](synth/renderer.py)：包装 `vision/render/engine.py`，补充浮点前景剪影与线性深度 FBO 输出及精确 3D/2D 真值。
  - [`synth/generate.py`](synth/generate.py)：域随机化 `192×192` ROI 数据生成器（暗/常/过曝、0–6 能量单元、眩光、遮挡、模糊、噪声、JPEG 压缩）。全量缓存 `train=2000 / val=250 / test=200` 位于仓库外 `~/.cache/vision_v4_synth`。
  - [`roi_net.py`](roi_net.py) & [`synth/train_roi_net.py`](synth/train_roi_net.py)：`ROIRefinerNet`（`131,662` 参数，CPU 单帧 ~4 ms），同时预测 6 槽位灯条掩膜 + 前六边形掩膜 + 7 关键点 DSNT 热力图。
  - [`weights/roi_refiner.pt`](weights/roi_refiner.pt)：纯仿真权重（Epoch 20，验证集关键点误差中位数 0.93 px）。
- **运行时识别、跟踪与对位**
  - [`detector.py`](detector.py)：复用只读 Stage-1 权重 `vision/fusion/best.pt`，采用曝光不变相对对比度校验 `verify_station_patch`（去除旧版绝对暗度阈值），并限制每帧搜索预算。
  - [`refiner.py`](refiner.py)：曝光自适应六边提取 + 扇区约束 6 灯条提取（支持 `hybrid` / `geometric` 双模式）+ 6 灯条与六边形联合 6-DoF Levenberg-Marquardt 精修 + 双 IPPE 分支 + SQPNP 消歧。
  - [`pose3d.py`](pose3d.py)：12 维左误差 3D EKF（`[t, r, v, w]`），支持底盘里程计 SE(3) 伴随运动预测与按几何支撑度自适应调整测量协方差 `R`。
  - [`tracker.py`](tracker.py)：低滞后 `StationTrackerV4`（去除 V3 四层串行 2D 平滑滞后，提供不触发 `confirmed` 的短时双向 LK coast）。
  - [`docking.py`](docking.py)：加固平面 3-DoF 对位控制器 `DockV4` 与 `teach_goal`（同时评估运动先验与视觉位姿的 Huber 残差以修复 V3.1 轮子打滑锁定 bug，支持 7 关键点 + 6 灯条联合优化与传输延迟补偿）。
  - [`stream.py`](stream.py) & [`cli.py`](cli.py)：统一最新帧采集流（含 `captured_at`、`dropped`、`frame_age_ms`）及视频/摄像头命令行入口。
- **测试与评估**
  - [`tests/test_v4.py`](tests/test_v4.py)：单元测试（CAD 投影、曝光自适应六边、3D 灯条 IPPE 消歧、3D EKF 与里程计、对位安全门与轮子打滑恢复）。
  - [实拍](eval/eval_real.py)、[合成](eval/eval_synthetic.py)、[对位](eval/eval_docking_sim.py)。运行后覆盖 eval 目录下相应结果。

## 续训与复现

在仓库根目录激活含 PyTorch、ultralytics、opencv-python-headless、moderngl、scipy、pytest 的 Python 环境。首次训练前用生成脚本准备缓存。以下示例从第 20 轮权重继续至第 22 轮，将输出保存在缓存目录。

```bash
python -m vision.v4.synth.generate
cache=~/.cache/vision_v4_synth
python -m vision.v4.synth.train_roi_net --resume vision/v4/weights/roi_refiner.pt \
  --epochs 22 --lr 0.0005 --checkpoint "$cache/latest.pt" --out "$cache/best.pt"
```

`--epochs` 指最终轮次。仅加载权重时重新初始化 AdamW 和余弦调度。中途恢复用 `--resume "$cache/latest.pt"`，保持原训练参数可恢复优化器、调度器和随机状态。更改最终轮次会重启余弦调度。最佳权重与完整断点分开保存。

## 快速验证

```bash
# 单元测试
python -m pytest -v vision/v4/tests/test_v4.py

# 视频跟踪冒烟测试
python -m vision.v4.cli \
  --video vision/fusion/sample.mp4 --mode hybrid --mask-hud

# 实拍零样本评估 / 纯仿真评估 / 闭环对位仿真评估
python -m vision.v4.eval.eval_real
python -m vision.v4.eval.eval_synthetic
python -m vision.v4.eval.eval_docking_sim
```
