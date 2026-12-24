# Vision V4 — 零模板、曝光自适应 3D CAD 识别与对位（WIP）

> **分支与隔离说明**：本版本独立开发于 Git 分支 `vision-v4`，所有代码、权重与评估产物仅位于 `vision/v4/` 下，**未修改**原有 `vision/fusion/`、`vision/docking/`、`vision/cad/`、`vision/render/` 等任何目录（`git diff --stat vision -- ':!vision/v4'` 为空）。  
> **纯仿真约束**：不使用任何实拍训练集或实拍静态模板（区别于 Fusion V3 的 `354.npz` / `450.npz`）；实拍视频（`benchmark.mp4`、`empty.mp4`、`sample.mp4`）仅作零样本评估。  
> **当前状态**：WIP（约 75%），核心管线、首版权重、单元测试与快测脚本已就绪，已知问题与未完成事项见下文 [未完成工作 (TODO / Known Issues)](#未完成工作-todo--known-issues)。

---

## 架构与模块清单

- **3D 几何与投影桥接**
  - [`cad_model.py`](cad_model.py) & [`station_geometry.json`](station_geometry.json)：从 `vision/fusion/visual_landmarks.json` 与 `vision/render/0.npz` 提取统一 3D 模型（前面板六边形 6 角点 + 中心筋节点 + 12 螺钉孔 + 6 非共面斜面灯条 `z ≈ -28.2 mm`），并实现 `gl_view_to_cv_pose`（对 `vision/render/engine.py` 校验：中位质心误差 `0.268 px`，中位 IoU `0.931`）。
- **纯仿真渲染与 Stage-2 轻量化网络**
  - [`synth/renderer.py`](synth/renderer.py)：包装 `vision/render/engine.py`，补充浮点前景剪影与线性深度 FBO 输出及精确 3D/2D 真值。
  - [`synth/generate.py`](synth/generate.py)：域随机化 `192×192` ROI 数据生成器（暗/常/过曝、0–6 能量单元、眩光、遮挡、模糊、噪声、JPEG 压缩）。全量缓存 `train=2000 / val=250 / test=200` 位于仓库外 `/home/antigravity/.cache/vision_v4_synth`。
  - [`roi_net.py`](roi_net.py) & [`synth/train_roi_net.py`](synth/train_roi_net.py)：`ROIRefinerNet`（`131,662` 参数，CPU 单帧 ~4 ms），同时预测 6 槽位灯条掩膜 + 前六边形掩膜 + 7 关键点 DSNT 热力图。
  - [`weights/roi_refiner.pt`](weights/roi_refiner.pt)：首版纯仿真权重（Epoch 9/22 checkpoint，验证集 `kp_med=1.13 px`、`center_med=1.06 px`、`kp_p95=4.72 px`、`inlay_iou=0.821`、`hex_iou=0.927`）。
- **运行时识别、跟踪与对位**
  - [`detector.py`](detector.py)：复用只读 Stage-1 权重 `vision/fusion/best.pt`，采用曝光不变相对对比度校验 `verify_station_patch`（去除旧版绝对暗度阈值），并限制每帧搜索预算。
  - [`refiner.py`](refiner.py)：曝光自适应六边提取 + 扇区约束 6 灯条提取（支持 `hybrid` / `geometric` 双模式）+ 6 灯条与六边形联合 6-DoF Levenberg-Marquardt 精修 + 双 IPPE 分支 + SQPNP 消歧。
  - [`pose3d.py`](pose3d.py)：12 维左误差 3D EKF（`[t, r, v, w]`），支持底盘里程计 SE(3) 伴随运动预测与按几何支撑度自适应调整测量协方差 `R`。
  - [`tracker.py`](tracker.py)：低滞后 `StationTrackerV4`（去除 V3 四层串行 2D 平滑滞后，提供不触发 `confirmed` 的短时双向 LK coast）。
  - [`docking.py`](docking.py)：加固平面 3-DoF 对位控制器 `DockV4` 与 `teach_goal`（同时评估运动先验与视觉位姿的 Huber 残差以修复 V3.1 轮子打滑锁定 bug，支持 7 关键点 + 6 灯条联合优化与传输延迟补偿）。
  - [`stream.py`](stream.py) & [`cli.py`](cli.py)：统一最新帧采集流（含 `captured_at`、`dropped`、`frame_age_ms`）及视频/摄像头命令行入口。
- **测试与评估**
  - [`tests/test_v4.py`](tests/test_v4.py)：5 项单元测试（CAD 投影、曝光自适应六边、3D 灯条 IPPE 消歧、3D EKF 与里程计、对位安全门与轮子打滑恢复）。
  - [`eval/eval_real.py`](eval/eval_real.py)、[`eval/eval_synthetic.py`](eval/eval_synthetic.py)、[`eval/eval_docking_sim.py`](eval/eval_docking_sim.py) 及当前快测产物 [`eval/comparison_real.jpg`](eval/comparison_real.jpg)、[`eval/eval_real_results.json`](eval/eval_real_results.json)、[`eval/eval_synthetic_results.json`](eval/eval_synthetic_results.json)。

---

## 当前已验证指标（WIP 快照）

- **单元测试（`tests/test_v4.py`）**：`5/5` 通过。
- **纯仿真未见数据快测（`n=36`，暗/常/亮 + 正/斜视 + 0/2/4/6 单元）**（注：[`eval/eval_synthetic_results.json`](eval/eval_synthetic_results.json) 目前为 36 帧快测，非最终 200 帧）：

| 方法 | `c_med` (px) | `o_med` (px) | `o_p95` (px) | `t_med` (mm) | `r_med` (°) | IPPE 翻转 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw YOLO | 1.82 | 3.77 | 23.05 | 17.8 | 8.50 | 6/36 |
| V4 Geometric | 1.65 | 2.03 | 30.87 | 14.1 | 3.00 | 4/36 |
| **V4 Hybrid (WIP)** | **1.33** | **1.77** | **3.90** | **7.6** | **2.92** | **0/36** |

- **实拍零样本评估**（`benchmark.mp4` `held7`，零模板同口径对比）：

| 方法 | `c_med` (px) | `o_med` (px) | `dw` (px) | 备注 |
| --- | :---: | :---: | :---: | --- |
| Raw YOLO | 14.25 | 13.48 | -8.8 | 粗检 |
| Fusion V3 `realtime` | 11.60 | 11.61 | -9.4 | 无实拍模板 |
| V4 Geometric (WIP) | 10.61 | 11.35 | -0.4 | 零模板 |
| V4 Hybrid (WIP) | 11.99 | 10.49 | +7.7 | 零模板 |

> 注：Fusion V3 `balanced` 在同一 `held7` 子集上为 `c_med=3.34 px / o_med=6.09 px`（同口径复测 `3.70 / 6.09 px`），但其依赖直接从该视频首尾帧截取的静态模板 `354.npz` / `450.npz`。  
> 负样本 `empty.mp4`（92 帧）：Geometric 与 Hybrid 均为 **`0` confirmed FP**。  
> 冒烟视频 `sample.mp4`（20 帧）：Hybrid 命中 `20/20`（`19` confirmed）。  
> 当前 CPU 单帧耗时（`sample.mp4`）：Geometric `104.2 ms`（`det=42.6 ms, ref=51.8 ms`），Hybrid `109.8 ms`（`det=42.3 ms, ref=54.8 ms`）。

---

## 未完成工作 (TODO / Known Issues)

1. **`hud_cyan_mask` 阈值过宽误删实拍灯条**（[`refiner.py`](refiner.py)）  
   当前 `(95, 105, 0)-(255, 255, 135)` 范围把受能量单元青光映照的实拍灯条 3/4/5 误判为 HUD 并剔除。需收紧为高饱和青色条件（如 `min(B, G) - R > 55 & G > 110 & R < 145`），并在送入 `ROIRefinerNet` 前仅在 ROI 内修复 HUD 细线。
2. **灯条几何一致性与残差外点剔除 + 关键点平面六边形校验**（[`refiner.py`](refiner.py)）  
   需将扇区内边界从 `1.02` 放宽至 `0.78`，在规范 mm 空间（半径 `r`、方位角）及 LM 重投影残差上剔除外点灯条，并对 `ROIRefinerNet` 输出的 7 关键点增加 `fit_planar_hex7` 及相对粗检的尺度/位移门控，防止近距离机械臂或 HUD 干扰拉偏结果。
3. **`ROIRefinerNet` 断点续训至 Epoch 20 及在线增强升级**（[`synth/train_roi_net.py`](synth/train_roi_net.py)、[`weights/roi_refiner.pt`](weights/roi_refiner.pt)）  
   当前权重因 10 分钟命令超时停在 Epoch 9/22。需补充 `--resume` 参数并续训 Epoch 10–20，同时加入方向性阴影梯度、边缘/角点遮挡条及细线框干扰等在线增强。
4. **曝光自适应六边归一化与 `_joint_lm` 解析雅可比加速**（[`refiner.py`](refiner.py)）  
   在 `extract_hex_edges` 中避免亮白灯条拉爆 `I_out`（改为内斜面中位数 / 对数压缩归一化）；并将 `_joint_lm` 中的有限差分雅可比与重复 `cv.Rodrigues` 调用替换为解析 6-DoF 针孔雅可比（预期 refiner CPU 耗时 `~52 ms -> ~12–15 ms`，整帧 `~110 ms -> ~60 ms`）。
5. **全量基准回归与 `BENCHMARK.md` 撰写**  
   待上述修复完成后，需运行：
   - 全量 200 帧 [`eval/eval_synthetic.py`](eval/eval_synthetic.py)（替换当前 36 帧快测结果）；
   - [`eval/eval_docking_sim.py`](eval/eval_docking_sim.py)（20 次点噪声压力测试、轮子打滑恢复及 5 组实时渲染闭环对位测试）；
   - `python -m vision.v4.cli` 冒烟测试；
   - 撰写完整 `vision/v4/BENCHMARK.md`（明确区分有模板与零模板口径）。
6. **实拍与 `0.npz` 外壳灯条比例差异**  
   在 `benchmark.mp4` 近距离帧（`f=84/96`）实测发现，实拍竞赛站外壳斜面灯条相对前六边形的径向比例比 `vision/render/0.npz` 大约高 `9–15%`。实际部署时应将 `station_geometry.json` 对齐目标硬件真实 CAD 尺寸，或在前六边形精修阶段解耦灯条径向比例。

---

## 快速使用与验证命令

以下命令在仓库根目录执行（需先准备含 PyTorch、ultralytics、opencv-python-headless、moderngl、scipy、pytest 的虚拟环境；当前开发机位于 `/home/antigravity/.venv-v4`）：

```bash
# 单元测试
PYTHONPATH=. /home/antigravity/.venv-v4/bin/pytest -v vision/v4/tests/test_v4.py

# 视频跟踪冒烟测试
PYTHONPATH=. /home/antigravity/.venv-v4/bin/python -m vision.v4.cli \
  --video vision/fusion/sample.mp4 --mode hybrid --mask-hud

# 实拍零样本评估 / 纯仿真评估 / 闭环对位仿真评估
PYTHONPATH=. /home/antigravity/.venv-v4/bin/python -m vision.v4.eval.eval_real
PYTHONPATH=. /home/antigravity/.venv-v4/bin/python -m vision.v4.eval.eval_synthetic
PYTHONPATH=. /home/antigravity/.venv-v4/bin/python -m vision.v4.eval.eval_docking_sim
```
