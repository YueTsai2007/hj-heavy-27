# V5 C++ 原生单目回放与 M1–M3 增强

> M5 可用 `--roi /path/roi.onnx --mask-hud --m5` 启用，包含 M4、七点精修与补搜预算控制。详见[九段回放与切入测试](m5_results/README.md)。

> M4 已提供可选的 `--m4` 自适应 EKF 与同帧补搜，详见[实验与复现](m4_results/README.md)。默认仍为原配置。

`v5_native` 直接解码原始视频并执行完整原生 C++ 推理管线：
- **M1（基础修复与适配）**：修复非正方形全图 letterbox 逆映射偏移 bug（`origin = roi.tl() - pad / scale`），增加曝光自适应局部对比度校验与窗内嵌条边缘阈值，提供按全帧尺度计算并限定在 ROI 内的青色播报 HUD 掩码（`--mask-hud`），以及统一首帧/跟踪窗内阈值（`3/20..26` vs `2/14`）。
- **M2（Stage-2 ROI ONNX + Guided 轮廓）**：接入轻量化 `ROIRefinerNet` ONNX（`192×192` **BGR** `x/255 - 0.5` -> `14×48×48`，DSNT 亚像素关键点 + 6 槽位掩码质心 + 平面单应与尺度一致性校验），以及 `trace_inlay` Guided 轮廓提取、`fit_contour_pose` 解析 shoelace 剪影 6-DoF 拟合与非共面 3D 嵌条 IPPE 分支消歧（`solve_with_inlays`）。
- **M3（V5 Plus 稳姿与翻译微调）**：移植 `EvidenceGate`（支持轮廓/ROI 中心/边缘槽位多级证据与 1/3/5 动态窗长，单槽保持 <= 3 帧）、`Stabilizer`（0.75–1.68× 环带双向 PyrLK 仿射稳姿与 3 帧失锁外推）、`TranslationFit`（固定旋转 3-DoF Cauchy IRLS 亚像素平移精修）。支持 Linux CPU 多线程及可选 `cuda` / `tensorrt` ExecutionProvider（`--ep`，无对应库时自动回退 CPU）。

短时失配保留 `continuity_pose` 供最多 3 帧内 IPPE 分支连续性提示（不向输出注入未确认预测位姿）。

## 构建与模型导出

准备 OpenCV 4（`core`、`imgproc`、`imgcodecs`、`calib3d`、`video`、`videoio`、`photo`）、C++17、CMake 3.16+ 和 [ONNX Runtime 1.22.0 C++ SDK](https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0)。`ONNXRUNTIME_ROOT` 指向解压后含 `include` 和 `lib` 的目录。未设置时仍可构建纯几何与 V5 Plus 单元测试。

```bash
cmake -S vision/v5_cpp -B /tmp/v5_cpp_build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build /tmp/v5_cpp_build --config Release -j4
ctest --test-dir /tmp/v5_cpp_build -C Release --output-on-failure
```

共 5 项 CTest：
- `geometry`：六边形 PnP/IPPE 与退化输入自检；
- `window`：亚像素嵌条滑窗自检；
- `v5_plus_cpp`：`EvidenceGate`、`Stabilizer`、`TranslationFit` 单元测试；
- `decode`：非正方形 `1280×592` letterbox 往返误差、暗/亮曝光对比度、HUD 掩码及暗光 `Window::step` 自检；
- `roi_contour`：轮廓提取、剪影 6-DoF 恢复、18/18 3D 嵌条 IPPE 消歧及可选 `ROIRefinerNet` PyTorch-vs-C++ 对齐测试。

Windows 示例（使用 x64 SDK 和同架构 OpenCV）：

```powershell
cmake -S vision/v5_cpp -B build/native -A x64 -DOpenCV_DIR=C:/opencv/build -DONNXRUNTIME_ROOT=C:/onnxruntime
cmake --build build/native --config Release
Copy-Item C:/onnxruntime/lib/onnxruntime.dll build/native/Release/
ctest --test-dir build/native -C Release --output-on-failure
build/native/Release/v5_native.exe vision/v4/station_geometry.json station.onnx input.mp4 --approx > run.txt
```

下列命令均在仓库根目录运行。模型建议保存在仓库外（例如 `~/.cache/v5_cpp_models/`）：

```bash
# Stage-1 YOLO26n-Pose（vision/fusion/best.pt，SHA256 c1a05d8737...）
python vision/v5_cpp/export_pose.py --out ~/.cache/v5_cpp_models/station.onnx
# Stage-2 ROIRefinerNet（vision/v4/weights/roi_refiner.pt，Epoch 20，纯仿真训练）
python vision/v5_cpp/export_roi.py --out ~/.cache/v5_cpp_models/roi_refiner.onnx

# 运行完整 M3 管线（示例使用 2 线程 CPU）
/tmp/v5_cpp_build/v5_native vision/v4/station_geometry.json ~/.cache/v5_cpp_models/station.onnx \
    vision/fusion/benchmark.mp4 --approx \
    --roi ~/.cache/v5_cpp_models/roi_refiner.onnx \
    --plus --mask-hud --threads 2 > run.txt

python vision/v5_cpp/native_stats.py run.txt
python vision/v5_cpp/native_preview.py input.mp4 run.txt overlay.mp4
```

原生回放无需 Python。统计脚本需要 numpy，叠图预览另需 Python OpenCV 与 ffmpeg。Windows PowerShell 5.1 请使用 cmd 重定向或 `Out-File -Encoding ascii`，以免日志变为 UTF-16。

## 参数与输出

`v5_native geometry.json station.onnx video.mp4 camera.txt|--approx [options]`：
- `--roi path`：启用 Stage-2 `ROIRefinerNet` ONNX（`[1,3,192,192]` BGR float32 `x/255-0.5` -> `[1,14,48,48]`）+ Guided 轮廓 + 3D 嵌条 IPPE 消歧；
- `--plus`：启用 V5 Plus `EvidenceGate`、`Stabilizer`、`TranslationFit`（无 `--roi` 时仍使用轮廓与边缘槽位证据）；
- `--mask-hud`：在检测 ROI 内按全帧尺度计算高饱和青色 HUD 笔画掩码并仿射裁剪复用至 `ROIRefiner` 修复与边缘/轮廓过滤；
- `--no-stabilize`：关闭 `Stabilizer` 2D 环带光流稳姿（在已知标定内参且连续高速 3D 旋转/逼近时可避免 2D 相似假设滞后）；
- `--no-translation`：关闭 `TranslationFit` 固定旋转 3-DoF 亚像素平移微调；
- `--threads N`：设置 ONNX Runtime CPU 线程数（默认 `1`；在 4 vCPU Linux 环境实测 `2` 线程性价比最高）；
- `--ep cpu|cuda|tensorrt`：选择 ExecutionProvider（Linux 支持可选 CUDA / TensorRT，未编译对应 EP 时打印警告并自动回退 CPU）。

Stage-1 模型为单类七关键点，输入 `[1,3,S,S]`，输出 `[1,26,N]`，无内置 NMS。关键点依次为左、左上、右上、右、右下、左下、中央。

实机标定后将 `--approx` 替换为 `camera.txt`（预览命令追加 `--camera camera.txt`）。文件按空格分隔，顺序为 `width height fx fy cx cy k1 k2 p1 p2 k3`，分辨率须与视频相符。`--approx` 使用图宽的 0.9 倍作为焦距、中心主点和零畸变，仅用于图像检查；**请勿将 `--approx` 回放结果直接用于底盘闭环控制。**

stdout 保持向后兼容，每帧一行，空格分隔：
- 无解（7 列）：`frame total_ms det_ms approx local hits score`（`score=0`）
- 有解（15 列）：追加 `slots window tx ty tz rx ry rz`（平移毫米，Rodrigues 弧度；`window=0` 表示未进入多帧窗优化，直接使用经验证的 PnP/ROI/轮廓位姿）。

耗时不含视频解码、文件写入、绘图及模型初始化。

## 导出对齐与回归实测

测试环境：Linux x64（4 vCPU）、ONNX Runtime 1.22.0 CPU、OpenCV 4.6.0、Release 构建。

### 1. ONNX 与 PyTorch 数值对齐
- Stage-1 `station.onnx`（`9.9 MB`）：最大关键点偏差 `4.58e-5 px`（vs PyTorch）。
- Stage-2 `roi_refiner.onnx`（`543 KB`）：`test_roi_contour` 在 `benchmark.mp4[36]` 实测 `max_kp_diff = 1.81e-5 px`、`max_prob_diff = 2.85e-6`。
- 合成几何自检：轮廓恢复 `t: 11.18 -> 0.503 mm`、`r: 1.39° -> 0.433°`（`6/6` 轮廓），3D 嵌条 IPPE 消歧 `18/18`。

### 2. 实拍测试视频（`--approx`，对比 `vision/fusion/reference.json`）

| 版本 / 配置 | 视频 | 输出帧 | 窗优化帧 | 帧范围 | `p50` ms (`det`) | `excl 0,96` 中心/外角 (px) | `dw` 中位 (px) | `center d2` med/p95 |
| --- | --- | ---: | ---: | :---: | ---: | :---: | ---: | :---: |
| M0 基线 (`d6ea4eee`, `t=1`) | `benchmark.mp4` | 83/108 | 54 | `[15..107]` | 43.6 (38.3) | 13.79 / 13.96 (`p95` 16.92) | -6.45 | 3.704 / 13.64 |
| M1 修复 (`8ebfffb1`, `t=1`) | `benchmark.mp4` | 92/108 | 79 | `[15..107]` | 56.3 (37.8) | 14.81 / 14.27 (`p95` 16.73) | -7.90 | 4.442 / 15.17 |
| M3 `--plus --mask-hud` (`t=2`) | `benchmark.mp4` | 75/108 | 66 | `[15..89]` | 37.4 (24.1) | 12.93 / 13.11 (`p95` 16.36) | -7.77 | 2.999 / 15.12 |
| **M3 完整 (`--roi --plus --mask-hud`, `t=1`)** | `benchmark.mp4` | **91/108** | **77** | **`[15..107]`** | 68.5 (37.9) | **13.56 / 13.75 (`p95` 16.35)** | **-4.47** | **2.606 / 12.75** |
| **M3 完整 (`--roi --plus --mask-hud`, `t=2`)** | `benchmark.mp4` | **91/108** | **77** | **`[15..107]`** | **49.9 (23.4)** | **13.56 / 13.75 (`p95` 16.35)** | **-4.47** | **2.606 / 12.75** |
| M3 完整 (`t=2`) | `sample.mp4` | 19/20 | 15 | `[1..19]` | 46.8 (23.4) | — | — | — |
| M3 完整 (`t=1` / `t=2`) | `empty.mp4` | **0/92** | 0 | none | 63.2 / **22.9** | 零误检 | — | — |

说明：`benchmark.mp4` 全部 9 个标注帧上，M3 命中 7/9（含 `f=96`，M0 未命中 `f=96`；`f=0,12` 首帧远距小目标仍待后续检测策略优化），`all9` 中位中心/外角为 `14.45 / 14.35 px`、`dw = -3.28 px`；`center d2` 中位数较 M0 下降 **29.6%**（`3.704 -> 2.606 px/frame²`）。`reference.json` 与 `--approx` 仅为回放参考，不代表真实绝对距离误差。

### 3. 标定 60 帧合成连续序列（精确 3D 真值，`800×448`，`K` 已知，5/6 槽亮灯）

轨迹覆盖 `1200 -> 580 mm` 逼近、`yaw -28° -> +26°`、`pitch -14° -> +12°`、`roll -8° -> +8°`，分段包含暗光（`0..19`）、中性 + 青色 HUD 十字干扰（`20..39`）、高亮偏冷色 + 噪声（`40..59`）。

| 配置 (`--threads 2`) | 检出 | `p50` ms | 2D 中心/外角 med (px) | 3D 平移/深度 med (mm) | 3D 旋转 med (deg) | IPPE 翻转 | `center d2` med/p95 |
| --- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| M1 基线（Stage-1 + Window） | 59/60 | **28.9** | 0.56 / 0.54 | 1.27 / 0.95 | 0.79 | 0/59 | **0.210** / 0.59 |
| M3 完整（含 2D `Stabilizer`） | 59/60 | 48.7 | 1.37 / 1.27 | 3.96 / 3.64 | 2.55 | 0/59 | 0.216 / **0.37** |
| **M3 `--no-stabilize`** | 59/60 | **42.8** | **0.12 / 0.15** | **0.46 / 0.37** | **0.26** | **0/59** | 0.266 / 0.67 |

消融结论：`ROIRefiner` + 轮廓 + 3D 嵌条 IPPE 消歧（`--roi --plus --mask-hud --no-stabilize`）在标定合成轨迹下将精度推进至亚毫米/四分之一度级（暗光 `0.43 mm / 0.28°`、HUD 干扰 `0.60 mm / 0.69°`、高亮偏色 `0.32 mm / 0.15°`）。当前 2D 环带光流 `Stabilizer` 能有效抑制无标定实拍视频抖动，但在连续高速 3D 旋转/逼近下存在约 `3.5 mm / 2.3°` 的相似变换滞后；M4 已加入六自由度 EKF，DockV4 与 ROS 2 接入仍待验证。

## 原历史实拍基线（`d6ea4eee`，仅供参考）

此前仓库原记录（OpenCV 4.10、单线程 CPU、未含 M1–M3）：`f9e` 603 帧输出 218 帧位姿（127 窗优化，中位 `28.71 ms`），`09d` 3710 帧输出 1380 帧位姿（773 窗优化，中位 `26.62 ms`），已知 12 帧错误未输出。


## M4 实验一 · 有界六自由度输出滤波

在上文原生命令的 `--plus` 后追加 `--pose-filter`，自动关闭旧 2D 稳定器，保留 TranslationFit。默认配置不变。此实现是固定增益 α-β 滤波，尚未实现 EKF 或 ROS 接入。

按等间隔帧进行匀速预测。平移在相机系计算，旋转用 SO(3) 左乘增量，避免 Rodrigues 表示跨 π 时跳变。前两次观测初始化速度，之后位置和速度增益分别为 0.55、0.2。预测残差达到 8 mm 或 0.05 rad，或七点任一坐标修正超过 0.5 px 时，直接使用测量并重新初始化。缺测即清空，滤波只在跟踪先验更新完毕后执行。该门限限制滤波引入的偏移，无法排除上游错误测量。

### 六段回放

[逐场景统计](filter_results/summary.csv) · [18 份原生日志](filter_results/logs.zip)

使用本分支冻结权重，无训练或实拍模板。OpenCV 4.10、ORT 1.22 CPU，统一 `--roi roi.onnx --plus --mask-hud --threads 1`。raw 追加 `--no-stabilize`，m3 无追加参数，filter 追加 `--pose-filter`。仿真使用 V4 arena 的 approach、crossing、glare，内参文件为 `1280 592 930 930 639.5 295.5 0 0 0 0 0`。实拍使用 fusion 下的 benchmark、sample 和 cad 下的 empty，传入 `--approx`。样例重复主片第 36–55 帧，不独立汇总。解压日志后执行以下命令。

```bash
python vision/v5_cpp/filter_eval.py "$ARENA" "$LOG_DIR"
```

每行 poses 为独立输出数，误差只在三组共同输出帧计算。中心和每帧六外角中位误差单位 px，平移欧氏误差单位 mm，旋转测地距离单位度。d2 为连续三帧中心二阶差分范数，包含真实运动。实拍参考采用冻结的 rib_benchmark，临时内参下不评价绝对 3D 精度。三组并发回放，耗时不用于性能比较。

- 仿真三组均输出 207/216 帧。横移中心中位误差 raw / m3 / filter 为 0.642 / 1.245 / 0.636 px，旋转为 0.93 / 3.80 / 1.00 度。新方案接近关闭稳定器时的定位精度，横移 d2 中位数最低，但 d2 P95 为 6.84，高于 M3 的 4.80。逼近和强光下 M3 对大幅跳变的抑制也更好。
- 相比 raw，滤波改变逼近、横移、强光各 21、28、13 帧，实拍主片仅 1 帧。实拍 108 帧中 M3 输出 93 帧，另两组各 92 帧，共同帧中心中位误差分别为 3.19 和 3.84 px。三组空场均无输出。当前不建议替换实拍默认配置。
- 后续应先区分测量跳变与真实加速度，用标定实拍验证深度及旋转噪声，再决定是否引入自适应协方差。此次数据参与开发，不能视为独立盲测。
