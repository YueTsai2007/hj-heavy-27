# V5 C++ 原生单目回放

v5_native 直接解码原始视频。每帧一次 YOLO26n-Pose 推理，输入为全图、分区或上一帧关联的正方形区域，按比例缩放补灰后转成 RGB CHW float32。检查暗面板与上方、两侧亮区的对比度。首次锁定或丢失后重新锁定需至少三槽，连续跟踪需至少两槽，且均需至少 14 个边缘采样支持。短时失配只保留搜索区域，不输出预测位姿。使用上一帧方向重试时仍需重新验证投影与嵌条。

## 构建

准备 OpenCV 4（core、imgproc、calib3d、video、videoio）、C++17、CMake 3.16+ 和 [ONNX Runtime 1.22.0 C++ SDK](https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0)。ONNXRUNTIME_ROOT 指向解压后含 include 和 lib 的目录。未设置时仍可构建前两个程序。

```bash
cmake -S vision/v5_cpp -B build/native -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build/native --config Release -j2
ctest --test-dir build/native -C Release --output-on-failure
```

Windows 示例（使用 x64 SDK 和同架构的 OpenCV）

```powershell
cmake -S vision/v5_cpp -B build/native -A x64 -DOpenCV_DIR=C:/opencv/build -DONNXRUNTIME_ROOT=C:/onnxruntime
cmake --build build/native --config Release
Copy-Item C:/onnxruntime/lib/onnxruntime.dll build/native/Release/
# 将 OpenCV 的 bin 目录加入 PATH 后执行
ctest --test-dir build/native -C Release --output-on-failure
build/native/Release/v5_native.exe vision/v4/station_geometry.json station.onnx input.mp4 --approx > run.txt
```

下列命令均在仓库或下载包根目录运行。下载包自带 station.onnx。GitHub 版从仓库的 vision/fusion/best.pt 导出，需原有 PyTorch 环境及 ultralytics 8.4.234、onnx 1.17。只使用受信任的权重。

```bash
python vision/v5_cpp/export_pose.py --out station.onnx
build/native/v5_native vision/v4/station_geometry.json station.onnx input.mp4 --approx > run.txt
python vision/v5_cpp/native_stats.py run.txt
python vision/v5_cpp/native_preview.py input.mp4 run.txt overlay.mp4
```

原生回放无需 Python。可选统计需要 numpy，叠图另需 Python OpenCV 和 ffmpeg。Windows PowerShell 5.1 请用 cmd 重定向或 Out-File -Encoding ascii，以免日志变为 UTF-16。

## 参数与输出

模型为单类七关键点，输入 [1,3,S,S]，输出 [1,26,N]，无内置 NMS。关键点依次为左、左上、右上、右、右下、左下、中央。其他导出格式需调整解码。此版本默认使用 CPU，未启用 TensorRT。

实机标定后将 --approx 替换为 camera.txt，预览命令追加 --camera camera.txt。参数按空格分隔，顺序为 width height fx fy cx cy k1 k2 p1 p2 k3，分辨率须与视频相符。--approx 使用图宽的 0.9 倍作为焦距、中心主点和零畸变，只适用于图像检查。请勿将回放结果直接用于底盘闭环。

每帧一行，空格分隔。从 0 起的帧号、总处理毫秒、检测毫秒、是否临时内参、是否局部搜索、候选数、通过检查的分数。无解时分数为 0，只有七列。通过时追加支持槽数、窗口长度、tx ty tz（毫米）、rx ry rz（Rodrigues 弧度）。窗口长度为 0 表示仅采用经验证的 PnP。耗时不含解码、文件写入、视频绘制或模型初始化。叠图中黄色为投影嵌条，绿色为六边形与中心。暗块也会显示模型投影。

当前未移植 Python Guided 的第二级 ROI 网络、完整遮挡建模和 Plus 末端滤波。实拍回放只反映当前实现的输出与耗时，不代表准确率。参考日志可用 native_stats.py --reference review f9e.txt 09d.txt 对比，旧标注不作为真值。

导出一致性检查可选安装 onnxruntime 1.22.0，使用 python vision/v5_cpp/check_export.py station.onnx crop1.png crop2.png 对照 PyTorch。输入应为正方形目标裁剪。发布包使用的 best.pt 的 SHA256 为 c1a05d8737f561ab4860cb0f666eaa864238896763dad4341fca25d783013c43。

## 本次实拍回归

Linux x64、ONNX Runtime 1.22 CPU 单线程、OpenCV 4.10、320 输入。以原始视频运行 --approx，不向检测器提供旧日志。f9e 共 603 帧，输出 218 帧位姿，其中 127 帧进入窗口求解。09d 共 3710 帧，输出 1380 帧位姿，其中 773 帧进入窗口求解。已知 12 帧错误均未输出。两段全帧处理耗时中位数分别为 28.71 和 26.62 ms，P95 分别为 47.56 和 57.52 ms。测试期间有其他任务共享 CPU。未验证 Windows 或 GPU 性能。

相比缓存 Python Stable，第一段共有 216 帧同时确认，第二段共有 1380 帧。只取连续三帧均确认的共同样本，中心二阶差分模长中位数分别由 4.08 增至 4.86、由 0.36 增至 1.46 px/frame²。该指标包含真实运动。第二段仍有明显抖动，第一段贴近时可见偏移。两段都用于调参，不能推断泛化精度。下一步优先补齐 ROI 网络和光流稳姿，未标定前仅用于回放。
