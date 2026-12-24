# V5 C++ 几何、滑窗与原生 M1–M3 管线
[第三阶段 · ONNX Runtime 原生视频推理、Stage-2 ROI ONNX、Guided 轮廓与 V5 Plus 稳姿（M1–M3）](NATIVE.md)


独立 C++17 几何库和命令行工具。`v5_geometry` 包含 `station`（PnP/IPPE）、`window`（曝光自适应亚像素滑窗）、`utils`（HUD 掩码、相对对比度验证、平面单应拟合）、`contour_pose`（Guided 轮廓与剪影 6-DoF 拟合、3D 嵌条 IPPE 消歧）及 V5 Plus 末端模块（`guard`、`stabilizer`、`translation`），无需 ONNX Runtime 即可编译测试。`v5_ort` 在提供 `ONNXRUNTIME_ROOT` 时加入 Stage-1 `detector` 和 Stage-2 `roi_refiner`，支持 CPU 多线程及可选 Linux `cuda`/`tensorrt` ExecutionProvider。

## 构建与测试

需要 CMake 3.16+、OpenCV 4 开发库（含 `imgcodecs`、`photo`）和 C++17 编译器。在仓库根目录执行

```bash
cmake -S vision/v5_cpp -B build/v5_cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/v5_cpp --config Release -j2
ctest --test-dir build/v5_cpp -C Release --output-on-failure
build/v5_cpp/v5_pose vision/v4/station_geometry.json < observations.txt > poses.txt
```

Windows 多配置生成器将可执行文件放在 build/v5_cpp/Release/v5_pose.exe。几何库目标为 v5_geometry。合成测试覆盖九组距离和角度，另检查退化点和错序输入。

## 接口

文件首行是空格分隔的 fx fy cx cy k1 k2 p1 p2 k3，须与输入像素分辨率和畸变状态对应。每个后续行是递增帧号加七组 x y。依次为左、左上、右上、右、右下、左下、中央交点。丢失帧可只给帧号。

输出每行以帧号和求解耗时（微秒）开头。失败时只有这两项。成功时再给出 tx ty tz（毫米）、rx ry rz（Rodrigues 弧度）、七点重投影 RMS（像素），然后依次输出 1 至 6 号槽位的轮廓，每块 18 对像素坐标。变换为相机点 = R × 取矿站点 + t，相机坐标右、下、前为正。轮廓为模型投影，未判断可见性。

## 两段录像的回归检查

使用 V5 Plus 结果包的 review 目录，Python 需要 numpy 和 opencv-python，建议 3.10+。

```bash
python vision/v5_cpp/verify.py build/v5_cpp/v5_pose review
```

脚本只对比通过 Guard 的 Guided 观测。两段分别 253 和 1423 帧。使用同一组临时内参和相同的 Python OpenCV IPPE/LM 解算规则，验证平移与轮廓坐标的一致性。此测试不评价检测召回率、真实距离误差或整机帧率。尚未移植 YOLO、完整 Python Plus 和控制层。不得用临时内参直接控制底盘。

## 第二阶段 · 实拍滑窗

新增 v5_window，依赖 OpenCV video、videoio、imgproc、calib3d 和 core。按上文重新构建后，在仓库根目录执行以下命令。下载的源码包已包含两份 .obs，可跳过第一条。使用原录像文件名。

```bash
python vision/v5_cpp/inputs.py review
build/v5_cpp/v5_window vision/v4/station_geometry.json f9e14c721dbaa29ba9a49a7323154c1c.mp4 < f9e.obs > f9e.dat
build/v5_cpp/v5_window vision/v4/station_geometry.json f9e14c721dbaa29ba9a49a7323154c1c.mp4 --hold < f9e.obs > f9e--hold.dat
build/v5_cpp/v5_window vision/v4/station_geometry.json 09d1eeafcef6452fb773adb4277a663a.mp4 < 09d.obs > 09d.dat
build/v5_cpp/v5_window vision/v4/station_geometry.json 09d1eeafcef6452fb773adb4277a663a.mp4 --hold < 09d.obs > 09d--hold.dat
python -m vision.v5_cpp.metrics f9e14c721dbaa29ba9a49a7323154c1c.mp4 09d1eeafcef6452fb773adb4277a663a.mp4
python -m vision.v5_cpp.preview f9e14c721dbaa29ba9a49a7323154c1c.mp4 09d1eeafcef6452fb773adb4277a663a.mp4
```

最后两项依赖 Python V5 仓库，预览还需要 ffmpeg。输入与 v5_pose 相同，图像须与观测逐帧对齐，未确认帧只写编号。每行输出依次为帧号、微秒、窗口长度、有效槽数、法线点数、有效光流数、原始六维位姿、优化六维位姿。位姿顺序为 tx ty tz rx ry rz。窗口 0 表示回退到原始 PnP。只有帧号表示无位姿。库调用者遇到丢帧、拒绝或相机变更应重置窗口，相机内参改变需重建对象。

算法从每块嵌条向内寻找正梯度极值，抛物线插值。至少三槽、26 个采样点才进入求解。使用双向 LK、七点投影锚点、深度先验和法线残差进行最多四轮鲁棒最小二乘。窗口最多五帧，快速运动缩短或重置。限制最终中心加速度修正约 0.35 px。此处采用简化窗口，未纳入 Python 版全模型深度遮挡渲染、Chamfer 场及完整滤波。

实拍回放对比 C++ 单帧 PnP。两段共 4313 帧，1676 帧有上游观测，1624 帧进行了拟合，其中 1557 帧使用多帧。--hold 轮流排除帧号模 6 对应的单块，按原始投影法线梯度峰评价，其他帧和上游检测仍可能使用该块。平均残差分别从 1.249 降至 1.170 px，从 0.843 降至 0.611 px。正常模式中心二阶差分中位数分别从 5.019 降至 4.550，从 0.711 降至 0.468 px/frame²。该值包含真实运动。数据参与开发，不代表绝对定位精度。CPU 单线程中位耗时分别为 4.92 和 4.18 ms，含 PnP、灰度转换和窗口处理，排除文件读写、视频解码和上游识别。
