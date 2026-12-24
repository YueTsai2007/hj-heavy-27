# V5 C++ 第一阶段

独立 C++17 几何库和命令行工具。读取 vision/v4/station_geometry.json 的七点及六块嵌条轮廓。输入已通过上游确认的有序七点。IPPE 生成平面候选，LM 细化，依据正深度、面朝方向及重投影残差筛选。连续帧的旋转惩罚最多相当于 0.5 像素。帧号跳变或估计失败时丢弃历史。近正视多解仍有不确定性。

## 构建与测试

需要 CMake 3.16+、OpenCV 4 开发库和 C++17 编译器。在仓库根目录执行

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

脚本只对比通过 Guard 的 Guided 观测。两段分别 253 和 1423 帧。使用同一组临时内参和相同的 Python OpenCV IPPE/LM 解算规则，验证平移与轮廓坐标的一致性。此测试不评价检测召回率、真实距离误差或整机帧率。尚未移植 YOLO、图像匹配、滑窗与控制层。不得用临时内参直接控制底盘。
