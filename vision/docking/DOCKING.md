# Fusion V3.1 自动对位实验

本包已包含 V3 识别所需的模型、模板、位姿模块。无串口、CAN 或电机输出。仅输出速度建议，未做实车测试。

## 无相机验证
在解压目录下安装对应设备的 torch 和 torchvision，再执行以下命令。
```
python -m pip install -r requirements.txt
python checks.py
python dock_checks.py
python simulate.py
python stress.py
```
simulate.py 从真实相对位置投影七个像素点，加入噪声，执行 IPPE、多解筛选、EKF、外参变换、平面优化、车体速度控制，再更新下一帧真实位姿。trajectory.csv 是最后一例的真实误差与建议速度，35 至 46 帧人为丢失。仿真采用 30 Hz 理想全向运动学。35 ms 只用于时效校验，没有模拟驱动器延迟、轮胎打滑、背隙或机械碰撞。模拟内外参与停车距离不可照搬。

## 实车接入前的参数
1. 固定相机，使用原始无 HUD 画面按实际分辨率标定。例如内角点 9×6、边长 25 mm 时运行 python calibrate.py "calib/*.jpg" --cols 9 --rows 6 --square-mm 25。请按实际棋盘替换数值。
2. 将实测 T_base_camera 写入 camera.fit.json。它是 4×4 齐次变换，左上三列为相机右、下、前三根轴在底盘系中的方向，右上列为相机光心在底盘中的位置，单位 mm。底盘 x 向前、y 向左、z 向上。正前方水平安装的理想旋转为 [[0,0,1],[-1,0,0],[0,-1,0]]。真实俯仰和偏移均需实测。相机若安装在活动机构上必须先固定，或另做动态外参。
3. 人工停在正确取矿位置，保持机器人和站体静止，禁用动力输出。执行示教采集。连续 30 帧有效观测经离群筛选后保存目标。目标文件禁止覆盖。
```
python docking_demo.py --camera camera.fit.json --goal goal.json --index 0 --teach
python docking_demo.py --camera camera.fit.json --goal goal.json --index 0
python docking_demo.py --camera camera.fit.json --goal goal.json --video own_camera.mp4
```
录像回放按视频时间计算，不含处理延迟，不可连接底盘。摄像头时间从读取成功开始，不含曝光和设备内部缓存。换相机、改变外参、作业机构或目标偏置后重新示教。

## 输出和约定
T_current_goal = T_base_station × inverse(T_goal_station)。以该值初始化平面三自由度优化，最小化七点重投影残差。航向先验来自上一帧估计和速度建议，尚未接入实际里程计。每帧 JSON 的 error 是前进 mm、左移 mm、逆时针 rad。velocity 是前进 mm/s、左移 mm/s、逆时针 rad/s。sigma 是局部线性化估计，未做实机置信度标定。仅适用可横移的全向底盘。

VERIFY 连续确认三帧，ALIGN 优先修正大横向偏差与航向，APPROACH 低速逼近，SETTLE 停止并等待，ALIGNED 代表视觉到位。默认容差前后 10 mm、横向 8 mm、角度 1.5°，需连续保持 0.4 秒，退出阈值为 1.4 倍。前进上限 220 mm/s、后退 120 mm/s、横移 160 mm/s、转速 0.4 rad/s。这些为仿真假设。失去确认、无位姿、过期、越界、异常跳变立即返回零速度并清除到位状态。若进程停顿则无法产生新输出，接收方必须独立超时归零，不得延用过期速度。expires_at 使用本机单调时钟。到位标志不触发取矿执行器。

仿真噪声为各关键点各坐标独立高斯标准差。真实网络误差常有整体偏移与相关性，不能套用仿真通过率。实际闭环还需要实测外参、底盘协议、速度反馈、限位与急停验证。
