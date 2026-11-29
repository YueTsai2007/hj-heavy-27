# 重装 V4 仿真

基于重装 V4 的 STEP AP214 装配体，面向 **ROS 2 Jazzy / Gazebo Harmonic**。包含四舵轮平面底盘、J1–J6 机械臂、两爪联动夹爪和末端坐标系 `tool0`。

## 构建与启动

场地的原始 GLB 使用 Git LFS。克隆本仓库前请安装 Git LFS，并运行 `git lfs install`。如果场地文件仍是 LFS 指针，请在仓库根目录运行 `git lfs pull`。

在 Ubuntu 24.04 的 ROS 2 Jazzy 工作区中，将本目录放入 `src/`。运行以下命令。

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
colcon build --symlink-install --packages-select heavy_v4_sim
source install/setup.bash
ros2 launch heavy_v4_sim sim.launch.py
```

使用 `gui:=false` 可只启动 Gazebo 服务端。仿真启动后，可用 `ros2 control list_controllers` 查看控制器，`ros2 topic echo /joint_states --once` 查看全部关节状态。

`urdf/heavy_v4.urdf.xacro` 是源模型，`urdf/heavy_v4.urdf` 是默认展开版。两者都使用 `package://heavy_v4_sim/meshes`，网格顶点单位为米。启动文件会启用 Gazebo 控制插件并加载控制器配置。

## 场地

启动时默认加载 RMUC 2027 场地。外观直接使用 `RMUC2027_V1.0.0.glb`，场地碰撞由同一模型的简化网格提供，包含地面、坡道、台阶和固定设施。沿用 GLB 的米制和 Z 向上坐标，将中心通道的地面高度调到约 0 m。

机器人默认在开阔通道的 `(-9.6, 1.62435, 0.02)` m 生成，车头朝场地 +X。可用 `spawn_x`、`spawn_y`、`spawn_z` 和 `spawn_yaw` 覆盖初始位置与偏航角。位置用米，偏航角用弧度。指定新位置时，可按该位置的地面高度设置 `spawn_z`。

```bash
# RMUC 2027 场地，无界面
ros2 launch heavy_v4_sim sim.launch.py world:=rmuc2027 gui:=false

# 平地实验场
ros2 launch heavy_v4_sim sim.launch.py world:=lab
```

Gazebo Harmonic 无界面验证中，机器人在默认通道平稳落地并驶上约 0.15 m 高的坡台。在另一侧约 0.20 m 高的台阶前，底盘持续给速时保持在台阶外，随后可驶离。场地内五个控制器和 16 个活动关节的状态发布均已确认。

## 发指令

所有位置和速度使用 ROS 的 SI 单位。底盘速度以车体坐标表达，车头为 +X，左侧为 +Y。

- **底盘**使用 `/cmd_vel` 的 `geometry_msgs/msg/TwistStamped`。设置 `linear.x`、`linear.y` 和 `angular.z`，分别对应纵向、横向和偏航速度。连续发布才能持续行驶，最后一条有效指令收到 0.5 仿真秒后停车。
- **机械臂**使用六轴的 `/arm_controller/follow_joint_trajectory`。角度顺序是 `j1` 到 `j6`，单位为弧度。每个目标点需给出六个位置和抵达时间。
- **夹爪**使用 `/gripper_controller/gripper_cmd` 的 `control_msgs/action/ParallelGripperCommand`。发送单个 `command.position`，单位为主动爪关节弧度。0 rad 是 CAD 合拢姿态，正角度张开双爪。

```bash
# 连续向前和向左行驶，Ctrl+C 后底盘将自动停止
ros2 topic pub -r 20 /cmd_vel geometry_msgs/msg/TwistStamped \
  '{twist: {linear: {x: 0.18, y: 0.10}, angular: {z: 0.0}}}'

# 六轴小幅联合运动
ros2 action send_goal /arm_controller/follow_joint_trajectory \
  control_msgs/action/FollowJointTrajectory \
  '{trajectory: {joint_names: [j1, j2, j3, j4, j5, j6], points: [{positions: [0.1, -0.1, 0.1, 0.08, -0.1, 0.1], time_from_start: {sec: 2}}]}}'

# 张开夹爪。将 0.45 改为 0.0 可以闭合
ros2 action send_goal /gripper_controller/gripper_cmd \
  control_msgs/action/ParallelGripperCommand '{command: {position: [0.45]}}'
```

## CAD 映射与参数

- 关节零位使用 STEP 中的装配姿态。坐标变换为 CAD `(X,Y,Z)` 到 ROS `(X,-Z,Y)`。底盘原点位于四个舵轴的平面中心，`base_footprint` 位于轮胎的理论接地平面。
- 舵轴中心提取自四个转向轴承，滚动轴和 **62.5 mm** 半径取自包胶几何。每轮使用自己的 CAD 偏角。底盘伸缩机构固定在当前行驶高度。
- J1–J6 的轴取自转盘、轴承或输出连接件。J2 和 J5 使用传动输出轴。机械臂的刚体网格按各关节的固定侧和转动侧拆分。两爪各自绕 CAD 枢轴转动，右爪跟随左爪反向运动。末端的简化接触垫随各爪一起运动。
- STEP 中没有运动副与动力学定义。质量、惯量、限位、力矩、速度和摩擦系数为仿真初值。模型质量约 37.4 kg，底盘质心与惯量采用集中质量估值，其他连杆惯量以 CAD 网格包围盒估算。可在 `geometry.xacro` 调整动力学，在 `simulation.xacro` 调整接触摩擦，在 `controllers.yaml` 和 `swerve.yaml` 调整控制参数。

### 夹口尺寸

按模型接触垫间距计算，0.00 rad 约 2 mm，0.15 rad 约 18 mm，0.25 rad 约 29 mm，0.40 rad 约 46 mm，0.50 rad 约 58 mm。尺寸随抓取位置和接触面姿态改变。

## 平地实验场验证

在 ROS 2 Jazzy 与 Gazebo Harmonic 的无界面仿真中，5 个控制器启动后发布了 16 个活动关节的状态。J1–J6 逐轴运动和六轴联合轨迹均完成。底盘实测前进约 0.50 m、横移约 0.45 m、斜行以及原地转向约 1.25 rad，并在每次停止发指令后自动停车。

夹爪以物理接触夹起了 25 mm、25 g 的测试块，抬升约 51 mm，在仿真中保持一秒后成功释放。以机器人初始位置为参考，复现抓取时可将六轴移动到 `[0, 0, 0, 0, 0.17465, -0.24682]`，将夹爪张开至 0.45 rad，并把测试块中心放在 `base_footprint` 坐标 `(0.4336, 0.0780, 1.0985)` m。用窄台面承托测试块，随后闭合夹爪，将 J2 移至 −0.16 rad 抬升。

Harmonic 的 DART 后端会提示原生 mimic 约束不可用，双爪的跟随由 `gz_ros2_control` 执行。上面的开合和接触抓取测试已验证这一路径。
