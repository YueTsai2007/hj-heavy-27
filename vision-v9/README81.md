# V8.1 单目区域验证实验

与 V8.zip 解压到同一目录。运行 python compare81.py 和 python apply81.py 可用缓存重算。完整重跑用 python region81.py clips 和 python validate81.py clips，录像目录约定沿用 README8.md。apply81.check(gray, projection) 的输入为灰度与绿色通道逐像素较大值的 uint8 图像和 V8 形状为 37×2 的 CAD 投影，返回是否通过额外检查。全帧导出见 *81final.csv.gz。沿用原位姿，v8_state 保留原状态。只检查 TRACK 和 recover 帧，冲突降为 DEGRADED，recover 即使通过也不升级。无需训练或深度相机。两段录像已参与多轮开发，不能用于证明新场次精度。

## 方法与来源
参考 DLR 的区域跟踪思想，自行用 OpenCV 和 NumPy 编写轻量实验。未复制第三方源码，未安装或运行完整 M3T。沿六嵌条的每条边取五处法线，建立 13 点局部亮度剖面，以两侧样本估计前景和背景，计算候选边界相对概率。取支持最强的四条嵌条，对照八个邻域投影，判断原位姿是否与图像冲突。仍需 V8 提供投影，无法独立检测目标。仅额外区域检查耗时中位数 1.19/1.16 ms，P95 3.23/2.84 ms。

- https://github.com/DLR-RM/3DObjectTracking （进入 M3T 和 SRT3D，区域模块标记 MIT）
- https://github.com/Shingura/rmcs_energy_trace_v2 （能量单元、RGB-D、区域与深度、M3T 离线生成）
- https://github.com/BenmaoNeko/RCIA_Benmao_Vision （RGB-D、初始化和重捕管理，作者定位为 demo）
- https://github.com/scutrobotlab/23AutoEngineer （旧赛季双目 PnP 和电控联动，作者限制商用）
- https://github.com/henningtjaden/RBOT （单目 RGB，GPLv3）
- https://github.com/megapose6d/megapose6d （RGB + CAD 候选初始化，代码 Apache-2.0，需另核权重条款）

## 对照试验
只用第一段 V8 TRACK 原始投影分差的 5% 分位数（lower）定阈值 −0.01608293。第一段未扰动通过 82→78，第二段 901→896。第一段第 499–502、第二段第 403–407 帧降级，第一段 531 的恢复候选也提示冲突。发生连续缺口，不能等同于这些帧一定错。保留 V8 原始结果。
compare81.txt 每行依次为视频、组别（0 跟踪，1 降级复获）、版本、未扰动及十个扰动通过数、扰动通过数合计。扰动顺序见 *81.csv.gz。两段 TRACK 组共 9830 个二维人工扰动，V8 图像门通过 219，附加检查后 14。不是端到端误检率。
validate81.txt 每段依次列出帧数、原检查五列、新检查五列。五列依次是原始、随机方向横纵平移约 3.1% 直径、距离缩短 5.2%、距离增加 5.2%、混合微偏移（右 1.2%、上 1.5% 直径并缩短距离 1.9%）。第二段混合偏移通过 282→174，仍有明显缺口。距离单独变化时原检查已全拦截。所有实验均为修改假设后重新评分，无独立位姿真值，不用于驱动底盘。
