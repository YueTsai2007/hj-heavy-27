# V5 Plus 实验模式

在仓库根目录使用原版 V5 的依赖、权重与 CAD 资源。

```bash
python -m vision.v5.cli --video input.mp4 --camera camera.json --mask-hud --plus --save-jsonl result.jsonl
python -m pytest vision/v5/tests
```

保留默认算法。--guarded 检查嵌条支持，--stabilize 加入光流补偿，--subpixel 启用串联 Edge，--joint 在滑窗中加入嵌条法线约束，--plus 在联合窗口之后修正平移。--subpixel 与 --joint 或 --plus 互斥。
窗口使用去畸变灰度图，每帧从初始位姿提取带方向的边缘，按法线距离在线性化时重投影，结合原 CAD、光流和深度锚点求解。Plus 在稳定后保持旋转不变，使用原图再修正平移，加入最多约 0.6 像素的中心加速度修正。
edge_used 表示窗口最新帧含嵌条约束，edge_slots 是该约束使用的槽位。translation_used 表示最终平移修正开启。顶层 pose 为相机系平移毫米和旋转向量弧度。prediction 仅诊断，不参与确认。未标定时请勿据此驱动底盘。

## 实拍回放

两段开发视频共 4313 帧，复用 Guided 观测，分别得到 222 和 1410 帧位姿。Edge 到 Plus 的平均法线残差分别从 1.187 降到 1.107 px，从 0.621 降到 0.594 px。中心二阶差分中位数分别从 3.66 降到 3.09，从 0.365 降到 0.321 px/frame²。两段均参与调参，内参为估计值，无可靠真值。结果仅供图像对照，不能据此驱动底盘。输出 prediction 仅供诊断。
