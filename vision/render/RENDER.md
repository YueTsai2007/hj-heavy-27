# 赛场嵌条数据生成器
建议在 Linux + EGL 环境中运行。场景包含六个可拆卸单元、基座、黑色面板、上方灰色塑料、六块原模型嵌条以及灯光。网格为渲染缓冲区，非 Blender 工程。修改 lights.json 可调整灯光，材质参数见 engine.py，拍摄分布及图像退化见 arena.py。

安装依赖 pip install moderngl numpy opencv-python
进入解压目录后运行 python preview_data.py 生成抽样图，python dataset.py 生成 2000 张合成图的 ZIP。请在新目录运行以免覆盖同名输出。
底层使用 Blender 场景导出的三角网格和 GLSL 着色器。透明通道单独保存当前像素的嵌条编号。渲染只需 CPU Mesa 或兼容 OpenGL 3.3 的 EGL 驱动。
