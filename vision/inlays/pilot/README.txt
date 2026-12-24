YOLO26n-Seg 单类嵌条试训，预训练权重微调 5 轮，输入 192，训练 400 张。inlay.csv 为各轮验证指标，test.json 为独立合成测试结果。
pip install -r requirements.txt
python predict_roi.py 局部视频.mp4 --conf 0.5
输入正方形中央面板裁图，边长约为面板宽度的 2.5 倍。预测不包含七点定位。
python retrain.py 解压后的Inlays_Arena_2000目录
check.py 为内部评估记录，依赖原录像 attachments 和 steady 下七点 CSV 以及分割数据目录。
real.jpg 展示阈值 0.25 的输出。两份 counts.csv 只统计有七点裁图的帧，数量不代表正确匹配。
