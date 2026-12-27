# 第 01 章 CPU 实验记录

- 日期：2026-09-08；源 commit：`6fc918beb68a0d8c40452338df6319fe168014ba`。
- 命令：项目根目录运行 `.venv/bin/python experiments/ch01_start_here.py`。
- 环境：macOS 26.6.2 arm64、Python 3.12.14、PyTorch 2.6.0、Transformers 4.57.6、CPU 单线程、种子 42。
- 数据：合成张量和 token；未下载模型权重。
- 实际输出与文件哈希见 [原始结果](ch01-results.json)。

张量 `[1,2,3]` 索引得到 23；广播断言通过；指定 Linear 权重得到 `[1,2,3]`。
标量梯度为 -6，学习率 0.05 更新后参数约 2.3，平方误差从 1 降至 0.01000008。
真实模型 logits 形状 `[2,4,32]`，loss 约 3.571819，参数 19648；概率归一化与反向有限性断言通过。

这些结果验证本章的小数字计算及随机模型计算路径，不验证语言能力或正式推理入口的所有设备模式。

## 2026-10-08 复核

按原实验重新运行，并重新核对正文中使用的入口、数值与结论范围。
旧 JSON 保留历史结果；本次完整命令、环境、脚本哈希及实际输出见
[同基线复核记录](../meta/source-audit-2026-10-08.md)及其结果快照。

## 2026-10-30 按新基线重验

日期：2026-10-30。MiniMind commit `233d00fa068ec2b8c0d4f07b703934d6391a5a73`，工作区干净。
命令：项目根目录运行 `.venv/bin/python experiments/ch01_start_here.py`（`MINIMIND_SOURCE_ROOT` 指向三个上游仓库的父目录）。
环境：Python 3.12 venv，torch `2.6.0+cpu`，无 CUDA。
结构化输出见 [ch01-results.json](ch01-results.json)。

张量 `[1,2,3]` 索引得到 23；指定 Linear 权重得到 `[1,2,3]`。
标量梯度为 -6，学习率 0.05 更新后参数约 2.3，平方误差从 1 降至 0.01000008。
随机小模型 logits 形状 `[2,4,32]`，loss 约 3.571819，参数 19648。

未修改上游；这是当前 CPU 的张量、Linear、标量反向与随机权重最小前向检查，不验证语言能力。

## 2026-12-25 按当前基线重验

日期：2026-12-25。minimind commit `6c774d858ac7069e89c45c9968420438df8d0bb8`，工作区干净。
命令：项目根目录运行 `.venv/bin/python experiments/ch01_start_here.py`。
环境：Python 3.12，torch 2.6.0，设备 CPU。
结构化输出见 [ch01-results.json](ch01-results.json)。

未修改上游；未执行 GPU 训练或默认发布权重评测。
