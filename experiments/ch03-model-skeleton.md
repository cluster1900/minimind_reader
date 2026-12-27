# 第 03 章：真实源码验证记录

- 日期：2026-09-08。
- 命令：在本项目根目录运行 `.venv/bin/python experiments/ch03_model_skeleton.py`。
- 源 commit：`6fc918beb68a0d8c40452338df6319fe168014ba`。
- 源文件 SHA-256：`47f124f5f386a8cd76b488b36ecc3e00fc43e3894cdb3ba602420188d9ba8860`。
- 环境：macOS 26.6.2 arm64，Python 3.12.14，PyTorch 2.6.0，Transformers 4.57.6。
- 设备：CPU；单计算线程；随机种子 42；合成输入，无下载权重。
- 书稿未建立 Git 历史；脚本哈希及结构化结果见 [原始结果](ch03-results.json)。

实际输出 RMSNorm `[0.8485280871, 1.1313707829]`，与手算的 `[0.8485,1.1314]` 一致。
输入梯度 `[0.0452548563,-0.0339410901]`，输入和可学习权重梯度均有限且非零。
零输入输出为零、反向有限；权重改为 2 后输出 RMS 约为 2。
FP16 输入 300 直接平方为 Inf，上游 RMSNorm 的 FP32 中间运算给出有限输出。

小配置前馈参数 6144，整个两层小模型参数 19648；Embedding 和输出头为同一个 Parameter。
logits 形状 `[1,4,32]`，loss 约 3.580651；模型 loss 的反向传播通过。
脚本所有断言通过。本记录支持当前源码的小配置行为，不涉及收敛、语言质量或 GPU 性能。

## 2026-10-08 复核

按原实验重新运行，并重新核对正文中使用的入口、数值与结论范围。
旧 JSON 保留历史结果；本次完整命令、环境、脚本哈希及实际输出见
[同基线复核记录](../meta/source-audit-2026-10-08.md)及其结果快照。

## 2026-10-30 按新基线重验

日期：2026-10-30。MiniMind commit `233d00fa068ec2b8c0d4f07b703934d6391a5a73`，工作区干净。
命令：项目根目录运行 `.venv/bin/python experiments/ch03_model_skeleton.py`（`MINIMIND_SOURCE_ROOT` 指向三个上游仓库的父目录）。
环境：Python 3.12 venv，torch `2.6.0+cpu`，无 CUDA。
结构化输出见 [ch03-results.json](ch03-results.json)。

RMSNorm 手算输出 `[0.8485280871, 1.1313707829]`，输入梯度 `[0.0452548563, -0.0339410901]`。
零输入输出为零且反向有限；权重改为 2 后输出 RMS 约为 2。
FP16 输入 300 直接平方为 Inf，上游 RMSNorm 的 FP32 中间运算给出有限输出。
小配置前馈参数 6144，两层小模型参数 19648；Embedding 与输出头为同一 Parameter。
logits 形状 `[1,4,32]`，loss 约 3.580651。

未修改上游；本记录支持当前源码的小配置行为，不涉及收敛、语言质量或 GPU 性能。

## 2026-12-25 按当前基线重验

日期：2026-12-25。minimind commit `6c774d858ac7069e89c45c9968420438df8d0bb8`，工作区干净。
命令：项目根目录运行 `.venv/bin/python experiments/ch03_model_skeleton.py`。
环境：Python 3.12，torch 2.6.0，设备 CPU。
结构化输出见 [ch03-results.json](ch03-results.json)。

未修改上游；未执行 GPU 训练或默认发布权重评测。
