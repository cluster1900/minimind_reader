# 第 07 章循环与保存时机验证记录

2026-09-08；MiniMind commit `6fc918beb68a0d8c40452338df6319fe168014ba`。
运行命令：`.venv/bin/python experiments/ch07_training_loop.py`。CPU，禁用 GradScaler，三个固定标量目标。
结果与源代码/脚本哈希见 [结构化记录](ch07-results.json)。

直接导入真实 pretrain 与 full_sft 的 train_epoch，将模型替换为标量平方损失，优化器替换为计数 SGD；
checkpoint 调用在控制流测试中记录调用时的参数和梯度，但真实循环的权重文件仍写入项目 build 目录。
这样观察的是循环时序，不声称已经运行真实语言模型的完整训练入口。

两个循环均在第 2 小批完成一次更新。第 3 小批保存时参数约 0.065，仍有待处理梯度 -0.935；
函数返回前处理尾组后，参数约 0.07435、更新次数变成 2。保存内容落后于尾部更新的边界得到复现。

另调用真实 lm_checkpoint 做独立保存/加载，验证 model 权重保存为 FP16，优化器含 AdamW 动量，
字段为 model、optimizer、epoch、step、world_size、wandb_id、scaler；没有自动加入待累积梯度和 RNG 快照。
get_lr 的端点与 SkipBatchSampler 的尾组/跳过行为也已检查。
未修改上游；未执行 CUDA、NCCL 或性能测试。

## 2026-10-08 复核

按原实验重新运行，并重新核对正文中使用的入口、数值与结论范围。
旧 JSON 保留历史结果；本次完整命令、环境、脚本哈希及实际输出见
[同基线复核记录](../meta/source-audit-2026-10-08.md)及其结果快照。

## 2026-10-30 按 233d00fa 重验

日期：2026-10-30。MiniMind commit `233d00fa068ec2b8c0d4f07b703934d6391a5a73`，工作区干净。
命令：项目根目录运行 `.venv/bin/python experiments/ch07_training_loop.py`。
环境：Python 3.12 venv，torch `2.6.0+cpu`，无 CUDA。
结构化输出见 [ch07-results.json](ch07-results.json)。

断言已改为新基线行为，不再沿用“保存时仅一次更新”和 resume=fp16：

- 尾组（3 小批、K=2）：保存时已更新 2 次，参数约 0.07435，梯度已清空；推理 `*.pth` 与该最终权重的 fp16 副本一致。
- 整组（4 小批、K=2）：末步同时是累积边界与 `iters`，保存时更新 2 次、梯度为空。
- 周期组内保存（K=4、间隔 3、5 小批）：第 3 步仍有待处理梯度 -1.5、更新 0 次；第 5 步先更新再保存。
- `start_step=2` 续训：剩余 2 批从 step 3 起算，保存发生在 step 4。
- 空 loader：即使 `iters=3` 也不更新、不保存。
- `lm_checkpoint`：resume 字典的 model 为 float32（`1e-8` 得以保留），推理 `*.pth` 为 float16（该值下溢为 0）。

未修改上游；未执行 CUDA、NCCL 或真实语言模型训练。

## 2026-12-25 按当前基线重验

日期：2026-12-25。minimind commit `6c774d858ac7069e89c45c9968420438df8d0bb8`，工作区干净。
命令：项目根目录运行 `.venv/bin/python experiments/ch07_training_loop.py`。
环境：Python 3.12，torch 2.6.0，设备 CPU。
结构化输出见 [ch07-results.json](ch07-results.json)。

- `lm_checkpoint` 不再写推理 `*.pth`；训练循环仍写出 FP16 权重。默认 `warmup_ratio=0` 与旧余弦端点一致。

未修改上游；未执行 GPU 训练或默认发布权重评测。
