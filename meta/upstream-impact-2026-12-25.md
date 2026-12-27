# MiniMind 上游同步：影响评估与复验（2026-12-25）

比较范围：MiniMind `233d00fa068ec2b8c0d4f07b703934d6391a5a73` → `6c774d858ac7069e89c45c9968420438df8d0bb8`（2026-12-17）。
MiniMind-V `041d528e037a8a373c3c8aa7278a3ba3bd26b6dc` 与 MiniMind-O `b5d1bc11ece8de17404cbc034c3e09718d0fecdf` 自 2026-10-27 起无新提交，继续作为视觉/语音基线。

比较链接：[MiniMind 233d00fa...6c774d85](https://github.com/jingyaogong/minimind/compare/233d00fa068ec2b8c0d4f07b703934d6391a5a73...6c774d858ac7069e89c45c9968420438df8d0bb8)。
共 59 个提交，改动 20 个文件。README / ModelScope 链接、赞助说明和依赖钉扎不进入正文。

## 需要改写的机制

| 主题 | 当前行为 | 章节 |
|---|---|---|
| LoRA 缩放 | 默认 `lora_alpha=rank`，`scaling=alpha/rank`，默认仍为 1；`save_lora` 保存 FP32 `scaling`；`load_lora(..., strict=False)` | 10 |
| LoRA 合并 | 基础权重与 `scaling * B@A` 先在 FP32 相加，再转 FP16 | 10 |
| 注意力 padding mask | `attention_mask.to(scores.dtype)`，布尔 mask 可用 | 04 |
| 生成 | 采样温度必须是有限正数；贪心不再除温度、不做 Top-K/Top-P；Top-P 右移改为 `F.pad` | 05 |
| 学习率 | `--warmup_ratio` 默认 0；大于 0 时先线性升温，再走余弦。循环传入从 1 开始的 step | 07 |
| checkpoint | `lm_checkpoint` 只写 FP32 resume；推理 FP16 `*.pth` 改由训练循环保存 | 07 |
| 初始化 | `init_model` 先把权重载到 CPU；`resolve_dtype` 在不支持 bf16 的 CUDA 上回退 FP16 | 07、08 |
| 推理 dtype | CPU 不再一律 `.half()`，仅 CUDA 转 FP16 | 08 |
| 蒸馏空监督 | 有效行为空且 `batchmean` 时返回与学生相连的 0 | 10 |
| PPO 截断 | `tokenizer.truncation_side = "left"`，保留最近提问和生成前缀 | 12 |
| 重复惩罚 | `rep_penalty` 移到 `trainer_utils`，CJK 按单字切分 | 12、13 |
| Agent 工具 | 解析后规范化 name/arguments；执行期检查样本工具名单和 `CHECK_ARGS`，失败返回 error 字典 | 13 |
| Agent 思考开关 | 同一 prompt 的一组生成共享一次 `open_thinking` 抽样 | 13 |
| 数字 gt | 纯数字 gt 只和抽出的数值比较，`3` 不再匹配 `13` | 13 |
| Qwen3 导出 | `convert_model.py` 写入 `bos_token_id` / `eos_token_id` | 02 |

演示与 API 的历史切片、空 choices 分片、绝对 checkpoint 目录、同步推理移出事件循环，属于入口修正；正文只在已经讲解这些入口的地方改一句，不扩写成部署教程。

## 删除或收紧的旧表述

- 第 10 章“本地 LoRA 无显式 alpha/r”、第 05 章“贪心仍先做温度和 Top-K/Top-P”、第 07 章“没有 warmup”、第 13 章“未知工具返回 None / 数字 gt 子串误匹配”均已按当前源码改正。
- 第 07、13 章删去对更早基线保存时序和 token 计数的长段历史对照；第 09、11、15、19 章把“新/旧基线”改写成当前机制，只保留仍成立的边界。
- 三个仓库的 `model/model_minimind.py` 不再字节相同：MiniMind 已改注意力 mask 与 generate，V/O 仍停在 10 月版本。引用时继续写明仓库和 commit。

## CPU 复验

2026-12-25 在 Linux、Python 3.12、torch 2.6.0 上重跑 `experiments/ch01`–`ch20`。
文本/视觉使用更新后的 MiniMind `6c774d85`；V/O 实验仍绑定原 commit。
音频依赖为 librosa 0.11.0、soundfile 0.13.1、scipy 1.15.3、onnxruntime 1.23.2。
未跑 GPU 训练、真实 SGLang 服务或默认发布权重评测。已发布的 v1.1.0 电子书未在本次重出。
