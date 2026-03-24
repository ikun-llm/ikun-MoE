<p align="center"><img src="https://raw.githubusercontent.com/ikun-llm/.github/main/profile/logo.png" width="120" /></p>
<h2 align="center">ikun-MoE</h2>
<p align="center"><b>混合专家练习生</b><br/><sub>Level 3 | 进阶篇</sub></p>

---

> 4 个专家分别负责：唱、跳、rap、篮球。共享专家负责：鸡你太美。

## 你将学到

- Mixture of Experts (MoE) 架构原理
- 门控网络 (Gating Network) 如何路由 token 到专家
- DeepSeek 风格的共享专家 + 路由专家设计
- 辅助损失函数（防止专家坍缩/负载不均衡）
- 总参数 145M，激活参数只有一部分的奥秘
- Dense vs MoE 效果对比

## 核心代码

基于 [MiniMind](https://github.com/jingyaogong/minimind) 的 `model/model_minimind.py` (MoEGate, MOEFeedForward)

```bash
cd trainer && python train_pretrain.py --hidden_size 640 --use_moe 1 --epochs 2
cd trainer && python train_full_sft.py --hidden_size 640 --use_moe 1 --from_weight pretrain
```

## MoE 架构图解

```
输入 token
    ↓
Gate (门控网络) → softmax → topk=2
    ↓
┌─────────────────────────────────┐
│ Expert 0 (唱)  ← 被选中         │
│ Expert 1 (跳)                   │
│ Expert 2 (rap) ← 被选中         │
│ Expert 3 (篮球)                 │
├─────────────────────────────────┤
│ Shared Expert (鸡你太美) ← 全用  │
└─────────────────────────────────┘
    ↓ 加权求和
输出
```

## 关键配置

| 参数 | 值 | 说明 |
|------|-----|------|
| n_routed_experts | 4 | 路由专家数量 |
| num_experts_per_tok | 2 | 每个 token 选几个专家 |
| n_shared_experts | 1 | 共享专家（所有 token 都用） |
| aux_loss_alpha | 0.01 | 辅助损失权重（防坍缩） |

## 系列导航

| Level | Repo | 学什么 |
|-------|------|--------|
| 1 | [ikun-tokenizer](https://github.com/ikun-llm/ikun-tokenizer) | 分词器原理 |
| 1 | [ikun-pretrain](https://github.com/ikun-llm/ikun-pretrain) | 从零预训练 |
| 1 | [ikun-2.5B](https://github.com/ikun-llm/ikun-2.5B) | SFT + LoRA 微调 |
| 2 | [ikun-DPO](https://github.com/ikun-llm/ikun-DPO) | 偏好对齐 |
| 2 | [ikun-GRPO](https://github.com/ikun-llm/ikun-GRPO) | 强化学习 |
| 2 | [ikun-Reason](https://github.com/ikun-llm/ikun-Reason) | 推理模型 |
| **3** | **ikun-MoE** ← 你在这里 | **混合专家** |
| 3 | [ikun-Distill](https://github.com/ikun-llm/ikun-Distill) | 知识蒸馏 |
| 3 | [ikun-V](https://github.com/ikun-llm/ikun-V) | 多模态 |
| 4 | [ikun-deploy](https://github.com/ikun-llm/ikun-deploy) | 部署 |
