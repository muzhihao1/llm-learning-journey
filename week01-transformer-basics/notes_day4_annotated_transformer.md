# Week 1 Day 4: The Annotated Transformer 学习笔记

**日期**: 2026-03-06
**资料**: [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)
**论文**: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

---

## Transformer 架构总览

```
Input → Embedding + PositionalEncoding → Encoder(×6) → memory
                                                         ↓
Output(shifted) → Embedding + PositionalEncoding → Decoder(×6) → Linear → Softmax
```

## 核心组件

### 1. Attention (注意力机制)

**公式**: `Attention(Q, K, V) = softmax(QK^T / √d_k) × V`

- **Q**(Query): 我在找什么？
- **K**(Key): 每个位置有什么？
- **V**(Value): 实际内容
- **÷√d_k**: 防止点积过大导致softmax饱和

### 2. Multi-Head Attention

把 d_model=512 拆成 h=8 个 head，每个 head d_k=64：
- 每个 head 关注不同的特征子空间
- 总计算量不变，但表达能力更强
- 类比：多个"观察角度"同时工作

维度变化：
```
(batch, seq, 512) → W_Q/W_K/W_V → (batch, 8, seq, 64) → attention → concat → W_O → (batch, seq, 512)
```

### 3. Encoder Layer

```
x → [LayerNorm → Self-Attention → Dropout] + x (残差连接)
  → [LayerNorm → Feed-Forward → Dropout] + x   (残差连接)
```

### 4. Decoder Layer (比 Encoder 多一个子层)

```
x → [LayerNorm → Masked Self-Attention → Dropout] + x   (只能看过去)
  → [LayerNorm → Cross-Attention(Q=x, K=V=memory) → Dropout] + x
  → [LayerNorm → Feed-Forward → Dropout] + x
```

### 5. Positional Encoding (位置编码)

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

为什么用 sin/cos？
- PE(pos+k) 可表示为 PE(pos) 的线性函数 → 学到相对位置
- 不同频率的波 → 类似二进制计数器
- 可推广到更长序列

### 6. 训练技巧

- **Warmup LR Schedule**: 前 warmup 步线性增长，之后按 step^(-0.5) 衰减
- **Label Smoothing**: 目标从 one-hot 变为软分布，防止过拟合
- **Xavier Init**: 保持每层输入输出方差稳定

## 实验结果

Copy Task (N=2, V=11):
- 14.7M 参数
- 20 epochs, 77s 训练
- Loss: 0.90 → 0.05
- 输入 [0-9] → 完美复制输出 [0-9]

## 关键 Insight

1. **为什么不用 RNN**: RNN 顺序处理无法并行；长距离信息衰减。Transformer 用 attention 直接连接任意位置。
2. **Attention 的本质**: 可微分的查找表，softmax 产生"软"权重
3. **Multi-Head 的意义**: 不同 head 关注不同层面（语法/语义/位置）
4. **残差连接的重要性**: 让深层网络可训练，梯度直接流过 shortcut

## 与 d2l 的知识衔接

在陈湛老师的课程中已经学过 attention 和 transformer 的概念。这次通过代码实现，深化了对以下内容的理解：
- Multi-Head Attention 的具体 reshape 和 transpose 操作
- subsequent_mask 实现因果注意力的方式
- SublayerConnection 中 Pre-Norm vs Post-Norm 的区别
- Xavier 初始化对训练稳定性的影响
