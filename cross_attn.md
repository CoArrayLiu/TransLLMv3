# TransLLM 自适应关系交叉注意力改进方案

## 1. 加了什么

在原 TransLLM 基础上增加两部分：

1. **Graph WaveNet 风格的自适应图模块**
2. **插入 LLM 中间层的关系交叉注意力模块**

目标是让当前节点的 ST token 在 LLM 内部能够主动读取其他节点的 ST token，而不是只依赖输入阶段已有的时空编码。

---

## 2. 自适应图怎么得到

参考 Graph WaveNet，为每个节点学习两组嵌入：

$$
E_1\in\mathbb{R}^{N\times d_e},
\qquad
E_2\in\mathbb{R}^{N\times d_e}
$$

先单独训练一个 Graph WaveNet 风格的交通预测模型，通过预测损失学习 \(E_1\) 和 \(E_2\)。

其自适应邻接关系为：

$$
A_{\mathrm{adp}}
=
\operatorname{Softmax}
\left(
\operatorname{ReLU}
(E_1E_2^\top)
\right)
$$

训练完成后，不只保留邻接矩阵 \(A_{\mathrm{adp}}\)，还保留节点嵌入 \(E_1,E_2\)。

---

## 3. 交叉注意力中的 Q、K、V

假设当前预测节点为 \(i\)，其他节点为 \(j\)，每个节点有 12 个 ST token。

### Query

当前节点第 \(t\) 个 ST token 在 LLM 第 \(l\) 层的隐藏状态：

$$
Q_{i,t}^{(l)}
=
W_Q\operatorname{LN}(h_{i,t}^{(l)})
$$

### Key

使用自适应图中节点 \(i\) 和节点 \(j\) 的逐元素关系：

$$
R_{ij}
=
E_{1,i}\odot E_{2,j}
$$

Key 同时包含节点 \(j\) 的动态状态和节点关系：

$$
K_{ij,t}^{(l)}
=
W_K\operatorname{LN}(M_{j,t})
+
U_KR_{ij}
$$

这样注意力既考虑节点 \(j\) 当前的交通状态，也保留节点 \(i\) 与节点 \(j\) 的静态关系。

### Value

其他节点相同位置的 ST-Encoder 输出：

$$
V_{j,t}
=
W_VM_{j,t}
$$

其中 \(M_{j,t}\in\mathbb{R}^{128}\) 是节点 \(j\) 在第 \(t\) 个时间步的 ST-Encoder 输出，并使用：

$$
W_V:\mathbb{R}^{128}\rightarrow\mathbb{R}^{d_a}
$$

---

## 4. 交叉注意力怎么计算

当前节点第 \(t\) 个 ST token，只聚合其他节点第 \(t\) 个 ST token：

$$
s_{ij,t}^{(l)}
=
\frac{Q_{i,t}^{(l)}(K_{ij,t}^{(l)})^{\top}}{\sqrt{d_a}}
+
\operatorname{softplus}(\tilde{\beta}_l)
\log(A_{\mathrm{adp},ij}+\epsilon)
$$

$$
\alpha_{ij,t}^{(l)}
=
\operatorname{Softmax}_j\left(s_{ij,t}^{(l)}\right)
$$

其中 \(\tilde{\beta}_l\) 为可学习参数，softplus 保证图先验权重非负。

$$
Z_{i,t}^{(l)}
=
\sum_j
\alpha_{ij,t}^{(l)}
V_{j,t}
$$

然后通过残差方式写回原位置：

$$
h_{i,t}^{(l)}
\leftarrow
h_{i,t}^{(l)}
+
\gamma_lW_OZ_{i,t}^{(l)}
$$

其中 \(\gamma_l\) 初始化为小正数，如 \(10^{-3}\)，保证模型初始状态接近原始 TransLLM，同时使交叉注意力参数从训练开始即可获得梯度。

## 5. 在哪里加

只在 LLM 的前半部分加入交叉注意力，并且每隔几层插入一次。

例如 LLM 有 32 层，可以选择：

```text
第 4 层后
第 8 层后
第 12 层后
```

每次只处理输入提示中的 12 个历史 ST token，不处理普通文本 token，也不处理生成阶段的预测 ST token。增强后的历史表示写入 LLM 的 KV cache，供后续预测 token 读取。

---

## 6. 为什么只在前半部分加

前半部分主要负责表示提取和特征融合，适合注入节点空间关系。

后半部分主要负责将融合后的表示转换为预测输出。如果后半部分仍频繁加入图信息，可能破坏已经形成的高层任务表示。

## 7. 分阶段训练

stage1：LLM Lora微调（以完成）

stage2：prompt router训练（以完成）

stage3：训练关系交叉注意力，实现 graph structure injection

- 加载已训练的 Stage 1 和 Stage 2 权重
- 冻结 LLM、LoRA、ST-Encoder、ST Projector、预测头和 Prompt Router
- 冻结自适应图的节点嵌入 \(E_1,E_2\)
- 只训练 \(W_Q,W_K,U_K,W_V,W_O\)、\(\tilde{\beta}_l\) 和 \(\gamma_l\)
- 继续使用原 TransLLM 的预测损失
- Stage 3 训练时固定采用 Stage 2 Router 的 argmax，不再随机采样提示词