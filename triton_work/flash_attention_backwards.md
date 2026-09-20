# FlashAttention-2 Backward Pass Mathematics

## Scope and notation

This note continues the [forward-pass derivation](flash_attention.md). We derive the attention gradients first, then organize them into tiles so that the full score and probability matrices never need to be stored in GPU high-bandwidth memory (HBM).

As in the forward note, $B$ is the batch size, $H$ is the number of heads, $L$ is the sequence length, and $d$ is the head dimension. We start with multi-head attention (MHA), omit the independent batch and head dimensions, and work with $Q,K,V\in\mathbb{R}^{L\times d}$.

## Backpropagation through attention

The self attention operation is defined as:

$$
O = \operatorname{Attention}(Q,K,V)
= \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V.
$$

And for convenience, we define the attention scores as:

$$
\begin{aligned}
S &= \frac{QK^T}{\sqrt{d}} \in \mathbb{R}^{L \times L}, \\
P &= \operatorname{softmax}(S) \in \mathbb{R}^{L \times L}, \\
O &= PV \in \mathbb{R}^{L \times d}.
\end{aligned}
$$

Softmax is applied independently to each row. For a loss function $\mathcal{L}$, let $dX = \partial\mathcal{L}/\partial X$ denote the gradient of the loss with respect to a tensor $X$. The backward pass receives

$$
dO = \frac{\partial \mathcal{L}}{\partial O}
$$

from the next layer and must return $dQ$, $dK$, and $dV$.

### Gradients of the weighted sum

First, we will look at backpropagation from $O$ to $P$ and $V$. We use $i,k$ for token positions and $r$ for a feature coordinate. Note that

$$
O_{ir} = \sum_{k=1}^L P_{ik} V_{kr}.
$$

So, for $V$, using the chain rule, we have:

$$
\begin{aligned}
dV_{kr} &= \sum_{i=1}^L \frac{\partial \mathcal{L}}{\partial O_{ir}} \frac{\partial O_{ir}}{\partial V_{kr}} \\
&= \sum_{i=1}^L dO_{ir} P_{ik}.
\end{aligned}
$$

In matrix form, we have:

$$
dV = P^T dO
$$

For $P$, we have:

$$
\begin{aligned}
dP_{ik} &= \sum_{r=1}^d \frac{\partial \mathcal{L}}{\partial O_{ir}} \frac{\partial O_{ir}}{\partial P_{ik}} \\
&= \sum_{r=1}^d dO_{ir} V_{kr}.
\end{aligned}
$$

In matrix form, we have:

$$
dP = dO V^T
$$

The reduction for $dV$ is over query positions, while the reduction for $dP$ is over the $d$ output features.

### Gradient of softmax

Now let's look at backpropagation through the softmax operation. For one row, temporarily dropping the query index, we have

$$
p_j = \frac{e^{s_j}}{\sum_{k=1}^L e^{s_k}}
$$

Now looking at its derivative, we have:

$$
\begin{aligned}
\frac{\partial p_x}{\partial s_y} &= \frac{\delta_{xy} e^{s_x} \sum_{k=1}^L e^{s_k} - e^{s_x} e^{s_y}}{\left(\sum_{k=1}^L e^{s_k}\right)^2} \\
&= \delta_{xy} p_x - p_x p_y
\end{aligned}
$$

Here $\delta_{xy}$ is 1 if $x=y$ and 0 otherwise. Applying the chain rule gives

$$
\begin{aligned}
ds_j &= \sum_{k=1}^L dp_k \frac{\partial p_k}{\partial s_j} \\
&= \sum_{k=1}^L dp_k (\delta_{jk} p_k - p_k p_j) \\
&= p_j dp_j - p_j \sum_{k=1}^L p_k dp_k
\end{aligned}
$$

Restoring the query index $i$, we have:

$$
dS_{ij} = P_{ij} dP_{ij} - P_{ij} \sum_{k=1}^L P_{ik} dP_{ik}
$$

### Computing the row-wise correction without storing attention

We can define a scalar per query $i$ as:

$$
\begin{aligned}
D_i &= \sum_{k=1}^L P_{ik} dP_{ik} \\
&= \sum_{k=1}^L P_{ik} \sum_{r=1}^d dO_{ir} V_{kr} \\
&= \sum_{r=1}^d dO_{ir} \sum_{k=1}^L P_{ik} V_{kr} \\
&= \sum_{r=1}^d dO_{ir} O_{ir}.
\end{aligned}
$$

So, we have:

$$
dS_{ij} = P_{ij} (dP_{ij} - D_i)
$$

The important thing to notice in this expression for $D$ is that $\sum_{k=1}^L P_{ik} dP_{ik}$ requires a reduction over an entire attention row, which we do not keep in memory during the tiled backward pass. On the other hand, $\sum_{r=1}^d dO_{ir} O_{ir}$ requires only $O$ and its gradient $dO$, which we do have available. Since $O$ was saved during forward and $dO$ is available during backward, we can compute the entire $D$ vector before processing any attention tiles:

$$
D = \operatorname{rowsum}(O\odot dO)\in\mathbb{R}^{L}.
$$

Here $\odot$ denotes elementwise multiplication, and the row sum runs over the feature dimension. This correction accounts for the fact that changing one softmax score changes all the probabilities in its row.

### Reconstructing probabilities from the forward pass

Remember that we also saved the row-wise log-sum-exp during the forward pass:

$$
L_i = \log\sum_{j=1}^L e^{S_{ij}}.
$$

We retain the forward note's notation: plain $L$ in sequence lengths and shapes is the number of tokens, while $L_i$ denotes a saved log-sum-exp value. The loss is $\mathcal{L}$. With the saved normalization, we reconstruct each probability as

$$
P_{ij} = e^{S_{ij} - L_i} = \frac{e^{S_{ij}}}{\sum_{k=1}^L e^{S_{ik}}}.
$$

Because $L_i$ already contains the normalization over all keys, even a small tile can recover the correct probabilities. We do not apply a separate softmax within each tile: that would normalize over only the keys in that tile and produce the wrong result.

### Gradients of queries and keys

Finally, since

$$
S_{ij}=\frac{1}{\sqrt d}\sum_{r=1}^d Q_{ir}K_{jr},
$$

the chain rule gives

$$
dQ_{ir}=\frac{1}{\sqrt d}\sum_{j=1}^L dS_{ij}K_{jr},
\qquad
dK_{jr}=\frac{1}{\sqrt d}\sum_{i=1}^L dS_{ij}Q_{ir}.
$$

In matrix form,

$$
\begin{aligned}
dQ &= \frac{dS K}{\sqrt{d}} \\
dK &= \frac{dS^T Q}{\sqrt{d}}
\end{aligned}
$$


## Tiling the backward pass

The equations above describe full matrices, but we can compute their contributions one tile at a time. The forward pass saves $Q,K,V,O$ and the row-wise log-sum-exp values. Before the tiled backward kernels run, a separate preprocessing step computes $D=\operatorname{rowsum}(O\odot dO)$.

### Tile notation and shapes

We use the same tile notation as the forward note. Split $Q,O,dO$ into $T_q=\lceil L/B_q\rceil$ query tiles, and $K,V$ into $T_k=\lceil L/B_k\rceil$ key-value tiles. From this point on, $i$ and $j$ index tiles rather than individual tokens. In particular, $L_i$ and $D_i$ now denote vectors containing one scalar per row of query tile $i$.

| Quantity | Shape | Meaning |
|---|---|---|
| $Q_i,O_i,dO_i$ | $B_q\times d$ | Query, output, and incoming-gradient tiles |
| $K^{(j)},V^{(j)}$ | $B_k\times d$ | Key and value tiles |
| $L_i,D_i$ | $B_q$ | Saved log-sum-exp and softmax-gradient correction |
| $S_i^j,P_i^j,dP_i^j,dS_i^j$ | $B_q\times B_k$ | Temporary score, probability, and gradient tiles |
| $dQ_i$ | $B_q\times d$ | Query-gradient tile |
| $dK^{(j)},dV^{(j)}$ | $B_k\times d$ | Key- and value-gradient tiles |

These are nominal tile sizes; a final partial tile needs padding and boundary masks in an implementation. As in the forward note, we do not tile along the feature dimension.

### Computing one tile's contributions

Given query tile $i$ and key-value tile $j$, first reconstruct the scores and probabilities:

$$
S_i^j=\frac{1}{\sqrt d}Q_i\left(K^{(j)}\right)^T,
\qquad
P_i^j=\exp\left(S_i^j-L_i\right).
$$

Subtracting $L_i$ means broadcasting its $B_q$ entries across the $B_k$ columns, or `Li[:, None]` in code. Unlike the forward pass's $\widetilde{P}_i^j$, this $P_i^j$ is already normalized over the complete key sequence.

We can then compute

$$
dP_i^j=dO_i\left(V^{(j)}\right)^T,
\qquad
dS_i^j=P_i^j\odot\left(dP_i^j-D_i\right),
$$

where $D_i$ is broadcast across columns in the same way. The tile contributes to the three gradients as follows:

$$
\begin{aligned}
dV^{(j)} &\mathrel{+}= \left(P_i^j\right)^T dO_i, \\
dK^{(j)} &\mathrel{+}= \frac{1}{\sqrt d}\left(dS_i^j\right)^T Q_i, \\
dQ_i &\mathrel{+}= \frac{1}{\sqrt d}dS_i^j K^{(j)}.
\end{aligned}
$$

Unlike the forward pass, backward does not need running maxima or online normalization updates. The saved $L_i$ supplies the complete row normalization, and the precomputed $D_i$ supplies the complete row correction for the softmax derivative. Only the gradient sums remain to be accumulated across tiles.

### Choosing which gradient tile a program owns

The three updates have different reduction directions:

$$
\begin{aligned}
dQ_i &= \frac{1}{\sqrt d}\sum_{j=1}^{T_k}dS_i^j K^{(j)}, \\
dK^{(j)} &= \frac{1}{\sqrt d}\sum_{i=1}^{T_q}\left(dS_i^j\right)^T Q_i, \\
dV^{(j)} &= \sum_{i=1}^{T_q}\left(P_i^j\right)^T dO_i.
\end{aligned}
$$

For $dQ_i$, we fix a query tile and sum over key-value tiles. For $dK^{(j)}$ and $dV^{(j)}$, we fix a key-value tile and sum over query tiles.

If each program owned a query tile and updated all three gradients, different programs would contribute to the same $dK^{(j)}$ and $dV^{(j)}$ locations. Those shared updates would require atomic additions or an additional reduction of partial results.

We instead use two passes:

| Pass | Tile owned by one program | Inner loop | Gradients written |
|---|---|---|---|
| Key/value gradients | Key-value tile $j$ | Query tiles $i=1,\ldots,T_q$ | $dK^{(j)},dV^{(j)}$ |
| Query gradients | Query tile $i$ | Key-value tiles $j=1,\ldots,T_k$ | $dQ_i$ |

Each program keeps its gradient accumulators on chip and writes them once after its inner loop. The outer loops can run in parallel across tiles, batches, and MHA heads because each program writes a distinct output region.

### Complete tiled schedule

The following is pseudocode for non-causal attention. `load`, `store`, and tile iterators stand for the corresponding memory operations and program-grid assignments; this is not an executable Triton kernel. All gradient accumulators start at zero.

```python
# Preprocessing: reduce over features, one scalar per query row.
D = rowsum(O * dO)

# Pass 1: one program per key-value tile, batch, and head.
for j in parallel_key_value_tiles:
    Kj, Vj = load(K_tile(j)), load(V_tile(j))
    dKj, dVj = zeros_like(Kj), zeros_like(Vj)

    for i in query_tiles:
        Qi, dOi = load(Q_tile(i)), load(dO_tile(i))
        Li, Di = load(L_tile(i)), load(D_tile(i))

        Sij = (Qi @ Kj.T) * scale
        Pij = exp(Sij - Li[:, None])
        dVj += Pij.T @ dOi
        dPij = dOi @ Vj.T
        dSij = Pij * (dPij - Di[:, None])
        dKj += (dSij.T @ Qi) * scale

    store(dK_tile(j), dKj)
    store(dV_tile(j), dVj)

# Pass 2: one program per query tile, batch, and head.
for i in parallel_query_tiles:
    Qi, dOi = load(Q_tile(i)), load(dO_tile(i))
    Li, Di = load(L_tile(i)), load(D_tile(i))
    dQi = zeros_like(Qi)

    for j in key_value_tiles:
        Kj, Vj = load(K_tile(j)), load(V_tile(j))

        Sij = (Qi @ Kj.T) * scale
        Pij = exp(Sij - Li[:, None])
        dPij = dOi @ Vj.T
        dSij = Pij * (dPij - Di[:, None])
        dQi += (dSij @ Kj) * scale

    store(dQ_tile(i), dQi)
```

![Flash Attention Backward Pass](figures/flash_attention_backward.png)

Here `scale` is $1/\sqrt d$, and `L_tile(i)` refers to the saved log-sum-exp values. A Triton implementation should accumulate $D$ and the gradient sums in FP32, with appropriate operand casts for the matrix multiplications, as in the forward kernel.

This schedule reconstructs $P_i^j$ and $dS_i^j$ twice, once in each pass. The extra arithmetic avoids atomic gradient updates between programs. It is one way to schedule FlashAttention-2 backward; the mathematical gradients do not depend on this choice of schedule.

# Quick Notes

For GQA, a key-value head is used for multiple query heads.
Because of that, in the flash_attention_backward_dkv_kernel, we run the grid over the key-value heads, and then sum up the contributions from all the query heads.

Just like we did in the forward pass, we can use the causality mask to avoid computing parts that do not contribute to the output.
Note that we get no contribution from tiles where the $P_{ij}$ is 0 which also makes $dS_{ij}$ 0.
This happens for key index > query index.

While computing the $dQ$, the query index is fixed and we sweep over the key index, so we can use the same upper bound logic we have used in the forward pass.

For $dKV$, we have a fixed key-value index and we sweep over the query index, so in this case we need to pass the query indexes that are too small.
We also set the offsets of the blocks accordingly.

current results

attention_backward_mha_causal:
   sequence_length  Triton Flash backward  PyTorch SDPA backward
0            128.0               0.498182               0.030754
1            256.0               0.537601               0.036850
2            512.0               0.499748               0.054946
3           1024.0               0.523507               0.106402
4           2048.0               0.518665               0.298525
5           4096.0               1.147672               0.860826
6           8192.0               4.230964               3.019087

todos

Add a fused, square-MHA backward kernel computing dQ, dK, and dV in one launch.
Fold preprocessing of D = sum(O * dO) into that kernel.
Use the more efficient transposed dK/dV layout and exp2 probability reconstruction.
Retain the current generic kernels for rectangular attention and GQA/MQA.