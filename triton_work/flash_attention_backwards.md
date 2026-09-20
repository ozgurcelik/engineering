# Flash Attention Backwards Mathematics

The self attention operation is defined as:

$$
O = \operatorname{Attention}(Q,K,V)
= \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V.
$$

And for convenience, we define the attention scores as:

$$
S = \frac{QK^T}{\sqrt{d}} \in \mathbb{R}^{L \times L} \\
P = \operatorname{softmax}(S) \in \mathbb{R}^{L \times L} \\
O = PV \in \mathbb{R}^{L \times d}
$$

Let us have loss function $ \mathcal{L}$, then we have

$$
dO = \frac{\partial \mathcal{L}}{\partial O}
$$

First, we will look at backpropagation through the $O$ to $P$ and $V$. Note that

$$
O_{ij} = \sum_{k=1}^L P_{ik} V_{kj}
$$

So, for $V$, using the chain rule, we have:

$$
\begin{aligned}
dV_{kj} &= \sum_{i=1}^L \frac{\partial \mathcal{L}}{\partial O_{ij}} \frac{\partial O_{ij}}{\partial V_{kj}} \\
&= \sum_{i=1}^L dO_{ij} P_{ik}
\end{aligned}
$$

In matrix form, we have:

$$
dV = P^T dO
$$

For $P$, we have:

$$
dP_{ik} = \sum_{j=1}^L \frac{\partial \mathcal{L}}{\partial O_{ij}} \frac{\partial O_{ij}}{\partial P_{ik}} \\
= \sum_{j=1}^L dO_{ij} V_{kj}
$$

In matrix form, we have:

$$
dP = dO V^T
$$

Now let's look at backpropagation through the softmax operation.
For one row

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

Moving forward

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

We can define a scalar per query $i$ as:

$$
\begin{aligned}
D_i &= \sum_{k=1}^L P_{ik} dP_{ik} \\
&= \sum_{k=1}^L P_{ik} \sum_{j=1}^L dO_{ij} V_{kj} \\
&= \sum_{j=1}^L dO_{ij} \sum_{k=1}^L P_{ik} V_{kj} \\
&= \sum_{j=1}^L dO_{ij} O_{ij}
\end{aligned}
$$

So, we have:

$$
dS_{ij} = P_{ij} (dP_{ij} - D_i)
$$

The important thing to notice in this new write up of $D$ is that $\sum_{k=1}^L P_{ik} dP_{ik}$ had required an entire attention row which we don't have available during backward pass. On the other hand, $\sum_{j=1}^L dO_{ij} O_{ij}$ requires $O$ and its gradient $dO$ which we do have available. Since $O$ was saved during forward and $dO$ is available during backward, we can compute the entire $D$ vector before processing any attention tiles.

Remember that we also have logsum saved during forward pass, which is $L_i = \log \sum_{j=1}^L e^{s_{ij}}$. So, the softmax computation is:

$$
P_{ij} = e^{s_{ij} - L_i} = \frac{e^{s_{ij}}}{\sum_{k=1}^L e^{s_{ik}}}
$$

Because $L_i$ already contains the normalization over all keys, even a small tile can recover the correct probabilities.

Then, with the chain rule, we get:

$$
\begin{aligned}
dQ &= \frac{dS K}{\sqrt{d}} \\
dK &= \frac{dS^T Q}{\sqrt{d}}
\end{aligned}
$$

