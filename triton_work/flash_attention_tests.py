# %%
import sys
import unittest

import matplotlib.pyplot as plt
import numpy as np
import torch
import triton
import triton.testing

from flash_attention import (
    FlashAttentionFunc,
    preprocess_kernel,
    flash_attention_backward_dkv_kernel,
    flash_attention_backward_dq_kernel,
    flash_attention_forward,
    flash_attention_forward_gqa,
    flash_attention_forward_gqa_autotuned,
    flash_attention_forward_kernel_autotuned,
    flash_attention_forward_kernel_tk_trick_autotuned,
    flash_attention_forward_stages_autotuned,
    naive_attention,
    pytorch_attention,
)

# %%
# Run just these correctness tests (no plots or benchmarks):
# python flash_attention_tests.py --backward-only
# python flash_attention_tests.py --benchmark-backward
@unittest.skipUnless(torch.cuda.is_available(), "Triton correctness tests require a GPU")
class BackwardKernelCorrectness(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.device = triton.runtime.driver.active.get_active_torch_device()

    def random_tensor(self, shape, dtype, strided=False):
        if strided:
            # Exercise non-unit feature strides and independent head/row strides.
            return torch.randn(*shape[:-1], shape[-1] * 2,
                               device=self.device, dtype=dtype)[..., ::2]
        return torch.randn(shape, device=self.device, dtype=dtype)

    def preprocess(self, O, dO, tile):
        B, H, Nq, d = O.shape
        Di = torch.full((B, H, Nq), float("nan"), device=self.device)
        preprocess_kernel[(triton.cdiv(Nq, tile), B * H)](
            O, dO, Di, *O.stride(), *dO.stride(), *Di.stride(),
            Nq, d, tile, H,
        )
        return Di

    def test_preprocess(self):
        # Single/multiple heads, partial tiles, and multiple reduction widths.
        for shape, strided in [((1, 1, 32, 32), False),
                               ((2, 3, 33, 64), False),
                               ((2, 2, 17, 128), True)]:
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                with self.subTest(shape=shape, dtype=dtype, strided=strided):
                    O = self.random_tensor(shape, dtype, strided)
                    dO = self.random_tensor(shape, dtype, strided)
                    actual = self.preprocess(O, dO, 32)
                    # Multiplication must happen in FP32 as well as reduction.
                    expected = (O.float() * dO.float()).sum(-1)
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_dkv(self):
        # B, Hq, Hk, Nq, Nk, d, query tile, key tile, strided
        configs = [
            (1, 1, 1, 32, 32, 32, 32, 32, False),
            # Multiple full tiles in both stages, plus partially filled tails.
            (1, 2, 1, 257, 289, 32, 128, 32, False),
            (1, 2, 1, 289, 257, 32, 32, 128, False),
            # Unequal tiles crossing the diagonal, plus partially filled tails.
            (1, 2, 1, 65, 97, 32, 64, 32, False),
            (1, 2, 1, 97, 65, 32, 32, 64, False),
            (2, 3, 3, 33, 17, 64, 16, 32, False),
            (2, 2, 2, 17, 49, 32, 32, 16, True),
            (1, 4, 2, 33, 49, 32, 16, 32, False),
            (2, 4, 1, 17, 33, 32, 32, 16, False),
        ]
        for B, Hq, Hk, Nq, Nk, d, Bq, Bk, strided in configs:
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for causal in (False, True):
                    # Reference auxiliaries isolate dKV from forward/preprocess bugs;
                    # pipeline auxiliaries also exercise their integration.
                    for source in ("reference", "pipeline"):
                        with self.subTest(shape=(B, Hq, Hk, Nq, Nk, d),
                                          dtype=dtype, causal=causal, source=source):
                            Q = self.random_tensor((B, Hq, Nq, d), dtype, strided)
                            K = self.random_tensor((B, Hk, Nk, d), dtype, strided)
                            V = self.random_tensor((B, Hk, Nk, d), dtype, strided)
                            dO = self.random_tensor(Q.shape, dtype, strided)
                            # FP64 math/autograd reference from the exact input values.
                            qr = Q.double()
                            kr = K.double().requires_grad_(True)
                            vr = V.double().requires_grad_(True)
                            scores = (qr @ kr.repeat_interleave(Hq // Hk, dim=1).transpose(-1, -2)) * d**-0.5
                            if causal:
                                mask = torch.arange(Nq, device=self.device)[:, None] >= torch.arange(Nk, device=self.device)[None, :]
                                scores = scores.masked_fill(~mask, -float("inf"))
                            ref = scores.softmax(-1) @ vr.repeat_interleave(Hq // Hk, dim=1)
                            dk_ref, dv_ref = torch.autograd.grad(ref, (kr, vr), dO.double())
                            if source == "reference":
                                L = scores.detach().logsumexp(-1).float()
                                Di = (ref.detach() * dO.double()).sum(-1).float()
                            else:
                                forward = flash_attention_forward if Hq == Hk else flash_attention_forward_gqa
                                O, L = forward(Q, K, V, is_causal=causal)
                                Di = self.preprocess(O, dO, Bq)
                            dK = torch.full(K.shape, float("nan"), device=self.device, dtype=dtype)
                            dV = torch.full(V.shape, float("nan"), device=self.device, dtype=dtype)
                            # Each program sums all query heads sharing its KV head.
                            flash_attention_backward_dkv_kernel[(triton.cdiv(Nk, Bk), B * Hk)](
                                Q, K, V, dO, Di, L, dK, dV,
                                *Q.stride(), *K.stride(), *V.stride(), *dO.stride(),
                                *Di.stride(), *L.stride(),
                                *dK.stride(), *dV.stride(),
                                Nq, Nk, d**-0.5, d, Bq, Bk, causal, Hq, Hk,
                            )
                            # Tensor-core rounding and low-precision saved O affect dK.
                            tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
                            # The existing FP32 forward uses TF32 products, so saved
                            # O/L introduce extra error only in the pipeline check.
                            if dtype == torch.float32 and source == "pipeline":
                                tol = 1e-2
                            for name, actual, expected in (("dK", dK, dk_ref), ("dV", dV, dv_ref)):
                                with self.subTest(gradient=name):
                                    torch.testing.assert_close(actual.float(), expected.float(),
                                                               atol=tol, rtol=tol)

    def test_dq(self):
        # B, Hq, Hk, Nq, Nk, d, query tile, key tile, strided
        configs = [
            (1, 1, 1, 32, 32, 32, 32, 32, False),
            # Multiple full tiles in both stages, plus partially filled tails.
            (1, 2, 1, 257, 289, 32, 128, 32, False),
            (1, 2, 1, 289, 257, 32, 32, 128, False),
            # Unequal tiles crossing the diagonal, plus partially filled tails.
            (1, 2, 1, 65, 97, 32, 64, 32, False),
            (1, 2, 1, 97, 65, 32, 32, 64, False),
            (2, 3, 3, 33, 17, 64, 16, 32, False),
            (2, 2, 2, 17, 49, 32, 32, 16, True),
            (1, 4, 2, 33, 49, 32, 16, 32, False),
            (2, 4, 1, 17, 33, 32, 32, 16, False),
        ]
        for B, Hq, Hk, Nq, Nk, d, Bq, Bk, strided in configs:
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for causal in (False, True):
                    # Reference auxiliaries isolate dQ from forward/preprocess bugs;
                    # pipeline auxiliaries also exercise their integration.
                    for source in ("reference", "pipeline"):
                        with self.subTest(shape=(B, Hq, Hk, Nq, Nk, d),
                                          dtype=dtype, causal=causal, source=source):
                            Q = self.random_tensor((B, Hq, Nq, d), dtype, strided)
                            K = self.random_tensor((B, Hk, Nk, d), dtype, strided)
                            V = self.random_tensor((B, Hk, Nk, d), dtype, strided)
                            dO = self.random_tensor(Q.shape, dtype, strided)
                            # FP64 math/autograd reference from the exact input values.
                            qr = Q.double().requires_grad_(True)
                            kr = K.double().requires_grad_(True)
                            vr = V.double().requires_grad_(True)
                            scores = (qr @ kr.repeat_interleave(Hq // Hk, dim=1).transpose(-1, -2)) * d**-0.5
                            if causal:
                                mask = torch.arange(Nq, device=self.device)[:, None] >= torch.arange(Nk, device=self.device)[None, :]
                                scores = scores.masked_fill(~mask, -float("inf"))
                            ref = scores.softmax(-1) @ vr.repeat_interleave(Hq // Hk, dim=1)
                            (dq_ref,) = torch.autograd.grad(ref, (qr,), dO.double())
                            if source == "reference":
                                L = scores.detach().logsumexp(-1).float()
                                Di = (ref.detach() * dO.double()).sum(-1).float()
                            else:
                                forward = flash_attention_forward if Hq == Hk else flash_attention_forward_gqa
                                O, L = forward(Q, K, V, is_causal=causal)
                                Di = self.preprocess(O, dO, Bq)
                            dQ = torch.full(Q.shape, float("nan"), device=self.device, dtype=dtype)
                            flash_attention_backward_dq_kernel[(triton.cdiv(Nq, Bq), B * Hq)](
                                Q, K, V, dO, Di, L, dQ,
                                *Q.stride(), *K.stride(), *V.stride(), *dO.stride(),
                                *Di.stride(), *L.stride(), *dQ.stride(),
                                Nq, Nk, d**-0.5, d, Bq, Bk, causal, Hq, Hk,
                            )
                            # Tensor-core rounding and low-precision saved O affect dQ.
                            tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
                            # The existing FP32 forward uses TF32 products, so saved
                            # O/L introduce extra error only in the pipeline check.
                            if dtype == torch.float32 and source == "pipeline":
                                tol = 1e-2
                            torch.testing.assert_close(dQ.float(), dq_ref.float(),
                                                       atol=tol, rtol=tol)


    def test_end_to_end(self):
        configs = [(1, 2, 2, 32, 32, 32), (2, 4, 2, 33, 49, 64),
                   (2, 4, 1, 49, 17, 32)]
        for B, Hq, Hk, Nq, Nk, d in configs:
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for causal in (False, True):
                    with self.subTest(shape=(B, Hq, Hk, Nq, Nk, d), dtype=dtype, causal=causal):
                        inputs = [self.random_tensor(shape, dtype, strided=True).requires_grad_(True)
                                  for shape in ((B, Hq, Nq, d), (B, Hk, Nk, d), (B, Hk, Nk, d))]
                        refs = [t.detach().double().requires_grad_(True) for t in inputs]
                        q, k, v = refs
                        scores = q @ k.repeat_interleave(Hq // Hk, 1).transpose(-1, -2) * d**-0.5
                        if causal:
                            mask = torch.arange(Nq, device=self.device)[:, None] >= torch.arange(Nk, device=self.device)[None, :]
                            scores = scores.masked_fill(~mask, -float("inf"))
                        expected = scores.softmax(-1) @ v.repeat_interleave(Hq // Hk, 1)
                        actual = FlashAttentionFunc.apply(*inputs, causal)
                        dO = self.random_tensor(actual.shape, dtype, strided=True)
                        expected_grads = torch.autograd.grad(expected, refs, dO.double())
                        actual.backward(dO)
                        tol = 2e-2 if dtype == torch.bfloat16 else 1e-2
                        torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)
                        for name, tensor, ref in zip(("dQ", "dK", "dV"), inputs, expected_grads):
                            with self.subTest(gradient=name):
                                torch.testing.assert_close(tensor.grad.float(), ref.float(), atol=tol, rtol=tol)

    def test_optional_argument_and_partial_gradients(self):
        for needs_grad in ((True, False, False), (False, True, False), (False, False, True)):
            with self.subTest(needs_grad=needs_grad):
                inputs = [self.random_tensor((1, 2, 17, 32), torch.float16).requires_grad_(need)
                          for need in needs_grad]
                refs = [t.detach().double().requires_grad_(need) for t, need in zip(inputs, needs_grad)]
                expected = torch.nn.functional.scaled_dot_product_attention(*refs)
                # sum supplies an expanded (zero-stride) upstream gradient.
                FlashAttentionFunc.apply(*inputs).sum().backward()
                expected.sum().backward()
                for tensor, ref, need in zip(inputs, refs, needs_grad):
                    if need:
                        torch.testing.assert_close(tensor.grad.float(), ref.grad.float(), atol=1e-2, rtol=1e-2)
                    else:
                        self.assertIsNone(tensor.grad)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["sequence_length"], x_vals=[128, 256, 512, 1024, 2048, 4096, 8192],
        line_arg="provider", line_vals=["flash", "pytorch"],
        line_names=["Triton Flash backward", "PyTorch SDPA backward"],
        styles=[("orange", "-"), ("green", "-")],
        xlabel="Sequence length", ylabel="Backward latency (ms)",
        plot_name="attention_backward_mha_causal",
        args={"num_kv_heads": 4, "is_causal": True},
    )
)
def benchmark_backward(sequence_length, provider, num_kv_heads, is_causal):
    """Time backward only, including gradient allocation and Triton preprocessing.

    Forward graphs are built once outside timing and retained for each iteration.
    Both providers use autograd.grad, avoiding leaf-gradient accumulation.
    PyTorch uses its default SDPA backend selection; no backend is forced.
    """
    device = triton.runtime.driver.active.get_active_torch_device()
    B, Hq, d = 2, 4, 64
    torch.manual_seed(0)
    inputs = [torch.randn(shape, device=device, dtype=torch.float16, requires_grad=True)
              for shape in ((B, Hq, sequence_length, d),
                            (B, num_kv_heads, sequence_length, d),
                            (B, num_kv_heads, sequence_length, d))]
    flash = FlashAttentionFunc.apply(*inputs, is_causal)
    pytorch = torch.nn.functional.scaled_dot_product_attention(
        *inputs, is_causal=is_causal, enable_gqa=(Hq != num_kv_heads),
    )
    dO = torch.randn_like(flash)
    def backward(output):
        return torch.autograd.grad(output, inputs, dO, retain_graph=True)
    # Compile/warm up and check all three gradients before timing.
    for actual, expected in zip(backward(flash), backward(pytorch)):
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    output = {"flash": flash, "pytorch": pytorch}[provider]
    return triton.testing.do_bench(lambda: backward(output), warmup=25, rep=100)

if __name__ == "__main__" and "--backward-only" in sys.argv:
    unittest.main(argv=[sys.argv[0]], exit=True)

if __name__ == "__main__" and "--benchmark-backward" in sys.argv:
    benchmark_backward.run(print_data=True, return_df=True)
    sys.exit(0)

# %%
torch.manual_seed(0)

batch_size = 2
num_heads = 4
sequence_length = 32
head_dim = 16

Q = torch.randn(batch_size, num_heads, sequence_length, head_dim)
K = torch.randn(batch_size, num_heads, sequence_length, head_dim)
V = torch.randn(batch_size, num_heads, sequence_length, head_dim)

naive_output = naive_attention(Q, K, V)
pytorch_output = pytorch_attention(Q, K, V)

max_absolute_difference = (naive_output - pytorch_output).abs().max().item()
print(f"Maximum absolute difference: {max_absolute_difference:.3e}")
torch.testing.assert_close(naive_output, pytorch_output, rtol=1e-5, atol=1e-6)

# %%
DEVICE = triton.runtime.driver.active.get_active_torch_device()


# %%
# Reuse the inputs from the naive-vs-PyTorch comparison as BF16 on the GPU.
Q_gpu, K_gpu, V_gpu = (tensor.to(device=DEVICE, dtype=torch.bfloat16) for tensor in (Q, K, V))
flash_output, _ = flash_attention_forward(Q_gpu, K_gpu, V_gpu, is_causal=False)
pytorch_gpu_output = pytorch_attention(Q_gpu, K_gpu, V_gpu)

max_absolute_difference = (flash_output - pytorch_gpu_output).abs().max().item()
print(f"Flash vs PyTorch maximum absolute difference: {max_absolute_difference:.3e}")
# Allow for BF16 rounding differences between the two implementations.
torch.testing.assert_close(flash_output, pytorch_gpu_output, rtol=2e-2, atol=2e-2)
# %%

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["sequence_length"],
        x_vals=[128, 256, 512, 1024, 2048, 4096, 8192],
        line_arg="provider",
        line_vals=["naive", "flash", "pytorch"],
        line_names=["Standard", "Triton Flash", "PyTorch Official"],
        styles=[("blue", "-"), ("orange", "-"), ("green", "-")],
        xlabel="Sequence length",
        ylabel="TFLOPs/sec",
        y_log=True,
        plot_name="attention_naive_vs_flash_vs_pytorch_fp16",
        args={
            "batch_size": 4,
            "num_heads": 8,
            "head_dim": 128,
            "dtype": torch.float16,
        },
    )
)
def benchmark_attention(
    sequence_length,
    provider,
    batch_size,
    num_heads,
    head_dim,
    dtype,
):
    shape = (batch_size, num_heads, sequence_length, head_dim)
    Q = torch.randn(shape, device=DEVICE, dtype=dtype)
    K = torch.randn(shape, device=DEVICE, dtype=dtype)
    V = torch.randn(shape, device=DEVICE, dtype=dtype)

    stream = getattr(torch, DEVICE.type).Stream()
    getattr(torch, DEVICE.type).set_stream(stream)

    if provider == "naive":
        ms = triton.testing.do_bench(lambda: naive_attention(Q, K, V))
    elif provider == "flash":
        ms = triton.testing.do_bench(lambda: flash_attention_forward(Q, K, V, is_causal=False))
    elif provider == "pytorch":
        ms = triton.testing.do_bench(lambda: pytorch_attention(Q, K, V))
    else:
        raise ValueError(f"Unknown provider: {provider}")

    # Count the multiply and add in each of QK^T and softmax(QK^T)V.
    flops = 4 * batch_size * num_heads * sequence_length**2 * head_dim
    return flops * 1e-12 / (ms * 1e-3)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["sequence_length"],
        x_vals=[128, 256, 512, 1024, 2048, 4096, 8192],
        line_arg="provider",
        line_vals=[
            "flash_autotuned",
            "flash_tk_autotuned",
            "flash_stages_autotuned",
            "pytorch",
        ],
        line_names=[
            "flash_attention_forward_kernel + autotuned",
            "flash_attention_forward_kernel_tk_trick + autotuned",
            "flash_attention_forward_stages + autotuned",
            "PyTorch Official",
        ],
        styles=[
            ("orange", "-"),
            ("purple", "-"),
            ("blue", "-"),
            ("green", "-"),
        ],
        xlabel="Sequence length",
        ylabel="TFLOPs/sec",
        y_log=True,
        plot_name="causal_attention_flash_autotuned_variants_vs_pytorch_fp16",
        args={
            "batch_size": 4,
            "num_heads": 8,
            "head_dim": 128,
            "dtype": torch.float16,
        },
    )
)
def benchmark_causal_attention(
    sequence_length,
    provider,
    batch_size,
    num_heads,
    head_dim,
    dtype,
):
    shape = (batch_size, num_heads, sequence_length, head_dim)
    Q = torch.randn(shape, device=DEVICE, dtype=dtype)
    K = torch.randn(shape, device=DEVICE, dtype=dtype)
    V = torch.randn(shape, device=DEVICE, dtype=dtype)

    def flash_autotuned():
        return flash_attention_forward(Q, K, V, is_causal=True, TK_trick=False, autotune=True)

    def flash_tk_autotuned():
        return flash_attention_forward(Q, K, V, is_causal=True, TK_trick=True, autotune=True)

    def flash_stages_autotuned():
        return flash_attention_forward(Q, K, V, is_causal=True, stages=True, autotune=True)

    def pytorch():
        return torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)

    # Check causal outputs and complete autotuning before timing.
    pytorch_output = pytorch()
    for implementation in (flash_autotuned, flash_tk_autotuned, flash_stages_autotuned):
        flash_output, _ = implementation()
        torch.testing.assert_close(flash_output, pytorch_output, rtol=2e-2, atol=2e-2)

    if provider == "flash_autotuned":
        print(f"N={sequence_length}: {flash_attention_forward_kernel_autotuned.best_config}")
        ms = triton.testing.do_bench(flash_autotuned)
    elif provider == "flash_tk_autotuned":
        print(f"N={sequence_length}: {flash_attention_forward_kernel_tk_trick_autotuned.best_config}")
        ms = triton.testing.do_bench(flash_tk_autotuned)
    elif provider == "flash_stages_autotuned":
        print(f"N={sequence_length}: {flash_attention_forward_stages_autotuned.best_config}")
        ms = triton.testing.do_bench(flash_stages_autotuned)
    elif provider == "pytorch":
        ms = triton.testing.do_bench(pytorch)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    # Report the same useful causal FLOPs for all providers, regardless of
    # whether they skip fully masked key tiles using the TK trick.
    causal_pairs = sequence_length * (sequence_length + 1) // 2
    flops = 4 * batch_size * num_heads * causal_pairs * head_dim
    return flops * 1e-12 / (ms * 1e-3)


def plot_attention_results(result, is_causal=False, x_name="sequence_length", xlabel="Sequence Length",
                           ylabel="TFLOPs/sec"):
    """Plot benchmark results as grouped bars with values above each bar."""
    provider_colors = {
        "Triton Flash backward": "tab:orange",
        "PyTorch SDPA backward": "tab:green",
        "Standard": "tab:blue",
        "Triton Flash": "tab:orange",
        "flash_attention_forward_kernel + autotuned": "tab:orange",
        "flash_attention_forward_kernel_tk_trick + autotuned": "tab:purple",
        "flash_attention_forward_stages + autotuned": "tab:cyan",
        "Triton Flash GQA": "tab:orange",
        "Triton Flash GQA + autotuned": "tab:purple",
        "PyTorch Official": "tab:green",
    }

    plt.close("all")
    x_vals = result[x_name].astype(int)
    providers = [column for column in result.columns if column != x_name]
    x_positions = np.arange(len(x_vals))
    bar_width = 0.8 / len(providers)

    fig, ax = plt.subplots(figsize=(14, 7))
    for provider_index, provider in enumerate(providers):
        offset = (provider_index - (len(providers) - 1) / 2) * bar_width
        bars = ax.bar(
            x_positions + offset,
            result[provider],
            width=bar_width,
            label=provider,
            color=provider_colors.get(provider),
        )
        ax.bar_label(bars, fmt="%.2f", padding=3)

    provider_names = " vs ".join(providers)
    attention_name = "Causal attention" if is_causal else "Attention"
    ax.set_title(f"{attention_name} {ylabel}: {provider_names} (FP16)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x_positions, x_vals)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.margins(y=0.1)
    ax.legend()
    fig.tight_layout()

    plt.show()


# %%
# GQA correctness: native Triton GQA vs PyTorch SDPA with enable_gqa.
gqa_batch_size = 2
gqa_num_q_heads = 16
gqa_sequence_length = 64
gqa_head_dim = 32

for gqa_num_kv_heads in (1, 2, 4, 8, 16):
    Q_gqa = torch.randn(
        gqa_batch_size, gqa_num_q_heads, gqa_sequence_length, gqa_head_dim,
        device=DEVICE, dtype=torch.bfloat16,
    )
    K_gqa = torch.randn(
        gqa_batch_size, gqa_num_kv_heads, gqa_sequence_length, gqa_head_dim,
        device=DEVICE, dtype=torch.bfloat16,
    )
    V_gqa = torch.randn(
        gqa_batch_size, gqa_num_kv_heads, gqa_sequence_length, gqa_head_dim,
        device=DEVICE, dtype=torch.bfloat16,
    )

    for is_causal in (False, True):
        flash_gqa_output, _ = flash_attention_forward_gqa(
            Q_gqa, K_gqa, V_gqa, is_causal=is_causal,
        )
        pytorch_gqa_output = torch.nn.functional.scaled_dot_product_attention(
            Q_gqa, K_gqa, V_gqa, is_causal=is_causal, enable_gqa=True,
        )
        max_abs = (flash_gqa_output - pytorch_gqa_output).abs().max().item()
        print(
            f"GQA Hq={gqa_num_q_heads} Hk={gqa_num_kv_heads} "
            f"causal={is_causal}: max abs diff={max_abs:.3e}"
        )
        torch.testing.assert_close(
            flash_gqa_output, pytorch_gqa_output, rtol=2e-2, atol=2e-2,
        )

print("GQA correctness checks passed.")


# %%
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["num_kv_heads"],
        x_vals=[1, 2, 4, 8, 16],
        line_arg="provider",
        line_vals=["flash_gqa", "flash_gqa_autotuned", "pytorch"],
        line_names=[
            "Triton Flash GQA",
            "Triton Flash GQA + autotuned",
            "PyTorch Official",
        ],
        styles=[("orange", "-"), ("purple", "-"), ("green", "-")],
        xlabel="KV heads",
        ylabel="TFLOPs/sec",
        y_log=False,
        plot_name="gqa_attention_flash_vs_pytorch_fp16_n8192",
        args={
            "batch_size": 4,
            "num_q_heads": 16,
            "sequence_length": 8192,
            "head_dim": 128,
            "dtype": torch.float16,
            "is_causal": True,
        },
    )
)
def benchmark_gqa_attention(
    num_kv_heads,
    provider,
    batch_size,
    num_q_heads,
    sequence_length,
    head_dim,
    dtype,
    is_causal,
):
    Q = torch.randn(
        batch_size, num_q_heads, sequence_length, head_dim,
        device=DEVICE, dtype=dtype,
    )
    K = torch.randn(
        batch_size, num_kv_heads, sequence_length, head_dim,
        device=DEVICE, dtype=dtype,
    )
    V = torch.randn(
        batch_size, num_kv_heads, sequence_length, head_dim,
        device=DEVICE, dtype=dtype,
    )

    def flash_gqa():
        return flash_attention_forward_gqa(Q, K, V, is_causal=is_causal)

    def flash_gqa_autotuned():
        return flash_attention_forward_gqa(Q, K, V, is_causal=is_causal, autotune=True)

    def pytorch():
        return torch.nn.functional.scaled_dot_product_attention(
            Q, K, V, is_causal=is_causal, enable_gqa=True,
        )

    # Correctness check and autotune warm-up before timing.
    pytorch_output = pytorch()
    for implementation in (flash_gqa, flash_gqa_autotuned):
        flash_output, _ = implementation()
        torch.testing.assert_close(flash_output, pytorch_output, rtol=2e-2, atol=2e-2)

    if provider == "flash_gqa":
        ms = triton.testing.do_bench(flash_gqa)
    elif provider == "flash_gqa_autotuned":
        print(f"Hk={num_kv_heads}: {flash_attention_forward_gqa_autotuned.best_config}")
        ms = triton.testing.do_bench(flash_gqa_autotuned)
    elif provider == "pytorch":
        ms = triton.testing.do_bench(pytorch)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    # Useful causal FLOPs still scale with query heads, not KV heads.
    causal_pairs = sequence_length * (sequence_length + 1) // 2
    flops = 4 * batch_size * num_q_heads * causal_pairs * head_dim
    return flops * 1e-12 / (ms * 1e-3)


# %%

benchmark_results = benchmark_attention.run(print_data=True, return_df=True)
plot_attention_results(benchmark_results)
# %%

causal_benchmark_results = benchmark_causal_attention.run(print_data=True, return_df=True)
plot_attention_results(causal_benchmark_results, is_causal=True)

# %%

gqa_benchmark_results = benchmark_gqa_attention.run(print_data=True, return_df=True)
plot_attention_results(
    gqa_benchmark_results,
    is_causal=True,
    x_name="num_kv_heads",
    xlabel="KV Heads (Hq=16, N=8192)",
)

# %%

backward_benchmark_results = benchmark_backward.run(print_data=True, return_df=True)
plot_attention_results(
    backward_benchmark_results,
    is_causal=True,
    ylabel="Backward latency (ms)",
)

# %%
