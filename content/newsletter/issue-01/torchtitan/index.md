---
title: "What made up the 4 times over the initial GB300 NVL72 baseline in training an 816B MoE model"
date: 2026-12-20
description: "Meta's PyTorch team and NVIDIA doubled training throughput on GB300 NVL72, then doubled it again on Vera Rubin NVL72."
hiddenInHomeList: "true"
---

**Question.** In short benchmark runs that train an 816B-parameter MoE model on a single rack, Meta's PyTorch team and NVIDIA reached, with MXFP8, up to 4 times the per-GPU throughput of their initial GB300 NVL72 baseline. What did they change to get there?

**Answer.** Optimizing TorchTitan doubled throughput on GB300 NVL72, and further optimizations on Vera Rubin NVL72 doubled it again. The TorchTitan features the post names include MoE kernels that fuse communication with computation, MXFP8 training, and offloading of activations and optimizer state. In microbenchmarks of the MoE kernel alone, Vera Rubin was 1.81 to 1.83 times as fast as GB300.

## What was measured

The model is an 816B-parameter mixture-of-experts (MoE) model, in a workload modeled on Muse Spark Open pretraining. The weights and training code of Muse Spark Open are openly available. Training used TorchTitan, which the post describes as the open source, PyTorch-native training platform.

Both the GB300 NVL72 baseline and the Vera Rubin NVL72 runs use 64 GPUs of a single rack. The sequence length is 32K, and each step processes approximately 2.1M tokens. The comparison is of steady-state per-GPU throughput over short benchmark runs, and the post calls these early results.

The results ran within a single NVL72 rack. For runs that grow beyond one rack, the post names ConnectX-9 SuperNICs over Quantum-X800 InfiniBand or Spectrum-X Ethernet as the connection between racks.

The recipe combines three kinds of parallelism: FSDP2 sharding, context parallelism to split long sequences across GPUs, and expert parallelism across all 64 GPUs.

## What made up the 4 times

Optimizing TorchTitan for this workload doubled throughput on GB300 NVL72 alone. Further optimizations on Vera Rubin NVL72 added another factor of 2, for a combined 4 times. That is the MXFP8 result. BF16 reached about 3 times.

The baseline and the optimized runs route tokens to experts differently. In the post's terms, the initial baseline used learned routing and the optimized runs use force-balanced expert routing. The 4 times compares runs that differ in routing as well as in software and hardware.

## Changes to TorchTitan

The table lists the TorchTitan and PyTorch features the post names and what each does. The post reports the doubling on GB300 NVL72 for the optimized recipe as a whole.

| Change | What it does |
| --- | --- |
| Dist-MoE | A dropless MoE implementation. Its kernels fuse communication with computation and process dynamically routed tokens without token dropping |
| MXFP8 training | Low-precision compute for the MoE experts and selected linear layers, with FP32 master weights |
| FlashAttention 4 | Attention kernels with variable-length sequence support |
| Activation offloading | Frees GPU memory and reduces the need to recompute activations during the backward pass |
| Optimizer state offloading | Moves optimizer state to CPU memory over NVLink-C2C, so the 816B-parameter model fits on a single rack |

The Dist-MoE kernels are written in CuTe DSL. They use symmetric GPU memory over NVLink and CUDA Graphs.

Figure 1 shows the data that leaves a GPU during training and the link each kind uses.

![Data that leaves one GPU during training, and the links it uses](fig1.svg)

*Figure 1. MoE-layer tokens travel over NVLink 6 to experts on other GPUs. The two kinds of offloading the post lists use NVLink-C2C, the link between each Vera CPU and its GPUs.*

The benchmark recipe in the TorchTitan repository, read at [commit 814df1c](https://github.com/pytorch/torchtitan/blob/814df1c9e892f0e45bb2af5523c1968c52e7262b/torchtitan_recipes/models/muse_spark.py#L641-L712), offloads activations and keeps the Adam moments on the GPU. Its docstring calls the recipe benchmark only, because forced balanced routing replaces the routers and the run does not train a usable model.

## Two links that make Vera Rubin NVL72 faster

On Vera Rubin NVL72, NVLink 6 connects 72 Rubin GPUs and 36 Vera CPUs in a single NVLink domain, with 3.6 TB/s per GPU and 260 TB/s per rack. According to the post, for MoE models this all-to-all bandwidth keeps expert dispatch off the critical path.

NVLink-C2C links each Vera CPU to its GPUs and has higher throughput than on GB300. Training state offloaded to CPU memory moves faster, so less of the transfer time shows up in each step.

The post also presents microbenchmarks of Dist-MoE on its own. They use expert width 6,144 and 2,048 tokens per GPU, with what the post calls balanced routing. Vera Rubin is about 1.8 times as fast as GB300 with both BF16 and MXFP8, and the data sent and received over NVLink grows by about the same factor. The table gives two kernels from the post's table, which is titled "Training Benchmark (64 GPUs on NVL72)".

| Kernel and metric | GB300 | Vera Rubin | Ratio |
| --- | ---: | ---: | ---: |
| BF16, compute (TFLOPs/s/GPU) | 1,295 | 2,370 | 1.83 |
| BF16, NVLink TX/RX (GB/s) | 93.5 | 168.4 | 1.80 |
| MXFP8 Mega, compute (TFLOPs/s/GPU) | 2,062 | 3,736 | 1.81 |
| MXFP8 Mega, NVLink TX/RX (GB/s) | 145.7 | 257.9 | 1.77 |

```text
The compute ratios are the speedups in the post's table. The NVLink ratios are computed here
BF16: 168.4 ÷ 93.5 = 1.80
MXFP8 Mega: 257.9 ÷ 145.7 = 1.77
```

## Planned next

Next, the authors are extending the TorchTitan stack on Vera Rubin with async checkpointing, which saves checkpoints in the background without pausing training. According to the post, Vera Rubin's CPU memory leaves room to stage checkpoints alongside optimizer offloading. They have also implemented an MXFP8 attention kernel and are completing the final steps before release. Attention accounts for most of the compute in long-context training.

The benchmark recipes are in a draft TorchTitan pull request, #6346.

## Related

The [Kimi K3.1 Pro story of this issue](../issue/index.md#top-rubin) measures inference on the same Vera Rubin NVL72. The inference post uses the NVLink domain that connects the 72 GPUs to fetch weights, and this post uses it to send tokens to experts.

## Sources (sections read)

- [PyTorch blog: Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Workload 4× on Vera Rubin NVL72 with TorchTitan](https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/) (Dec 10). The introduction; "NVIDIA Vera Rubin NVL72"; "TorchTitan and PyTorch"; "Benchmark Setup and Results"; "Looking ahead"; "Try it yourself"; the BF16 and MXFP8 Mega rows of the table "Training Benchmark (64 GPUs on NVL72)"
- [pytorch/torchtitan: torchtitan_recipes/models/muse_spark.py at commit 814df1c](https://github.com/pytorch/torchtitan/blob/814df1c9e892f0e45bb2af5523c1968c52e7262b/torchtitan_recipes/models/muse_spark.py#L641-L712). The 64-GPU benchmark recipe

[← Back to Issue 1](../issue/index.md#top-titan)
