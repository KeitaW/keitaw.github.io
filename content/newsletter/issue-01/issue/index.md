---
title: "Issue 1: December 7–13, 2026"
date: 2026-12-20
description: "Where the trainer gained when a sleeping vLLM freed GPU memory, Kimi K3.1 Pro on Vera Rubin NVL72, and an 816B MoE training benchmark on one rack."
summary: "Where the trainer gained when a sleeping vLLM freed GPU memory, Kimi K3.1 Pro on Vera Rubin NVL72, and an 816B MoE training benchmark on one rack."
url: /newsletter/issue-01/
---

## Top stories this week

1. [With a CUDA checkpoint and a driver setting, a sleeping vLLM left 3 MiB on every sampled GPU. In the trainer test, about 90% of the throughput gain came with the first reduction, from 16.3 to 12.6 GiB.](#top-sleep)
2. [Kimi K3.1 Pro on Vera Rubin NVL72 reached up to 8.08 times the per-GPU throughput of GB300 NVL72 at the same interactivity. One of the changes behind it is a prefill layout that changes with load.](#top-rubin)
3. [Meta and NVIDIA benchmarked an 816B MoE training workload on one Vera Rubin NVL72 rack. With MXFP8, per-GPU throughput reached up to 4 times the initial GB300 NVL72 baseline.](#top-titan)

## Also in this issue

- [NCCL's bandwidth test named the two ranks behind a slow job whose links all looked healthy.](#brief-nccl)
- [MoE ranks with balanced mean loads still wait for one another, and two techniques separate the experts that are activated together.](#brief-eplb)
- [A lookup table converted to BF16 on ROCm replaced fused kernels with 44 PyTorch kernels for one layer at batch 8.](#brief-amd)

## vLLM now sleeps with 3 MiB left on a GPU. Where did the trainer's speedup come from? {#top-sleep}

Authors from Alibaba Cloud, Inferact and NVIDIA cut the memory a sleeping vLLM holds from 16,730 MiB (16.3 GiB) on the busiest GPU of a GB300 node to 3 MiB on every sampled GPU. In their test of the trainer that shares those GPUs, the micro-batch went from one to two when the memory vLLM kept fell from 16.3 to 12.6 GiB per GPU. Trainer throughput rose from 3,041 to 3,235 tokens per second per GPU, about 90% of the gain across the four runs.

In colocated reinforcement learning, vLLM and the trainer use the same GPUs in turn, and vLLM sleeps during the trainer's turn. The memory vLLM keeps on a GPU while it sleeps is taken from the trainer.

For the trainer's side, the authors trained a 46B model on four GPUs of the GB300 node with FSDP2 at sequence length 8,192. The first row, which the post labels nightly, is vLLM before the changes. The micro-batch changes once, between the first two rows.

| Memory the sleeping vLLM keeps, per GPU | Micro-batch | Trainer throughput, tokens/s per GPU |
| --- | ---: | ---: |
| 16.3 GiB (nightly) | 1 | 3,041 |
| 12.6 GiB (part of Step 1) | 2 | 3,235 |
| 4.8 GiB (after Step 1) | 2 | 3,236 |
| 3–129 MiB (after Step 2) | 2 | 3,257 |

From the first row to the last, throughput rose by 216 tokens per second per GPU, and 194 of the 216 came between the first two rows (194 ÷ 216, about 90%). The post puts that step at 6 to 7% and everything after it at under 1%.

The memory measurements use DeepSeek-V4.1-Flash on the same four GPUs. Before the changes, 16,730 MiB stayed on the busiest GPU during a level-1 sleep, which keeps the weights in host memory and drops the KV cache. In Step 1, the authors changed vLLM to release what it owns, which left 4,887 MiB of CUDA context, graph executables and driver state. That remainder can be freed only by a checkpoint or a restart.

In Step 2 they used the CUDA driver's checkpoint, which copies the memory to host RAM and later puts it back at the same addresses. Many GPUs then still showed about 128 MiB more. With the driver setting uvm_disable_sam_migration=1, all 132 GPU samples showed 3 MiB. The 3 MiB is state kept by UVM, a part of NVIDIA's driver, and the vLLM workers hold no GPU memory. The last row of the trainer table was measured after Step 2, without this setting.

According to the post, waking is much faster than restarting, and a wake keeps the captured CUDA graphs. In the checkpoint run, the second and third wakes took 6.1 to 6.2 seconds. For a restart, the post gives 135 to 175 seconds to load the weights and 79 to 118 seconds to recapture 118 CUDA graphs.

Source: [vLLM Sleep Now Gives the Trainer the Whole GPU, Leaving Just 3 MiB](https://vllm.ai/blog/2026-12-07-sleep-whole-gpu) (vLLM blog, Dec 7)

[DeepDive: what stayed on the GPU, and the steps that removed it →](../vllm-sleep/index.md)

## For Kimi K3.1 Pro on Vera Rubin, one 16-GPU prefill group or two 8-GPU groups? {#top-rubin}

On SemiAnalysis AgentX, vLLM with Dynamo on Vera Rubin NVL72 served Kimi K3.1 Pro at up to 8.08 times the per-GPU throughput of GB300 NVL72 at the same interactivity. One of the changes NVIDIA and Inferact describe in the December 10 post on the vLLM blog is a prefill layout that changes with load. For prefill, the post says two 8-GPU groups beat one 16-GPU group at mid concurrency, and one 16-GPU group wins at maximum throughput.

The other changes the post describes are a decode layout that also changes with load, balanced prefill ranks with more KV cache capacity, and faster kernels. Interactivity measures how fast a user receives output tokens, and the post's Figure 1 plots throughput against P90 interactivity. On Vera Rubin NVL72, at a P90 interactivity of 238 tokens per second per user, each GPU processed 103.5K tokens per second, counting input and output tokens together. Both systems ran vLLM with Dynamo.

Kimi K3.1 Pro is a mixture-of-experts (MoE) model. Under high concurrency, prefill gets through more input when each GPU runs whole requests than when one prompt is split across eight GPUs. The post labels this layout DEP: data parallelism gives each GPU whole requests, and expert parallelism spreads the expert weights across the GPUs of a group.

In an 8-GPU group, each GPU held its share of the routed experts, about 180 GiB, plus a full copy of the 68 GiB of dense weights, the weights outside the experts. The GPU ran out of memory at load, and the smallest group that fit was 16 GPUs. Its 16 ranks synchronize at every MoE layer, so the slowest rank sets the pace for the whole group.

With Distributed Weight Data Parallelism (DWDP), each GPU keeps part of the dense weights and fetches the rest from its peers over NVLink, two layers ahead. An 8-GPU group then fits, and at mid concurrency two of them beat one 16-GPU group, because less time goes to waiting for the slowest rank. At maximum throughput, many more sessions are active at once, and each one's context has to stay cached between turns. KV cache capacity is then the limit. On a 16-GPU group, DWDP raises the KV cache per GPU from 71 to 129 GiB, and the post names that layout the winner at this load.

Source: [Optimizing Kimi K3.1 Pro on NVIDIA Vera Rubin: Up to 8× the Throughput of GB300](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) (vLLM blog, Dec 10). The descriptions of interactivity and of how throughput counts tokens come from the [LMSYS blog](https://www.lmsys.org/blog/2026-12-08-qwen38-flash-next-mi355x) (Dec 8)

[DeepDive: how prefill came to run on 8-GPU groups →](../dwdp/index.md)

## What changed between the first GB300 run and the Vera Rubin run of an 816B MoE model? {#top-titan}

Meta's PyTorch team and NVIDIA benchmarked a training workload for an 816B-parameter mixture-of-experts (MoE) model on 64 GPUs of a single Vera Rubin NVL72 rack. With MXFP8, a low-precision format used for the MoE experts and selected linear layers, per-GPU training throughput reached up to 4 times their initial baseline, which ran on 64 GPUs of GB300 NVL72. Optimizing TorchTitan for this workload doubled throughput on GB300 NVL72 alone, and further optimizations on Vera Rubin NVL72 doubled it again.

The December 10 post on the PyTorch blog models the workload on Muse Spark Open pretraining. The authors measured steady-state throughput over short benchmark runs with TorchTitan. The baseline and the optimized runs route tokens to experts differently. In the post's terms, the initial baseline used learned routing and the optimized runs use force-balanced expert routing. With BF16, the result was about 3 times the baseline.

The post describes three TorchTitan features. Dist-MoE is an MoE implementation whose kernels fuse communication with computation and process routed tokens without dropping any. Activation offloading frees GPU memory and reduces the need to recompute activations during the backward pass. Optimizer state offloading moves optimizer state to CPU memory, so the 816B-parameter model fits on a single rack. The published 64-GPU benchmark recipe offloads activations and keeps the Adam moments on the GPUs.

Vera Rubin NVL72 connects its 72 GPUs in a single NVLink domain with 3.6 TB/s per GPU. NVLink-C2C, the link between each CPU and its GPUs, has higher throughput than on GB300, so offloaded training state moves faster. In microbenchmarks of the Dist-MoE kernel alone, Vera Rubin was 1.81 to 1.83 times as fast as GB300.

Source: [Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Workload 4× on Vera Rubin NVL72 with TorchTitan](https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/) (PyTorch blog, Dec 10)

[DeepDive: what made up the 4 times, and the changes to TorchTitan →](../torchtitan/index.md)

## In brief

### Every link looked healthy. How did NCCL find the two slow ranks? {#brief-nccl}

In NVIDIA's example, a job ran slower than expected with no errors reported, and ibstat showed every link as active at the expected rate. With NCCL_RUN_DIAGNOSTICS=1, each rank sends a stream of data through the device of its first channel during communicator initialization. NCCL prints a line for each rank more than 30% away from the median, up to 8 lines per mode, and then a count of any further outliers. Two of the eight ranks measured 136.1 Gbit/s against a median of 440.0 Gbit/s, and the post says the outlier lines name the ranks and hosts that stand out. Another process was using the NIC those two ranks tested. According to the NCCL 2.32 user guide, this check runs ib_write_bw from the perftest package. ib_write_bw has to be installed on every participating node, and the nodes have to resolve one another's host names.

Source: [Solve NCCL Communication Issues Faster with Runtime Diagnostics](https://developer.nvidia.com/blog/solve-nccl-communication-issues-faster-with-runtime-diagnostics/) (NVIDIA technical blog, Dec 9). The requirements of the bandwidth check come from the [NCCL 2.32 user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/diagnostics.html)

[DeepDive: how the diagnostics found a busy NIC and a node with a different setting →](../nccl-diagnostics/index.md)

### Why do MoE ranks with balanced mean loads still wait for one another? {#brief-eplb}

When a prefill chunk activates several experts on the same rank, that rank takes much longer to finish, and the other ranks wait for it at the MoE combine step. With co-activated experts, the ones selected together, placed on one rank, this happens on one rank for one chunk and on another for the next. At layer 22 of Inkling-FP8, the mean loads of the eight expert-parallel ranks ranged from 0.89 to 1.06 times the overall mean. Within a chunk, the ratio of the busiest rank's load to the mean averaged 1.79. Two techniques by Ziqi Yin and co-authors, both under review in vLLM, place co-activated experts on different ranks. With both, prefill throughput on eight B200 GPUs rose over the post's Static EP baseline by 5.04% for Inkling-FP8 and by 3.29% for DeepSeek-V4.1-Flash, across the post's three workloads.

Source: [Cov-EPLB: Covariance-Aware Expert Load Balancing for MoE Serving in vLLM](https://vllm.ai/blog/2026-12-12-cov-eplb-expert-load-balancing) (vLLM blog, Dec 12)

[DeepDive: why ranks wait even when their mean loads are balanced →](../cov-eplb/index.md)

### The output was correct and the logs were quiet. Why was SGLang slow on ROCm? {#brief-amd}

On the LMSYS blog on December 8, AMD described how it tuned SGLang to serve Qwen3.8-Flash-Next on a single MI355X. On ROCm, the rotary embedding could convert the RoPE sine and cosine table to BF16. The fused kernels that prepare the Qwen Sparse Attention (QSA) indexer read the table as FP32, so a dtype check disabled them, and the preparation fell back to eager PyTorch. The authors counted 44 PyTorch kernels there for one layer at batch 8. The output was correct and nothing showed up in the logs. The authors caught the fallback by counting kernels per layer in the ROCm and CUDA traces. With the table kept in FP32, AgentX at concurrency 8 showed median interactivity up 28% and P90 interactivity up 75%. P90 interactivity is the reciprocal of the 90th-percentile inter-token latency.

Source: [Qwen3.8-Flash-Next on AMD Instinct MI355X: Fast Serving and Optimization with SGLang](https://www.lmsys.org/blog/2026-12-08-qwen38-flash-next-mi355x) (LMSYS blog, Dec 8)
