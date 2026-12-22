---
title: "How high-concurrency prefill came to run on 8-GPU groups"
date: 2026-12-20
description: "NVIDIA and Inferact spread the dense weights of Kimi K3.1 Pro across an 8-GPU group so that prefill fits in memory."
hiddenInHomeList: "true"
---

**Question.** Under high concurrency, Kimi K3.1 Pro prefill ran on 16-GPU groups. What did NVIDIA and Inferact change so that it also runs on 8-GPU groups, and what improved as a result?

**Answer.** Each GPU used to hold a full copy of the 68 GiB of dense weights. Now each GPU keeps part of them and fetches the rest from its peers over NVLink, two layers ahead. The post calls this Distributed Weight Data Parallelism (DWDP). With DWDP an 8-GPU group fits, and at mid concurrency two 8-GPU groups beat one 16-GPU group, because less time goes to waiting for the slowest rank.

## Two prefill configurations

Kimi K3.1 Pro is a 2.78T-parameter mixture-of-experts (MoE) model. The post uses one of two prefill configurations depending on concurrency. At low concurrency, one prompt is split across all eight GPUs, which gives a lower time to first token. The post labels this configuration TP8 + DCP8.

At high concurrency, each GPU runs whole requests, and the dense layers need no collectives. According to the post, for the same 8K new tokens per GPU, prefill in this configuration is about 1.5 times as fast as TP8 + DCP8.

The post labels the second configuration DEP. Data parallelism gives each GPU whole requests, and expert parallelism spreads the expert weights across the GPUs of a group.

## An 8-GPU group does not fit in memory

The model has two kinds of weights. Expert weights are used selectively: one token activates about 105B of the model's 2.78T parameters. Dense weights, the weights outside the experts, take 68 GiB.

In DEP, every GPU holds its share of the routed experts plus a full copy of the 68 GiB of dense weights.

In an 8-GPU group, each GPU's share of the experts is about 180 GiB, and the GPU runs out of memory when the model loads. According to the post, without DWDP the smallest DEP prefill group that fits is 16 GPUs.

Figure 1 redraws four of the layouts in the post's Figure 2, which gives what the HBM of one prefill GPU holds out of 278.5 GiB. The post labels the layouts DEP8 and DEP16 for the group size, and DWDP8 and DWDP16 when DWDP is used.

![What the HBM of one prefill GPU holds in four layouts](fig1.svg)

*Figure 1. Values are GiB per prefill GPU, from the post's Figure 2. The post estimates 260 GiB of weights for plain DEP8, 267 GiB with activations, and reports that this layout runs out of memory at load. With DWDP on a 16-GPU group, weights drop from 177.0 to 126.0 GiB and the KV cache grows from 71.4 to 129.4 GiB.*

```text
Computed here from the values in the post's Figure 2
DEP16 to DEP16 + DWDP16, per GPU
Weights: 177.0 − 126.0 = 51.0 GiB less
Activations and workspace: 14.7 − 7.8 = 6.9 GiB less
KV cache: 129.4 − 71.4 = 58.0 GiB more
```

## In a 16-GPU group, the slowest rank sets the pace

The 16 ranks of the 16-GPU group synchronize at every MoE layer, so the slowest rank sets the pace for the whole group. The post describes the slowest rank as one with a longer context or more expert tokens.

The authors measured the share of each step spent waiting for the busiest rank. In an in-server A/B test on DEP16, as the post writes it, they gave the vLLM scheduler a time budget per step: each rank's step is capped by estimated time rather than by token count. The share fell from 30.0% to 24.5%, and prefill throughput rose by 10 to 14%.

## DWDP: fetch the weights a GPU lacks, two layers ahead

With DWDP, each GPU keeps part of the dense weights in its HBM and fetches the rest from its peers over NVLink, two layers ahead. Figure 2 shows which layer's weights GPU 0 fetches while it computes the layers in order.

![The order in which GPU 0 fetches weights under DWDP](fig2.svg)

*Figure 2. While GPU 0 computes one layer, it starts fetching from its peers, over NVLink, the weights for the layer two ahead. It fetches the part of that layer's weights that it does not hold.*

The post gives two reasons the design suits this system. All 72 GPUs in an NVL72 rack share one NVLink domain, and prefill chunks are long enough to hide the copies behind compute.

The routed experts stay on expert parallelism, since copying them would move too much data per layer. DWDP was developed in TensorRT LLM.

## What DWDP changed

With DWDP, an 8-GPU group fits. Prefill capacity can then be added in steps of 8 GPUs to match the decode rate when prefill and decode are disaggregated.

At mid concurrency, two 8-GPU groups with DWDP beat one 16-GPU group, because less time goes to waiting for the slowest rank.

On a 16-GPU group, DWDP raises the KV cache per GPU from 71 to 129 GiB. The post says DWDP frees 58 GiB of HBM per prefill GPU. In the post's Figure 2, 51.0 GiB of that comes from weights and 6.9 GiB from activations and workspace.

At maximum throughput, the 16-GPU group with DWDP wins. KV capacity is the limit at that load, and this configuration has the most free HBM.

## Related

The 16-GPU group here waits at every MoE layer for its slowest rank. The post by Ziqi Yin and co-authors deals with this wait in MoE layers ([DeepDive](../cov-eplb/index.md)).

## Sources (sections read)

- [vLLM blog: Optimizing Kimi K3.1 Pro on NVIDIA Vera Rubin: Up to 8× the Throughput of GB300](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) (Dec 10). TL;DR; the Prefill and Decode parts of "The right parallelism for each phase"; "Data-parallel load balancing"; the Figure 1 caption; the values in Figure 2
- [LMSYS blog: Qwen3.8-Flash-Next on AMD Instinct MI355X](https://www.lmsys.org/blog/2026-12-08-qwen38-flash-next-mi355x) (Dec 8). The description of AgentX, and the statement that total throughput counts both input and output tokens

[← Back to Issue 1](../issue/index.md#top-rubin)
