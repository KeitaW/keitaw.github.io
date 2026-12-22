---
title: "Why expert-parallel ranks wait for one another in MoE layers even when their mean loads are balanced"
date: 2026-12-20
description: "Experts that are selected together overload one rank at a time. Two techniques place them on different ranks."
hiddenInHomeList: "true"
---

**Question.** At layer 22 of Inkling-FP8, the mean loads of the eight expert-parallel ranks ranged from 0.89 to 1.06 times the overall mean. Why did the ranks still wait for one another at the MoE combine step?

**Answer.** Co-activated experts placed on the same rank surge together, so one rank runs hot on one prefill chunk and another on the next. For Inkling-FP8, step-to-step fluctuation accounted for 75.8% of the cross-rank load variance. Two techniques that place co-activated experts on different ranks raised Inkling-FP8 prefill throughput on eight B200 GPUs by 5.04% over the post's Static EP baseline.

## An MoE layer waits for its busiest rank

In a mixture-of-experts (MoE) layer, the router selects a few experts for each token. With expert parallelism (EP), the experts are divided among ranks. In each MoE layer, tokens are dispatched to the ranks that hold their experts, and the results are combined afterwards.

According to the post, a busy rank takes much longer to finish and forces all the other ranks to wait at the MoE combine step.

In vLLM's default linear placement, each EP rank owns a contiguous block of experts. The post's benchmarks ran on eight B200 GPUs, and its Figure 1 shows eight ranks.

## Spikes that a mean hides

vLLM and SGLang support expert-parallel load balancing (EPLB) to mitigate load skew. According to the post, a conventional EPLB policy tracks each expert's mean token count over a window of steps, periodically migrates experts across ranks, and replicates hot ones when spare slots exist.

The post's Figure 1 shows the loads of eight ranks over 64 prefill chunks at layer 22 of Inkling-FP8. The mean loads of the ranks ranged from 0.89 to 1.06 times the overall mean. The ratio of the busiest rank's load to the mean averaged 1.79 across the chunks and peaked at 2.21. Rank 7 ran hot early in the window and rank 0 ran hot later.

Figure 1 on this page compares the waiting time when experts A and B share a rank (a) and when they sit on different ranks (b). The numbers are made up for this example.

![An example of expert placement and the time ranks wait](fig1.svg)

*Figure 1. When A and B, which are selected together, share a rank, one rank receives 6 tokens in each step and the other waits. The numbers under each expert are the tokens routed to it in step 1 and in step 2. With either placement, each rank averages 4 tokens per step. One time unit is the time to process one token.*

The post splits the cross-rank load variance into two terms. Mean skew comes from each expert's window-average load, and step-to-step fluctuation comes from per-step changes. The table gives the values under linear placement, from prefill traces of the post's three workloads.

| Model | Total variance | Mean skew | Step-to-step fluctuation |
| --- | ---: | ---: | ---: |
| Inkling-FP8 | 0.2088 | 0.0506 (24.2%) | 0.1583 (75.8%) |
| DeepSeek-V4.1-Flash | 0.0605 | 0.0181 (29.9%) | 0.0424 (70.1%) |

According to the post, balancing mean loads does not eliminate per-step spikes. For both models, step-to-step fluctuation accounted for 70% to 76% of the variance.

Shuffling the expert order at random changed little. Averaged over 10 seeds, the post's RandomPerm placement reduced avg_hm, the average per-step ratio of the maximum load to the mean, by 1.66% on Inkling-FP8. On DeepSeek-V4.1-Flash it increased avg_hm by 1.28% for layers 0 to 19 and by 0.08% for layers 20 to 39.

## Technique 1: load-time dispersion

Technique 1 decides the placement when the model loads, from the checkpoint's router weights alone. It needs no warmup data and adds no serving overhead.

The token hidden states that the router would see are missing at load time. The authors computed the layer-averaged router covariance from the checkpoint's gate.weight tensors and found that a few directions dominate its spectrum. On Inkling-FP8 the leading eigenvalue is 54.9 times the median. They use these shared directions to approximate the missing inputs.

Each expert contributes one probe, normalized to unit length so that experts with large weight norms do not dominate. The probes are fed into each layer's centered router, which measures how strongly each expert responds to directions from all layers. A ReLU keeps the strength of the positive responses, and each expert's mean response across the probes is subtracted. The inner product of two normalized rows gives the Pearson correlation of the two experts, and the post uses it as its estimate of co-activation.

Positively correlated experts reinforce each other, so the solver favors placing them apart. For each expert, it considers the ranks with free slots and picks the one whose experts have the lowest total correlation with it. It then swaps pairs across ranks whenever a swap reduces the objective. Applying the same permutation to the router rows and to the expert FFN weights preserves the MoE output.

The placement step takes 3.54 to 4.53 seconds, or 0.7% to 1.5% of startup time including checkpoint I/O.

## Technique 2: online covariance-aware swapping

Technique 2 uses the token counts of live traffic and rebalances co-activated experts as the traffic shifts.

It keeps per-expert token counts over a load window of W steps and rebalances every S steps. The Inkling-FP8 prefill runs used W = 256 and S = 256. The DeepSeek-V4.1-Flash prefill runs used W = 256, with S = 256 for DefaultEPLB and S = 128 for PR #2.

Each step's load is converted to a tile cost. The kernel's M-tile size sets the tile count (16 for MegaMoE, 128 for FP8 block-quantized DeepGEMM), and the cost adds 1 for reading an active expert's weights from HBM.

Each step is weighted by its share of the work, and pairwise swaps of experts minimize the weighted variance across ranks.

The experts of a layer migrate only if two checks pass. The relative variance drop must clear the sampling noise threshold, and the estimated savings must exceed 1,500 routed tokens for each of the experts that move. For a swap that moves two experts, that is 3,000 routed tokens (computed here). Migration is asynchronous and uses no extra HBM.

## Results

The benchmarks ran on eight dedicated B200 GPUs with three prefill workloads. C1 is single-domain books with 64K-token prompts. C2 is a seven-domain mix with prompts of 32K to 128K tokens. C3 is a mixed production gateway with prompts of 2K to 128K tokens, which interleaves high-frequency math and chat traffic, about 85% of requests, with long-context requests from the seven C2 domains. The runs used CompilationMode.NONE.

With both techniques, prefill throughput rose over Static EP by 5.04% for Inkling-FP8 and by 3.29% for DeepSeek-V4.1-Flash. The table gives the post's 3-Suite Mean for each configuration, in seconds. The row labels are the post's. PR #1 is technique 1 and PR #2 is technique 2.

| Configuration | Inkling-FP8 | DeepSeek-V4.1-Flash |
| --- | ---: | ---: |
| Static EP | 41.672 | 30.650 |
| PR #1 (#73053) | 40.715 | 30.238 |
| PR #1 + DefaultEPLB | 40.474 | 30.214 |
| PR #1 + PR #2 | 39.673 | 29.675 |
| 0-Imbalance Oracle | 39.031 | 28.992 |

```text
Computed here from the post's table
Inkling-FP8: 41.672 ÷ 39.673 = 1.0504, the post's 5.04%
DeepSeek-V4.1-Flash: 30.650 ÷ 29.675 = 1.0329, the post's 3.29%
Inkling-FP8: Static EP is 41.672 − 39.031 = 2.641 s above the 0-Imbalance Oracle row. PR #1 + PR #2 removes 41.672 − 39.673 = 1.999 s, or 76% of that
DeepSeek-V4.1-Flash: 30.650 − 28.992 = 1.658 s. PR #1 + PR #2 removes 30.650 − 29.675 = 0.975 s, or 59%
```

In high-concurrency batch decode with Native MTP K=3, the two techniques together raised throughput by 1.07% for Inkling-FP8 at batch size 512 and by 2.29% for DeepSeek-V4.1-Flash at batch size 768. The post measures this over the synchronized decode phase, which excludes prefill and the first token, with W = 512 and S = 768.

Both techniques work with no extra expert replicas, and both pull requests are under review in vLLM.

## Related

The [Kimi K3.1 Pro story of this issue](../issue/index.md#top-rubin) also changes where expert weights are placed. According to that post, each Rubin GPU has two dies. Each expert's weights are placed on one die and its tiles run only on that die's SMs, which cuts the MoE kernel time by 16 to 18% at EP16 decode sizes.

## Sources (sections read)

- [vLLM blog: Cov-EPLB: Covariance-Aware Expert Load Balancing for MoE Serving in vLLM](https://vllm.ai/blog/2026-12-12-cov-eplb-expert-load-balancing) (Dec 12). TL;DR; "Motivation", with the Figure 1 caption and the variance table; "Technique 1"; "Technique 2"; the workload table; "2. Disaggregated prefill results"; the decode results
- [vLLM blog: Optimizing Kimi K3.1 Pro on NVIDIA Vera Rubin](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) (Dec 10). "High throughput: Rubin-local MegaMoE and KDA decode"

[← Back to Issue 1](../issue/index.md#brief-eplb)
