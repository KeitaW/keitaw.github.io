---
title: "Which requests are behind the reversal between SGLang and vLLM in TraceBench"
date: 2026-12-26
description: "At two episode starts per second, SGLang's waits over 10 seconds fell mostly on requests with 16,384 or more tokens left to prefill after cache hits."
hiddenInHomeList: "true"
---

**Question.** In Particle's TraceBench study, SGLang had the lower time to first token (TTFT) at p90 and vLLM had the lower one at p99. Where do the two servers trade places, and which requests are on each side?

**Answer.** At two episode starts per second, the curves cross between the 97th and 98th percentiles. SGLang's longest waits fell mostly on requests with 16,384 or more prompt tokens to prefill. On vLLM, the median wait was similar whatever was left to prefill.

## What was run

Particle published the study on December 23. It used one machine with eight B200 GPUs. vLLM 0.35.0 ran on four of them and SGLang 1.0.0 on the other four, and both served DeepSeek V4.1 Flash 1214. The prompts are synthetic and keep the sizes, shared prefixes and pauses of recorded coding sessions.

In the runs used here, a new episode started at even intervals, whether or not the server was keeping up. Each trial replayed 96 episodes, between 612 and 636 requests, drawn from 383 relatively short episodes with at most 3,200 generated tokens and 20 seconds of pauses. Inside an episode, a request was sent after the previous answer and the recorded pause. Each rate had three paired trials with the same episodes on both servers.

The study fixed one configuration per server for all loads. These are the settings that decide who is served next.

| Setting | SGLang 1.0.0 | vLLM 0.35.0 |
| --- | --- | --- |
| Requests served at once | up to 8 running requests | up to 4 active sequences |
| Order | `shortest-prefill-first` | first come, first served (default) |
| Token budget | prefill chunks of 8,192 | 8,192 per step, prefill and decode together |
| Prefill admission | no interval set | configured interval of 96 engine steps |

## Where the curves cross

Figure 1 compares the two servers at two starts per second, from the median request to the slowest 1%.

![Time to first token by percentile for SGLang and vLLM at two episode starts per second](fig1.svg)

*Figure 1. Of the seven percentiles shown, SGLang's wait is lower up to p97 and about twice as long at p98 and p99. The percentiles are evenly spaced for reading. Each point is computed here as the median of three trials, from the published request records.*

In the separate trials, the crossing falls between p97 and p98 twice and between p96 and p97 once. At higher rates it moves to a lower percentile. The table lists medians of three trials in seconds, with SGLang first in each cell.

| Starts per second | p50 | p90 | p95 | p99 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.06 / 0.45 | 0.23 / 0.95 | 0.42 / 1.14 | 1.39 / 1.85 |
| 2 | 0.24 / 4.07 | 1.38 / 8.73 | 3.17 / 10.58 | 25.74 / 11.03 |
| 4 | 0.24 / 7.25 | 1.69 / 11.58 | 18.02 / 12.23 | 39.15 / 12.55 |
| 8 | 0.24 / 9.24 | 5.34 / 12.72 | 24.54 / 13.67 | 45.01 / 14.03 |

SGLang's median barely moves from two to eight starts per second, while its p95 goes from 3.17 to 24.54 seconds. A dashboard that shows p50 and p90 would miss most of that change.

## Which requests waited

The records list the prompt length and the cached tokens for each request. The difference is what the server had to prefill. The next table takes the 98 requests per rate that had 16,384 or more tokens to prefill on SGLang and follows the same requests on vLLM.

| Starts per second | Median TTFT, SGLang | Median TTFT, vLLM | Over 10 s, SGLang | Over 10 s, vLLM |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 8.96 s | 3.77 s | 47 of 98 | 11 of 98 |
| 4 | 30.37 s | 5.33 s | 69 of 98 | 20 of 98 |
| 8 | 36.41 s | 6.29 s | 78 of 98 | 20 of 98 |

Requests with fewer than 4,096 tokens to prefill had a median TTFT of 0.20 seconds on SGLang at all three rates. On vLLM the median for that group rose from 4.58 to 7.26 to 9.10 seconds.

```text
Computed here, two starts per second, three trials together
Requests with 16,384 or more tokens to prefill: 98 of 1,877 = 5.2%
Their share of all tokens to prefill on SGLang: 48.7%
Requests over 10 s on SGLang: 53, of which 47 were in this group
```

The two servers can count cached tokens differently, so the grouping was repeated with vLLM's counts. That gives 91 long requests at two starts per second, and 46 of them waited more than 10 seconds on SGLang. The pattern holds with either count.

Prompt length gives a different picture. At two starts per second, 1,012 requests had at least 16,384 input tokens. For 802 of them, fewer than 4,096 were left to prefill, and none of the 802 waited 10 seconds on SGLang.

## What could explain it, and what would test it

The records show when each request was sent and answered. The reasons below are hypotheses from the launch settings.

- SGLang's policy ranks waiting requests by the tokens they have left to prefill. Requests with a lot left can be passed by shorter ones that arrive later. In these trials, 5% of the requests held 49% of the tokens to prefill.
- vLLM admits at most four requests at a time, so later ones wait for a slot.
- vLLM's configured prefill interval was 96 engine steps. The steps in between are left to decoding, which can lengthen the wait for a first token. The scheduler relaxes the interval when no running request is decoding, or when requests were still waiting after the last step that could admit prefill. The published records do not show how often that happened.

Three runs at two starts per second would separate them, each with one change: SGLang with first-come order, vLLM with a limit of eight, and vLLM with an interval of 1. If the order explains SGLang's tail, waits in the group with 16,384 or more tokens should fall and waits in the other groups should rise.

## Checking your own service

1. Record the prompt tokens and cached tokens for each request, and subtract.
2. Split TTFT by the result, with one boundary near your prefill chunk size and one well above it.
3. Compare the groups at p50 and count the waits over your limit.
4. Look at the first request of each session as well. The two groups overlap without being the same. Of the 53 SGLang waits over 10 seconds, 47 were first requests, and 42 of those also had 16,384 or more tokens left to prefill.

Particle's goodput counts output tokens only from requests that meet both of its targets, a first token within 1.5 seconds and an average of at most 20 ms for each later token. A request that misses counts as zero however long it waits. Particle suggests adding a p99 limit when the long waits matter.

## Sources (sections read)

- [Particle: TraceBench Agentic: An inference benchmark built for hillclimbing](https://particle.ai/blog/tracebench-agentic) (Dec 23). "Benchmark design"; "Benchmarking stock vLLM and SGLang"; "What if new users keep arriving?"; "SGLang led at p90, vLLM at p99"
- [ParticleAI/tracebench: experiments/deepseek_1214 at commit d469f5a](https://github.com/ParticleAI/tracebench/tree/d469f5ad7c803a2bd8b46fce06af56f4b30f9413/experiments/deepseek_1214). README; `published/records.zip`, the `even-1`, `even-2`, `even-4` and `even-8` trials and `launch.json`. Percentiles use the nearest-rank method, which reproduces the published p90 and p99
- [vllm-project/vllm: vllm/config/scheduler.py at v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py). `max_num_active_seqs`, `prefill_schedule_interval` and `policy`
- [vllm-project/vllm: vllm/v1/core/sched/scheduler.py at v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py). The conditions that defer prefill (`defer_prefills`, `prefill_capacity_bound`)

[← Back to Issue 2](../issue/index.md#top-tracebench)
