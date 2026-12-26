---
title: "Issue 2: December 18–23, 2026"
date: 2026-12-26
description: "Which requests waited longest in a public vLLM and SGLang benchmark, what EFAv5's message rate changes for small transfers, and Cloudflare's split of tokenization and image encoding from prefill."
summary: "Which requests waited longest in a public vLLM and SGLang benchmark, what EFAv5's message rate changes for small transfers, and Cloudflare's split of tokenization and image encoding from prefill."
url: /newsletter/issue-02/
---

## Top stories this week

1. [In Particle's coding-agent benchmark at two session starts per second, 47 of the 53 requests that waited more than 10 seconds on SGLang had at least 16,384 tokens left to prefill after cache hits.](#top-tracebench)
2. [AWS introduced EFAv5, which gives a Vera Rubin server 4 times the bandwidth of the EFAv4 generation and up to 10 times the message rate. Published ratios suggest that much smaller messages can fill the link.](#top-efav5)
3. [Cloudflare moved tokenization and image encoding out of its prefill pods. In a test on document images at 32 concurrent requests, the images encoded fell from 1,485 to 278.](#top-tepd)

## Also in this issue

- [GLM-5.4 stores 78 decoder layers and runs 106, and the second pass keeps its own KV for the last 128 tokens.](#brief-glm54)
- [In UCCL's low-latency path over RoCE, a sequence number could be read as a barrier or an atomic once its counter passed 2^30.](#brief-uccl)
- [Tracing every request in llm-d's Endpoint Picker raised its CPU use by about 11% to 26%, and tracing 10% stayed within run-to-run variation.](#brief-llmd)
- [Capturing a CUDA graph worked in isolation and failed inside a speech service, because PyTorch's capture checks also covered CUDA work on another thread.](#brief-cudagraph)

## Which requests waited more than 10 seconds in Particle's SGLang benchmark? {#top-tracebench}

Particle replayed coding sessions against SGLang 1.0.0 and vLLM 0.35.0, each serving DeepSeek V4.1 Flash 1214 on four B200 GPUs. With two new sessions starting per second, 53 of 1,877 requests waited more than 10 seconds for their first token on SGLang. Of those, 47 had at least 16,384 input tokens left to prefill after cache hits, a group that made up 5% of all requests.

The table is computed here from the per-request records Particle published, with three trials together. It groups requests by the tokens SGLang had to prefill, and follows the same requests on both servers. TTFT is the time to first token.

| Tokens left to prefill | Requests | Median TTFT, SGLang | Median TTFT, vLLM | Over 10 s, SGLang | Over 10 s, vLLM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Under 4,096 | 1,537 | 0.20 s | 4.58 s | 0 | 103 |
| 4,096–16,383 | 242 | 0.65 s | 4.11 s | 6 | 27 |
| 16,384 or more | 98 | 8.96 s | 3.77 s | 47 | 11 |

Prompt length alone would have hidden this group. Of the 1,012 requests with at least 16,384 input tokens, 802 had fewer than 4,096 left to prefill, and none of those 802 waited 10 seconds on SGLang.

The split also explains why the winner depends on the percentile. SGLang had the lower p90 at this load, 1.38 seconds against 8.73. vLLM had the lower p99, 11.03 against 25.74. The order reversed in all nine paired trials at two, four and eight starts per second. At one start per second, SGLang's medians were lower at both.

SGLang ran with a policy that puts short prefills first, one possible reason for the long waits in the last group. vLLM ran with at most four active requests and a prefill interval of 96 engine steps, which its scheduler relaxes in some conditions. Either setting could spread waits across all sizes. A run that changes one setting at a time would test these explanations. Particle presents the results as a comparison of two configurations on one machine.

Source: [TraceBench Agentic: An inference benchmark built for hillclimbing](https://particle.ai/blog/tracebench-agentic) (Particle blog, Dec 23) and the [per-request records and launch settings](https://github.com/ParticleAI/tracebench/tree/d469f5ad7c803a2bd8b46fce06af56f4b30f9413/experiments/deepseek_1214) in its repository

[DeepDive: where the two servers cross, and how to check it →](../tracebench/index.md)

## EFAv5 raises bandwidth 4 times and message rate up to 10 times. Which limit applies to small transfers? {#top-efav5}

On December 21, AWS described EFAv5, the fifth generation of its Elastic Fabric Adapter for EC2. On the P7n UltraServer, which uses NVIDIA Vera Rubin NVL72, each GPU gets 1.6 Tbps of EFA bandwidth. The server total of 115.2 Tbps is 4 times the EFAv4 generation. The message rate rises by more: 7 times EFAv4 for a single chip, and up to 10 times for the card with two chips used with Vera Rubin.

A large transfer is limited by bandwidth. A small one can be limited by how many messages the card can process per second. AWS points to mixture-of-experts models, whose layers send bursts of small, irregular transfers between all GPUs, and to inference that runs prefill and decode on separate servers.

A simple model with those two limits shows how far the boundary could move. AWS lists the EFAv5 card at 2 × 800 Gbps and the EFAv4 card at 400 Gbps. Assume each EFAv5 chip has 800 Gbps, twice the EFAv4 card. With 7 times the message rate, the smallest message that fills the link would be 2 ÷ 7 of its EFAv4 size, about 29%. For the whole card at the full 10 times, it would be 4 ÷ 10, or 40%. These are estimates from published ratios, and a message-size sweep on both generations would show the real boundary.

The latency figure uses a different baseline. The 73% reduction AWS reports is measured from the first EFA of 2018, and the same table lists EFAv4 at 63%. If both are reductions in the same latency, EFAv5 takes 27 ÷ 37 of EFAv4's time, about 27% less.

Source: [Introducing EFAv5: Nearly a decade of engineering on AWS Nitro](https://aws.amazon.com/blogs/machine-learning/introducing-efav5-nearly-a-decade-of-engineering-in-the-making/) (AWS Machine Learning Blog, Dec 21)

[DeepDive: what the published ratios say about message size →](../efav5/index.md)

## Cloudflare took tokenization and image encoding out of prefill. What did the prefill GPUs stop doing? {#top-tepd}

Cloudflare splits multimodal inference on Workers AI into four services: tokenization, encoding, prefill and decode. It calls the design TEPD. In a test on document images with DeepSeek-V4.1-Flash-1214 at 32 concurrent requests, TEPD had 4.2 times the request throughput of a prefill-decode setup, and 3.1 times per active GPU. The TEPD side had four more H200 GPUs, 16 against 12.

In the earlier setup, each prefill pod also tokenized text on its CPUs and ran the vision encoder on its GPUs. One large request could hold up tokenization for the others while GPUs waited. The encoder's memory was reserved all the time, although large image requests arrive sporadically, and it left less room for the KV cache.

Splitting the stages let the load balancer see more before it chose a prefill pod. It gets token IDs from the tokenizer service, looks up which prefixes are cached, and skips encoding for images that a cached prefix already covers. In the test, both setups reused 99.36% of prompt tokens. TEPD encoded 278 images where the baseline encoded 1,485, and p90 time to first token fell from 3.16 to 0.49 seconds. The test used a warm cache and eight output tokens per request, which leaves image encoding as a large part of the remaining work.

In production, p95 time to first token went from 10.31 seconds before the cutover to 4.96 after it, and prompt tokens per second rose by 24.2%. Cloudflare notes that traffic mix and fleet size varied between the two windows, so the production numbers describe two periods of a live service.

One result went the other way. For million-token prompts at 4.5 requests per second, median time to first token rose from 1.01 seconds with local tokenization to 1.43 with two tokenizer replicas. In a separate test, one replica took 10 ms to tokenize a million-token prompt and 73 ms to convert the token IDs to JSON.

Source: [Beyond prefill-decode: scaling open-weight multimodal LLMs with TEPD disaggregation](https://blog.cloudflare.com/tepd-disaggregation/) (Cloudflare blog, Dec 23)

[DeepDive: the path of one image request through TEPD →](../tepd/index.md)

## In brief

### GLM-5.4 runs 28 of its layers twice. What does the second pass have to remember? {#brief-glm54}

GLM-5.4 stores 78 decoder layers and executes 106 per token, because the middle 28 run twice with the same weights. The second pass reads the first pass's cache at the 2,048 positions the first pass selected, and adds its own entries for the most recent 128 tokens. Those 128 tokens are what the second pass reads. How much vLLM keeps in memory is a separate setting. Managed as sliding-window layers, the second-pass layers free pages that fall out of the window. The post's layout that splits one long prompt across four prefill GPUs requires `loop_kv_cache_swa: false`.

Source: [GLM-5.4 on vLLM: Day-0 Support for Large Looped Model](https://vllm.ai/blog/2026-12-23-glm54-day0) (vLLM blog, Dec 23)

### Why could UCCL mistake an ordinary write for a barrier in a long-running job? {#brief-uccl}

UCCL's low-latency expert-parallel path attached a sequence number to the last RDMA write to each peer. The receiver reads the upper bits of that field as a barrier or an atomic operation. Once a long-running job's counter reached those bits, an ordinary write could be mistaken for one. The author reproduced it with a CPU test of 17 ranks on two RoCE hosts, with counters started just below each threshold. With assertions off, one rank read −2 after 2^31. With assertions on, the receiver aborted after 2^30. The merged fix sends plain writes without the number. With the fix, both ran 4,000 layers with no count out of range. The path for EFA is unchanged.

Source: [Use plain RDMA writes for low-latency RC transfers, PR #1257](https://github.com/uccl-project/uccl/pull/1257) (uccl-project/uccl, merged Dec 21)

### How much does it cost to trace every request in llm-d's scheduler? {#brief-llmd}

Red Hat engineers measured OpenTelemetry tracing in llm-d's Endpoint Picker, the component that chooses a model server for each request. At 400 requests per second, tracing every request raised its CPU use by about 11% to 26%, or 0.07 to 0.15 cores. With 10% traced, the change ranged from −4% to +7%, within the spread between runs, and client p99 latency overlapped the runs without tracing. One of three live vLLM runs with every request traced reached a p99 of 914 ms, against about 386 ms for the other two, with the cause unknown. They recommend 10% parent-based sampling in production. A parent-based sampler follows a decision already made upstream, so the real ratio can be higher than the setting.

Source: [What Does Tracing Cost the EPP? Measuring OpenTelemetry Overhead in llm-d](https://llm-d.ai/blog/epp-tracing-overhead-in-llm-d) (llm-d blog, Dec 21)

### The CUDA graph captured cleanly alone. Why did it fail inside the running service? {#brief-cudagraph}

Diffio AI captured its speech model's diffusion steps in a CUDA graph, which replays GPU work with less launch overhead. It worked in isolation and failed in the service, where word alignment ran CUDA work on another thread. In the default mode, PyTorch's checks for unsafe operations during capture also cover other threads. Setting `capture_error_mode="thread_local"` limits them to the capturing thread. The author also kept the graph's inputs in private buffers, because the setting alone does not make shared buffers safe. On one RTX PRO 6000 Blackwell GPU with PyTorch 2.9, median local runtime for one minute of input fell from 16.445 to 12.916 seconds. With transcripts held fixed, decoded samples matched the baseline on all 232 evaluation clips.

Source: [Capturing a Diffusion Trajectory in a CUDA Graph Inside a Running Speech Service](https://pytorch.org/blog/capturing-a-diffusion-trajectory-in-a-cuda-graph-inside-a-running-speech-service/) (PyTorch blog, Dec 18)
