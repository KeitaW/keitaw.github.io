---
title: "The path of one image request through Cloudflare's TEPD"
date: 2026-12-26
description: "Cloudflare runs tokenization, encoding, prefill and decode as four services. Checking the cache before encoding let its load balancer skip most of the images in a test."
hiddenInHomeList: "true"
---

**Question.** Cloudflare split tokenization and image encoding from prefill. How does one request with images move through the four services, and where does the time go?

**Answer.** The load balancer gets the tokens first and looks up the cached prefix. It then sends the uncovered images to the encoders and, at the same time, the request to prefill and decode. The embeddings go straight to the chosen prefill GPU. In Cloudflare's test at 32 concurrent requests, this cut the images encoded from 1,485 to 278.

## The path

Take a request with several page images and a question. Figure 1 follows it.

![The path of a request with images through the TEPD services](fig1.svg)

*Figure 1. The load balancer learns what is cached before it uses an encoder GPU. Steps 3a and 3b run in parallel. Embeddings go from the encoder to the prefill GPU without passing through the load balancer.*

1. Tokenize. A tokenizer service on CPUs returns the token IDs and the positions reserved for each image. For DeepSeek's model the number of positions depends on the image dimensions, so the load balancer reads the image header and leaves the pixels alone. A 1024 × 768 image takes 496 positions.
2. Look up. The load balancer computes the same page hashes as vLLM and asks an index which prefixes are cached and where. The index tracked about 745 million keys in about 10 GiB of memory per replica, with a p95 lookup of 5 ms.
3. Encode and prepare, in parallel. Images that a cached prefix covers are skipped, and the rest go to encoder GPUs (3a). The token IDs, image positions and transfer details go to the prefill and decode pods (3b), so prefill can start loading cached KV pages before the encoders finish.
4. Prefill. The chosen prefill GPU receives the embeddings over RDMA and completes the KV cache.
5. Decode. The decode pod takes the KV cache and generates the answer.

The index can be out of date. If a prefix is evicted after the load balancer has skipped an image, the prefill pod finds the embedding missing, fails quickly, and the load balancer tries again.

## Why the place of the cached prefix matters

A cached prefix can sit in the memory of one prefill pod or in Mooncake, a shared store that all pods can read. In an early staging test, the median Mooncake read took 8 ms. Requests that needed one had a median of 486 ms from arrival to scheduling, against 11 ms for requests whose prefix was already on the pod.

The transfer is a small part of that wait. Remote reads took four to five scheduler steps where local hits took one, so a request paid for several rounds of scheduling. Cloudflare patched the connector to start a read as soon as pages are allocated, and short reads can now finish in the same step.

Routing to the pod that holds the prefix avoids the read. On the QuALITY benchmark at 48 concurrent requests, cache-aware routing changed the following.

| Measure | Before | With cache-aware routing |
| --- | ---: | ---: |
| GPU cache hit rate | 58.2% | 87.3% |
| Prompt tokens loaded from Mooncake | 33.2% | 5.0% |

Time in the engine queue fell by 84%, and p50 time to first token was unchanged.

## Reading the encoder test

The baseline had 12 H200 GPUs, four for prefill and eight for decode. TEPD kept those and added four encoder GPUs and four tokenizer replicas on CPUs. The test sent 512 questions about documents, each with four to six page images, with a warm KV cache and eight output tokens per request. Each concurrency level had three trials, and the plotted points cover 7,758 submitted images. The p90 values are averages of the p90 of each run.

| At 32 concurrent requests | Prefill-decode | TEPD |
| --- | ---: | ---: |
| GPUs | 12 | 16 |
| Request throughput, relative | 1 | 4.2 |
| p90 time to first token | 3.16 s | 0.49 s |
| Images encoded | 1,485 | 278 |
| Prompt tokens reused | 99.36% | 99.36% |

```text
Computed here
Images still encoded: 278 ÷ 1,485 = 19%
Throughput for each GPU installed: 4.2 × 12 ÷ 16 = 3.15 times
```

The second result is close to the 3.1 times per active GPU in the post. Both setups reused the same share of prompt tokens, and the baseline still encoded 1,485 images. TEPD's load balancer checks the cached prefix before it calls an encoder, and an image inside that prefix needs no embedding. In the earlier design, the image caches were local to each pod while KV prefixes were shared, so an image could be encoded again even when its KV was available. The post gives the two counts and leaves their breakdown open.

The gain combines two changes, separate encoder GPUs and skipped images. The post reports them together. To estimate the gain for your own traffic, start with the share of image requests whose prefix is already cached. In production, Cloudflare skipped 92.36% of encoder calls for multimodal requests with cached prefixes. Traffic made up of new images would keep the separate GPUs and lose most of the skipping.

## Where the split costs time

A separate tokenizer adds a network step. With prompts of 64K tokens, two tokenizer replicas matched local tokenization at 104 requests per second. With prompts of a million tokens at 4.5 requests per second, p50 time to first token rose from 1.01 to 1.43 seconds.

In a separate test, one replica took 10 ms to tokenize a million-token prompt and 73 ms to convert the token IDs to JSON. Local tokenization also has to tokenize, so the conversion to JSON is the step that the split adds. These are figures from a different test, and they show where to look first.

## Production

Cloudflare moved the production traffic of DeepSeek-V4.1-Flash-1214 on December 9 and 10. TEPD handled 0.8% of requests before the cutover and about 89% after it.

| Measure | Before | After |
| --- | ---: | ---: |
| p95 time to first token | 10.31 s | 4.96 s |
| p99 wait in the prefill queue | 4.43 s | 2.20 s |
| Prompt tokens found on the prefill GPU | 34% | 51% |

Prompt tokens per second rose by 24.2%. The post says that traffic mix and fleet size varied between the two windows. Four encoder replicas with one GPU each serve the whole production deployment.

## Sources (sections read)

- [Cloudflare: Beyond prefill-decode: scaling open-weight multimodal LLMs with TEPD disaggregation](https://blog.cloudflare.com/tepd-disaggregation/) (Dec 23). The introduction; the sections on monolithic inference, disaggregated tokenization and encoding, KV cache-aware routing, the encoder transfer buffer; the three results sections; "TEPD in production"

[← Back to Issue 2](../issue/index.md#top-tepd)
