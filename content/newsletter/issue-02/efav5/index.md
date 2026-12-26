---
title: "What EFAv5's published ratios say about the smallest message that fills the link"
date: 2026-12-26
description: "Message rate grew faster than bandwidth from EFAv4 to EFAv5. In a simple model with two limits, a chip fills its link with messages about 29% as large as before."
hiddenInHomeList: "true"
---

**Question.** AWS says EFAv5 has 4 times the bandwidth of the EFAv4 generation and up to 10 times the message rate. What does that change for a workload that sends many small messages?

**Answer.** It lowers the message size at which the link is full. In a simple model built from the published ratios, one chip fills its link at about 29% of the EFAv4 size. The two-chip card does so at 40%, at the full 10 times. Below it, the model's throughput follows the message rate, so small transfers gain more than the bandwidth ratio.

## The numbers and what each is compared with

AWS gives several ratios in the December 21 post, and they use different baselines.

| Claim | Compared with | Applies to |
| --- | --- | --- |
| 7 times the message rate | EFAv4 | one chip |
| up to 10 times the message rate | EFAv4 | the card with two chips used with Vera Rubin |
| 115.2 Tbps per server, 4 times the bandwidth, with 1.6 Tbps per GPU | the EFAv4 generation | P7n UltraServer |
| 73% lower latency | the first EFA, 2018 | the EFAv5 generation |

The server total matches the figure per GPU: 72 GPUs at 1.6 Tbps is 115.2 Tbps.

## From two ratios to a message size

A network card has two limits. It can move so many bits per second, and it can process so many messages per second. With small messages the second limit comes first. The two limits meet at one message size.

The model below takes throughput as the lower of the two limits. It assumes that the table's "2 × 800 Gbps" means 800 Gbps for each of the two chips, and that both ratios are peak rates measured the same way.

```text
size that fills the link = bandwidth ÷ message rate

Computed here, relative to one EFAv4 chip
one EFAv5 chip:   bandwidth 800 ÷ 400 = 2, message rate 7, size 2 ÷ 7 = 0.29
the EFAv5 card:   bandwidth 1,600 ÷ 400 = 4, message rate 10, size 4 ÷ 10 = 0.40
```

Since AWS writes "up to" for the 10 times, the second size is the smallest that ratio allows. At 8 times, for example, it would be 50%.

Figure 1 draws the two limits for one chip.

![Throughput against message size for one EFAv4 chip and one EFAv5 chip, in relative units](fig1.svg)

*Figure 1. In this model, an EFAv5 chip fills its link at 0.29 of the EFAv4 message size. The lines are computed here from the published ratios of 2 for bandwidth and 7 for message rate. Both axes are relative to the point where an EFAv4 chip fills its link.*

The gain for a given message depends on where it falls. Left of 0.29, both chips are limited by message rate and the ratio is 7. Right of 1, both are limited by bandwidth and the ratio is 2. In between, the ratio slides from 7 to 2. At half the EFAv4 size, for example, the EFAv4 chip reaches half its bandwidth and the EFAv5 chip is already full, which gives a ratio of 4.

Real transfers also pay for protocol overhead, the transfer type and the number of operations in flight. To check the model, run the same sweep over message sizes on an EFAv4 and an EFAv5 instance, with those three held fixed. Divide the size at which EFAv5 reaches full bandwidth by the size for EFAv4. Compare the result with 0.40 if the test uses a whole two-chip card, and with 0.29 only if it isolates one chip. Then look at the measured throughput ratio at the sizes your workload sends.

## Which workloads send small messages

AWS names two patterns. Mixture-of-experts layers send each token to the GPUs that hold its experts, which produces bursts of small, irregular transfers between all GPUs. Inference with separate prefill and decode servers sends the KV cache from one to the other while a request waits.

The way EFA orders packets matters here as well. Its transport, Scalable Reliable Datagram (SRD), spreads the packets of one flow over many network paths, so packets can arrive in any order and are put together at the receiving end. A program that needs to know when all the data has arrived has to track completion separately. For this, EFA offers counting events, which AWS describes as a lightweight signal that suits an unordered, multipath network.

## Latency from one generation to the next

The post's table gives each generation's latency relative to the first one. The last column is computed here, and it takes each percentage as a reduction in the same latency.

| Generation | Year | Bandwidth per card | Latency against EFAv1 | Latency against the previous generation |
| --- | ---: | ---: | ---: | ---: |
| EFAv2 | 2020 | 170 Gbps | 34% faster | 34% lower |
| EFAv3 | 2022 | 200 Gbps | 51% faster | 26% lower |
| EFAv4 | 2024 | 400 Gbps | 63% faster | 24% lower |
| EFAv5 | 2026 | 2 × 800 Gbps | 73% faster | 27% lower |

```text
Computed here
EFAv5 against EFAv4: 1 − (1 − 0.73) ÷ (1 − 0.63) = 1 − 0.27 ÷ 0.37 = 27%
```

Each generation removed roughly a quarter to a third of the latency that was left. AWS heads the column P0 latency. A job that waits for its slowest transfer depends on the other end of the distribution. To see that effect, measure the completion time of the whole collective, or the slowest transfer in each step.

The table also lists throughput under load, at 96% for both EFAv4 and EFAv5. The bandwidth increase comes from the faster link.

## Sources (sections read)

- [AWS Machine Learning Blog: Introducing EFAv5: Nearly a decade of engineering on AWS Nitro](https://aws.amazon.com/blogs/machine-learning/introducing-efav5-nearly-a-decade-of-engineering-in-the-making/) (Dec 21). "The design principles in practice"; "When AI scaled up"; "What has changed, and what has stayed the same", including Table 1; "EFAv5"; "The software that makes it work"

[← Back to Issue 2](../issue/index.md#top-efav5)
