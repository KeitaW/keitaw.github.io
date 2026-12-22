---
title: "What a sleeping vLLM kept on the GPU, and the steps that removed it"
date: 2026-12-20
description: "How the authors brought the memory a sleeping vLLM holds from 16,730 MiB on the busiest GPU to 3 MiB on every sampled GPU."
hiddenInHomeList: "true"
---

**Question.** In colocated reinforcement learning, where vLLM and the trainer share the same GPUs, a sleeping vLLM kept 16,730 MiB on the busiest GPU. What was in it, and how did the authors bring it down to 3 MiB?

**Answer.** Of the 16,730 MiB, 4,887 MiB was CUDA context, graph executables and driver state, which can be freed only by a checkpoint or a restart. The authors changed vLLM to release the rest and used the CUDA driver's checkpoint to copy the 4,887 MiB to host RAM. About 128 MiB then still showed on many GPUs. Pinned staging buffers and a NUMA policy lowered the number of those GPUs, and with a driver setting all 132 GPU samples showed 3 MiB. With the checkpoint, the second and third wakes took 6.1 to 6.2 seconds.

## Sleep, and what stays on the GPU

In colocated reinforcement learning, vLLM and the trainer use the same GPUs in turn. vLLM sleeps between its turns, which the post calls rollouts, so that the trainer can use the GPUs. The less memory the sleeping vLLM keeps, the more the trainer has.

The post starts from a level-1 sleep, which keeps the weights in host memory and drops the KV cache. On wake, the weights are copied back to the GPU.

The measurements use DeepSeek-V4.1-Flash on four GPUs of a GB300 node, with driver 610. During a level-1 sleep, 16,730 MiB stayed on the busiest GPU.

## Step 1: release what vLLM owns

Figure 1 shows how the memory on this GPU shrank with each step.

![GPU memory left during sleep, by step](fig1.svg)

*Figure 1. The memory left during sleep fell from 16,730 MiB to 4,887 MiB with the vLLM changes and to 3 MiB with the checkpoint. On some GPUs the value after the checkpoint was 125 to 129 MiB. The 16,730 MiB is the value on the busiest of the four GPUs. The 12,951 MiB and its three parts are from the post's Figure 2.*

Two vLLM fixes free the first 3,779 MiB on the busiest GPU. API servers no longer create CUDA contexts, and the host weight backups are allocated with cudaHostAlloc and locked. Of the 3,779 MiB, 3,410 MiB was CUDA contexts that sat on GPU 0 only.

According to the post, three things still sit on each GPU after that: 1,150 MiB of NCCL communicator buffers, a 6,914 MiB CUDA graph pool, and 4,887 MiB of CUDA context, graph executables and driver state. The last can be freed only by a checkpoint or a restart, and it is what remains when step 1 ends.

## Step 2: checkpoint each worker

The CUDA driver can checkpoint a process. It copies the process's remaining GPU memory to host RAM and later puts it back at the same addresses, so captured CUDA graphs keep working. vLLM does this for every worker after a normal level-1 sleep.

Figure 2 shows what happens during sleep to each kind of memory that one worker holds on the GPU.

![What happens during sleep to one worker's GPU memory](fig2.svg)

*Figure 2. On sleep, the 80 GiB of weights and the 4.8 GiB of CUDA context, graph executables and driver state are copied to host memory and leave the GPU. The KV cache and the graph pool are released. The 1.8–2.2 s of the checkpoint covers the copy and the teardown of the CUDA context. Times are per rank, from cycles 2 and 3 of the checkpoint run.*

The checkpoint does not cover anything that points into another process, GPU or NIC. The authors release these links before the checkpoint, keep their addresses reserved, and rebuild them after the restore.

NCCL communicators are suspended first as well. A communicator that was never suspended makes the checkpoint fail with an out-of-memory error.

After this step, each GPU shows 3 MiB in nvidia-smi, and no process owns it. The 3 MiB is the state that UVM, the part of NVIDIA's driver that manages memory shared between CPU and GPU, keeps as long as any process on the host has initialized CUDA. Many GPUs showed about 128 MiB more, 24 of 28 in the first runs. Step 3 is about that remainder.

## Time to sleep and to wake

According to the post, waking is much faster than restarting, and a wake keeps the captured CUDA graphs. In the second and third cycles of the checkpoint run, sleep took 4.1 to 4.3 seconds and wake took 6.1 to 6.2 seconds. For a restart, the post gives 135 to 175 seconds to load the weights and 79 to 118 seconds to recapture 118 CUDA graphs.

The two tables break the sleep and wake times down by stage. The post gives them per rank, for cycles 2 and 3 of the checkpoint run.

| Sleep, 4.1–4.3 s in all | Time |
| --- | ---: |
| Copy the 80 GiB of weights to the host | 0.75–1.26 s |
| Unmap, release the KV cache and graph pool, suspend NCCL | 0.6–0.8 s |
| Checkpoint: copy 4.8 GiB and tear down the context | 1.8–2.2 s |

| Wake, 6.1–6.2 s in all | Time |
| --- | ---: |
| Restore: rebuild the context and copy 4.8 GiB back | 2.2–3.0 s |
| Map the weight memory | 0.9–1.2 s |
| Copy the weights to the GPU | 0.5–1.1 s |
| Resume NCCL | 1.1–1.9 s |

The checkpoint adds about 6 seconds to one sleep-and-wake cycle. With step 1 alone, the second and third sleeps took 1.8 to 2.0 seconds and the wakes 2.2 to 2.3 seconds. The first wake is sometimes slower, up to 17.1 seconds in the post's tables.

```text
Using the second cycle
Step 1 only: 2.0 s to sleep + 2.3 s to wake = 4.3 s
With the checkpoint: 4.1 s to sleep + 6.1 s to wake = 10.2 s, about 6 s more per cycle
Restart, an estimate from the two parts that the post gives: 135 s to load the weights + 79 s to recapture the CUDA graphs = at least 214 s
```

## Step 3: remove the 128 MiB residue

After the checkpoint, 24 of 28 GPUs in the first runs showed about 128 MiB more than the 3 MiB. The post explains the cause in this order.

1. The weight loaders reused pageable CPU buffers for every layer, so the GPU kept reading the same pageable host memory.
2. On Grace, the GPU reads host memory through the CPU's own page tables. When the GPU touches an entry that NUMA balancing or aging has just changed, it faults.
3. In driver 610, UVM may move the faulting page into GPU memory. When it does, it takes 128 MiB of GPU memory at once (64 × 2 MiB) and keeps it until the process exits.

Driver 580 always puts faulting pages in CPU memory, so the residue does not appear there.

The table gives, for each fix, how many GPUs kept the residue. Pinned staging buffers brought the count from 24 of 28 down to 6 of 40, and with the driver setting it was 0 of 132.

| Fix | GPUs with the 128 MiB residue |
| --- | --- |
| None | 24 of 28 |
| Pinned staging buffers (vllm#67899) | 6 of 40 |
| A NUMA policy, on two nodes with little host memory pressure | 0 of 88. Without a policy, 5 of 24 |
| Strict NUMA binding, on the two nodes with the most host memory pressure | 3 of 40 |
| The driver setting uvm_disable_sam_migration=1 | 0 of 132 GPU samples, over 33 sleeps on two nodes |

The driver setting needs a module reload on each host.

## What the trainer gains

Trainer throughput rose once vLLM kept 12.6 GiB or less, because micro-batch 2 then fits. The post puts that gain at 6 to 7% and everything after it at under 1%. The table of the four measurements is in [Issue 1](../issue/index.md#top-sleep). The 12.6 GiB row matches the second bar of Figure 1.

```text
Computed here: 12,951 MiB ÷ 1,024 = 12.6 GiB
```

## Where the checkpoint can be used

The post describes the checkpoint as an in-place sleep on the same host. NCCL plans support for CRIU (Checkpoint/Restore In Userspace) and for resuming on another node.

Cross-node NCCL symmetric memory has to stay off. The post gives two driver limits as the reason, both about what it calls FABRIC memory. After a restore, a process cannot import the same FABRIC memory from another node again (error 400), and FABRIC memory mapped with peer access fails to restore.

On vLLM main, the checkpoint works for single-node TP (tensor parallelism) without expert parallelism, on driver 610. The measured setup, which combines data and expert parallelism, and cross-node setups need patches from the authors' fork and NCCL pull requests that are still open.

## Sources (sections read)

- [vLLM blog: vLLM Sleep Now Gives the Trainer the Whole GPU, Leaving Just 3 MiB](https://vllm.ai/blog/2026-12-07-sleep-whole-gpu) (Dec 7). The introduction; "What this buys"; "Step 1"; "Step 2"; "Step 3"; "Results"; "Where sleep and wake time goes"; "Why some GPUs keep 128 MiB"; "Limits and next steps"; "Try it"; "What runs with checkpoint"; the trainer throughput table and the sleep and wake tables

[← Back to Issue 1](../issue/index.md#top-sleep)
