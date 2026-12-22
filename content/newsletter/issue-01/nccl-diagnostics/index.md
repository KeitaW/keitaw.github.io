---
title: "How NCCL's runtime diagnostics find the ranks that slow a job when no error is reported"
date: 2026-12-20
description: "NCCL compares every rank with the rest, and two examples show it finding a busy NIC and a node with a different setting."
hiddenInHomeList: "true"
---

**Question.** A multi-node job runs slower than expected, and nothing reports an error. How do NCCL's runtime diagnostics find the ranks that cause it?

**Answer.** They measure or collect the same thing on every rank and report the ranks that differ from the rest. In NVIDIA's first example, two of eight ranks measured 136.1 Gbit/s against a median of 440.0 Gbit/s. In the second, NCCL_IB_HCA was unset on 8 of 512 ranks.

## One slow rank sets the pace, and no error appears

According to NVIDIA's December 9 post, collectives finish at the pace of the slowest rank. In the post's second example, one node out of 64 slows the whole job by about 30%, with no error reported.

The post says the hard part has been identifying which nodes have an issue and what causes it. The post says both kinds of diagnostics are built into NCCL. The network bandwidth check of Example 1 has requirements of its own: according to the NCCL 2.32 user guide, it runs ib_write_bw from the perftest package, ib_write_bw has to be installed on every participating node, and the nodes have to resolve one another's host names.

## Two kinds of diagnostics run at different points in a job

Figure 1 shows where each kind runs. Look at what each one touches: active diagnostics send data between ranks, and RAS diagnostics answer a query.

![Where active diagnostics and RAS diagnostics run in a job](fig1.svg)

*Figure 1. Active diagnostics run during communicator initialization, before any NCCL traffic. RAS diagnostics run in the RAS subsystem of every NCCL process, and ncclras -D can query them while the job runs. Horizontal position shows order, and box widths do not show duration.*

Active diagnostics run synchronously during communicator initialization. Because they occur before any NCCL traffic, the post says, a reported failure typically points to the system: the GPU, the interconnect, the driver or the configuration.

RAS diagnostics run asynchronously inside NCCL's RAS subsystem, which is present in every NCCL process by default. NCCL's documentation expands RAS as reliability, availability and serviceability. The diagnostics compare inventory and configuration across ranks and, according to the post, add no additional cost to the data path.

Both kinds are informational. A flagged condition never aborts communicator creation. Each result line carries [OK] when the check found nothing, or [INFO] when something warrants inspection.

|  | Active diagnostics | RAS diagnostics |
| --- | --- | --- |
| How to get the report | Set NCCL_RUN_DIAGNOSTICS=1 at launch | Run ncclras -D against a running job, or set NCCL_RUN_RAS_DIAGNOSTICS=1 to print it at each communicator initialization |
| Time in the post's example | 5781.1 ms across 8 ranks | 41.8 ms across 512 RAS peers |
| The post's advice | "Use active diagnostics when you suspect a specific node" | "Use RAS diagnostics when the job is already running" |

## Example 1: a busy NIC, found at initialization

The first example is a two-node job whose collectives run at a fraction of the speed seen on other node pairs, while ibstat shows every link as active at the expected rate. To reproduce the problem, the post puts a load on one NIC, mlx5_0, with ib_write_bw from the perftest package.

The post then runs all_reduce_perf from nccl-tests with NCCL_RUN_DIAGNOSTICS=1, and the output covers 8 ranks. Each rank sends a stream of data through the device of its first channel. The test runs between selected pairs of ranks on neighboring nodes, and each rank tests up to two peers. According to the NCCL 2.32 user guide, rank 0 prints a line for each rank more than 30% away from the median, up to 8 lines per mode, and then a count of any further outliers.

```text
Output in the post, with the communicator ID at the end of each line left out
NCCL DIAG [INFO] net bw: 136.1/440.0/440.4 Gbit/s min/median/max same-nic bw (across 8 ranks)
NCCL DIAG [INFO] net bw: same-nic rank 1 : 136.1 Gbit/s, >30% off median 440.0 Gbit/s
NCCL DIAG [INFO] net bw: same-nic rank 5 : 136.1 Gbit/s, >30% off median 440.0 Gbit/s
NCCL DIAG NCCL diagnostics completed in 5781.1 ms across 8 ranks
```

The post's rule for reading this output is "When outliers are below the median, suspect the outliers, not the crowd." A busy NIC leaves most ranks unaffected, so the median stays high and the ranks that tested the busy NIC stand out.

```text
Computed here from the post's output
136.1 ÷ 440.0 = 0.309. Ranks 1 and 5 measured 31% of the median, which is 69% below it
A rank is more than 30% below the median when it measures less than 440.0 × 0.7 = 308.0 Gbit/s
```

On the hosts, rdma resource show qp lists a queue pair on mlx5_0 that belongs to an ib_write_bw process. Once that process is ended, the same check prints [OK] with a minimum, median and maximum of 439.6, 440.7 and 441.2 Gbit/s. The post says every rank then lands within about 1% of the median.

## Example 2: one node with a different setting, found in a running job

The second example is a 64-node job with 512 ranks that runs about 30% slower than the same job did a week earlier. No errors appear, and NCCL_DEBUG=INFO output looks normal on the ranks that are checked.

Run on any node of the job, ncclras -D connects to the local RAS socket on port 28028. The report printed in the post shows eight checks with [OK]: GPU inventory, CUDA driver version, NVIDIA graphics driver version, ECC, NVLink, Xid/SXid, rdma_topo and Paths. The NCCL environment check carries [INFO]. The post says the suite has eleven checks on NCCL 2.32.

```text
Output in the post
NCCL DIAG [INFO] NCCL environment: mismatch across 512 ranks in comm 0x7f3a for NCCL_IB_HCA
NCCL DIAG [INFO] NCCL environment: NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_3,mlx5_4 on rank(s) {0,1,2,3,4,5,6,7,...} (N=504)
NCCL DIAG [INFO] NCCL environment: NCCL_IB_HCA=(unset) on rank(s) {504,505,506,507,508,509,510,511}
NCCL DIAG RAS diagnostics completed in 41.8 ms across 512 RAS peers
```

The check groups ranks by the value of each NCCL_* variable, and unset counts as a value. According to NCCL's documentation, NCCL_IB_HCA selects the RDMA interfaces that NCCL uses. NCCL treats each name in the list as a prefix, so mlx5_1 also matches mlx5_10 where one exists, and a leading = makes the names exact. With the variable unset, NCCL picks the HCAs itself. The post says that on this platform the choice can include a storage-facing NIC that shares a PCIe switch with GPUs. That node's traffic then becomes the slowest in every all-reduce.

Figure 2 follows the setting through the three places NCCL reads, on one of the other 63 nodes (a) and on gpu-b07-14 (b). Compare the third box.

![Where NCCL_IB_HCA comes from on two nodes](fig2.svg)

*Figure 2. NCCL takes a setting from the first place that has it. On gpu-b07-14, /etc/nccl.conf is empty after a reimage, so NCCL_IB_HCA is unset there. Panel (a) shows the content of the shared config file, which the post says matches the other 63 nodes.*

NCCL reads environment variables first, then the user config file named by NCCL_CONF_FILE or ~/.nccl.conf, then /etc/nccl.conf, and the first match wins. In the example, the launcher exports the same environment to every node and no ~/.nccl.conf exists, which leaves the system file. On gpu-b07-14, which had been reimaged, the post calls that file stale and prints it as empty.

The post's fix copies the shared config file over /etc/nccl.conf on gpu-b07-14. The job then needs a restart, because settings are read at communicator creation. After the restart, ncclras -D reports the NCCL_* variables as consistent across 512 ranks, and the post says throughput is back where it was.

## Checks added in NCCL 2.32

According to the post, NCCL 2.31 shipped the diagnostics framework, and NCCL 2.32 adds the following. In the NCCL source, the active check of 2.31.2 is a GPU peer-to-peer test. Version 2.32.3 runs the ib_write_bw check that prints the "net bw" lines of Example 1, when the communicator uses network transport across at least two hosts.

| Kind | Check | What it covers |
| --- | --- | --- |
| Active | Bandwidth validation with ib_write_bw | Same-NIC and cross-NIC paths, using main memory and GPU memory where supported |
| RAS | PCIe configuration | ACS, ATS and IOMMU, which the post calls required for optimal GPUDirect RDMA performance |
| RAS | GPU Xid and NVSwitch SXid collection | Events with host attribution and remediation categories. It requires privileged access to the kernel log |
| RAS | NVIDIA driver version | Consistency across ranks |
| RAS | NVLink link count and link speed | Consistency, which extends the operational-state check of 2.31 |
| RAS | Transport path detection | Which path types NCCL uses between GPUs (NVLink, PCIe, chip-to-chip or network) and which ranks use each |

The post's example for transport path detection is a node that silently falls back from NVLink to PCIe.

## Related

In the [Kimi K3.1 Pro story of this issue](../issue/index.md#top-rubin), 16 ranks synchronize at every MoE layer and the slowest rank sets the pace.

## Sources (sections read)

- [NVIDIA technical blog: Solve NCCL Communication Issues Faster with Runtime Diagnostics](https://developer.nvidia.com/blog/solve-nccl-communication-issues-faster-with-runtime-diagnostics/) (Dec 9). The introduction; "What's new in NCCL 2.32"; "How to determine whether to use active or RAS diagnostics"; "Active diagnostics: Finding an unexpectedly busy NIC"; "RAS diagnostics: One node with a different environment"
- [NCCL documentation: Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/_sources/env.rst.txt) (page source). The entries for NCCL_RAS_ENABLE and NCCL_IB_HCA
- [NCCL 2.32 user guide: Diagnostics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/diagnostics.html). "Network Bandwidth Check"
- NCCL source: [diagnostics.cc at v2.31.2-1](https://github.com/NVIDIA/nccl/blob/v2.31.2-1/src/diagnostics.cc#L109-L124) and [at v2.32.3-1](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/diagnostics.cc#L130-L146)

[← Back to Issue 1](../issue/index.md#brief-nccl)
