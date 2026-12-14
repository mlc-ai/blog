---
layout: post
title: "Automated Checking of GPU Megakernels with Task Decomposition"
date: 2026-12-14 16:00:00 -0500
author: "MLC Community"
notitle: true
---

<style>
.megaverify-summary { background: #f3f8f7; border-left: 4px solid #2f7d6d; padding: 0.4rem 1.4rem 1rem; border-radius: 8px; margin-bottom: 1.5rem; }
.fig-wide { margin: 1.5rem 0; text-align: center; }
.fig-wide img { max-width: 100%; height: auto; }
.code-note { color: #6b7280; text-align: center; font-size: 0.9em; margin-top: 0.6rem; }
.content pre.highlight { line-height: 1.6; font-size: 15px; padding: 14px 18px; background: #f7f8fa; border: 1px solid #eaecf0; border-radius: 8px; }
.content .highlight .c1, .content .highlight .c { font-style: normal; color: #8a93a3; }
.content .highlight .p { font-size: inherit; line-height: inherit; }   /* the theme enlarges punctuation, which breaks column alignment */
.content .highlight .mv-bad { color: #c4320a; }
.content table + p { margin-top: 1.2rem; }
.content table { border-collapse: collapse; margin: 1rem auto 1.4rem; font-size: 0.95em; }
.content th, .content td { padding: 4px 12px; border-bottom: 1px solid #eaecf0; text-align: left; }
.content th { border-bottom: 2px solid #d0d5dd; }
.content td:last-child, .content th:last-child { text-align: right; }
details.technical-details { border: 1px solid #d0d5dd; border-radius: 10px; padding: 0.6rem 1.1rem; margin: 1.2rem 0; background: #fcfcfd; }
details.technical-details summary { cursor: pointer; font-weight: 600; color: #4a6fa5; }
</style>

<div class="megaverify-summary" markdown="1">

## TL;DR

We built MegaVerify, a compositional checker for complex GPU kernels such as megakernels. An agent decomposes a kernel into tasks and the data transfers between them, and MegaVerify checks each one, guaranteeing that on the tested input no schedule has a data race or a deadlock. On 97 kernels it found 52 bugs, and on MoE megakernels it takes a few minutes, where checking without decomposition may not finish even in tens of minutes.

</div>

High-performance GPU kernels are the foundation of modern LLM systems, and a kernel with a correctness bug can silently corrupt the results of many downstream workloads. As coding agents write and tune more and more kernels, the problem grows: human review cannot keep up with how fast agents change code, and numerical tests and dynamic checkers such as Compute Sanitizer only see one execution on one input. When the schedule is "lucky" enough, a data race from a missing synchronization passes every test without a trace. We need stronger checks. To this end, we are exploring two routes in parallel, with different emphases and suited to different stages of development:

- **Route one: rigorous formal proofs for the final sign-off.** For example, [TxVerify](https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split), which we released recently, builds fully symbolic proofs of PTX-level kernels in Lean.
- **Route two: fast checks and diagnosis during development.** For example, Synccheck and Racecheck in [TIRx Harness](https://blog.mlc.ai/2026/09/29/tirx-harness-an-open-compiler-harness-for-agentic-gpu-programming), which detect data races and deadlocks at low cost and point at where they happen.

<p class="fig-wide"><img src="/img/megaverify/routes.png" width="720" alt="Two routes. On the left, an agent keeps producing new versions of a kernel, human review cannot keep up, and a lucky schedule lets a buggy kernel pass its tests. Route one climbs the mountain to a formal proof that covers all inputs, for the final sign-off; route two, the fast check of this post, finds bugs on concrete inputs as the agent iterates"></p>

This post is about route two. Such checks work well on ordinary kernels, but megakernels bring two new difficulties.

**Diverse and complex forms of synchronization.** The parts of a megakernel hand data to each other through many kinds of synchronization. The code below is simplified from an FP8 MoE megakernel:

```python
# Dispatch a task
mbarrier_wait(task_empty[s])                # (1) wait until this CTA's task slot is free
task_slot[s] = task                         #     write this CTA's task slot
mbarrier_arrive(task_full[s])               # (1) notify this CTA
# (2) write the other CTA's task slot and notify it
st_async(peer.task_slot[s], task, peer.task_full[s])

# A task of the second GEMM layer: wait for the first layer
while ld_acquire(done[e, mt]) < num_tiles:  # (3) poll a global counter
    pass
x = hidden[e, mt]                           #     read the first layer's result
```

In these dozen lines, data is handed over through three kinds of synchronization: (1) an mbarrier within a CTA, (2) an asynchronous write across CTAs, and (3) a counter in global memory. In fact, in megakernels this synchronization can take many diverse and complex forms: a wait across CTAs, for instance, can be any of many polling loops. Many existing GPU verifiers are built on assumptions about specific synchronization patterns, such as collective barriers or restricted forms of intra-CTA mbarrier synchronization. Code beyond these assumptions they can neither recognize nor judge whether its ordering is correct.

**Checking cost that explodes with size.** The Racecheck prototype we built earlier in TIRx Harness checks every pair of potentially conflicting accesses in the launch, so its cost grows rapidly on large and complex kernels. On the FP8 MoE megakernel above, going from 1 to 16 tokens increases the accesses only 8-fold, but Racecheck's time 94-fold, to almost 30 minutes; at 32 tokens, it exceeds the time limit.

<p class="fig-wide"><img src="/img/megaverify/racecheck-scaling.svg" width="524" alt="The Racecheck prototype of TIRx Harness on the FP8 MoE megakernel (148 CTAs): growth of check time against the memory accesses of the launch, both relative to 1 token, on linear axes. 8 tokens: about 5 times the accesses, about 43 times the check time (13 minutes); 16 tokens: 8 times the accesses, 94 times the check time (29 minutes); 32 tokens: about 11 times the accesses, stopped at the time limit after 30 minutes. The curve lies far above the linear reference line"></p>

## Core idea: task decomposition

When we studied these kernels, we found that no matter how complex a megakernel's low-level implementation is, its high-level structure of computation and data dependences is usually much clearer. **A megakernel can be seen as a set of cooperating tasks, each computing one part, where every interaction between tasks is a synchronized data transfer.** In MegaMoE, for example, the routing task passes its grouping to the expert GEMMs, and the GEMMs, once done, pass their intermediate results to the activation and the combine. Once this task decomposition is written down explicitly, each task and each data transfer can be checked on its own, which resolves exactly the two difficulties above:

- **Support for diverse forms of synchronization.** After decomposition, however differently they are written, the synchronizations between tasks all do the same thing: complete a data transfer. So, on the one hand, each form of synchronization can be expressed by a contract, as the mbarrier, the asynchronous write across CTAs and the global counter above all are, and a new form is supported by adding a contract; on the other hand, the check is built on data transfers and makes no assumption about the synchronization structure of the whole kernel.
- **Checking cost that grows linearly.** Once every data transfer is checked, only the order of accesses inside each task remains to be analyzed, so a global check that grows superlinearly with the whole kernel becomes local checks that grow linearly with the number of tasks and data transfers.

<p class="fig-wide"><img src="/img/megaverify/insight.svg" width="900" alt="Left: without the decomposition, the checker sees only accesses and synchronization instructions, and must order every pair of conflicting accesses across warps and CTAs. Right: with the decomposition, accesses belong to tasks, tasks are connected by synchronized data transfers, and the checker checks each task and each data transfer on its own"></p>

The idea is simple, but putting it into practice is not. Once written as low-level CUDA or PTX, this structure is buried in flat loops, branches and raw synchronization instructions: the code says only "who waits for whom", not "which data the wait is for", and static program analysis can hardly recover it. Recovering this structure from what the code means, however, is exactly what agents are good at. An agent can read the code and directly propose the division into tasks and data transfers. An agent's output carries no guarantee of correctness, but checking a given structure is far easier than deriving it from scratch. So the work splits naturally: the agent writes the decomposition, and MegaVerify takes none of its statements on trust and checks each one; a wrong decomposition only makes the check fail, and never buys a false guarantee.

Following this idea, we built MegaVerify, a compositional checker for GPU kernels based on task decomposition. The agent writes down the kernel's structure with three lightweight constructs, *tasks*, *inter-task links* and a reusable *link contract library*, without changing the existing computation code. MegaVerify checks each task and each link separately, then composes the results into a whole-kernel guarantee: under two execution assumptions, in whatever order the kernel executes on this input, no data race or deadlock occurs, and the results match the tasks' reference functions. After checking, these constructs lower to native synchronization instructions, so no checking code is left in the deployed kernel.

<p class="fig-wide"><img src="/img/megaverify/workflow.svg" width="900" alt="The MegaVerify workflow: an agent decomposes a megakernel into tasks and inter-task links, each link using a contract from the library; MegaVerify checks each task and each link on a CPU simulator and obtains a whole-kernel guarantee; the link contract library then lowers it to a deployable kernel"></p>

## How to decompose a kernel

Take a two-stage reduction as an example (left of the figure below). In the first stage, each CTA computes a partial sum, writes it to `B[i, j]`, and atomically increments a global counter `cnt[i]`; in the second stage, a CTA polls `cnt[i]` until it reaches 4, then adds up the four partial sums into `C[i]`. The original code has only an atomic add and a polling loop; nowhere does it say that what is handed over is `B[i, :]`.

<p class="fig-wide"><a href="/img/megaverify/decompose.svg"><img src="/img/megaverify/decompose.svg" width="960" alt="Left: the original two-stage reduction kernel, with the counter's increment and poll outlined. Middle: the decomposed kernel, where the two stages are wrapped in the tasks partial_sum and final_sum, and the counter's increment and poll become a give and a take on the link done[i]. Top right: the instructions the Counter contract of the link contract library lowers give and take to. Bottom right: for each row block i, the four runs of partial_sum pass their partial sums to final_sum(i) through done[i]"></a></p>

Decomposition writes this meaning back into the code (middle of the figure) with three constructs, each solving one problem:

- **Tasks: so that each piece of computation can be checked on its own.** A task's boundaries go on the existing synchronization and nothing inside it interacts with other tasks, so each of its runs can be checked on its own; a task also states the result it should compute (its reference function), so a numerical error is traced to the task that produced it.
- **Inter-task links: stating which data is handed over.** The original synchronization says only "who waits for whom". A link has the producer `give` where it signals and the consumer `take` where it waits, and what is handed over is the permission to access the data: a piece of data has either one writer or several readers, and a writer that wants to write again must wait until every reader has returned its read permission.
- **Link contracts: letting the checker support every form of synchronization.** Each form of synchronization is expressed by a contract, which states under which conditions it guarantees that a give comes before the take it pairs with, and which instructions the two lower to; the checker only checks that each use meets the conditions.

## How to check a decomposed kernel

For each test input, MegaVerify executes the decomposed kernel once on a CPU, instruction by instruction, and records every memory access and synchronization. The check must confirm three things: no data race, no deadlock, and results that match the tasks' reference functions. Because the kernel is already split into tasks, the check divides into two independent halves.

**Intra-task checking.** Each run of a task is checked on its own:

- It accesses only data it has permission for. Every access comes after the take that obtains the permission and before the give that hands it over.
- No data race inside. Two accesses from different threads to the same data, at least one of them a write, are ordered by the task's own synchronization.
- Correct results. The values a give hands over equal the reference function's result within tolerance.

<p class="fig-wide"><img src="/img/megaverify/checks-intra.svg" width="960" alt="The three aspects of intra-task checking. Memory access: a write while Write(B) is held passes, a write after the give is reported. Internal race: no synchronization between thread t0's write and t1's read, reported. Values: the task gives 2, 4, 7, the reference function gives 2, 4, 6, reported"></p>

**Inter-task checking.** A task accesses data only while it holds a permission, so tasks can interact only through links. For each link, the check confirms:

- Permissions are only handed over, never created. Once a write permission is split among several readers, the data can be written again only after every reader returns its share.
- Each take's wait is ended by the gives it pairs with. Not, say, by a signal left by the previous round on a reused buffer; a take whose wait never ends is a deadlock.
- Each contract is used within its conditions, such as the arrival count, the participating threads and the scope.

<p class="fig-wide"><img src="/img/megaverify/checks-inter.svg" width="960" alt="The three aspects of inter-task checking. Conservation: a writer gives read permission to two readers and takes write permission before reader2 has returned its share, reported. Pairing: a reader's wait is ended by the previous round's give, reported. Contract: a Counter counts to 3, but a round has 4 gives, reported"></p>

**How can a single execution on a CPU cover every schedule on the GPU?** First, within this execution, MegaVerify ignores the order in which the threads happened to run and looks only at the order fixed by program order and synchronization (implemented with vector clocks; see the folded block below), so whether there is a race does not depend on this execution's schedule. Second, the two halves together cover every conflict: a pair of conflicting accesses either lies within one run of a task, covered by intra-task checking, or belongs to two runs, which can hand data over only through links, covered by inter-task checking. Under two assumptions that megakernels usually meet (atomic operations outside the contract library only accumulate results or schedule tasks; all CTAs are resident on the GPU at the same time), once both halves pass, no schedule on this input has a data race or a deadlock.

<details class="technical-details" markdown="1">
<summary>How vector clocks are updated</summary>

Each thread `t` keeps a vector clock `C_t`, where `C_t[u]` is the number of events of thread `u` that happen before the current event of `t`. Every event `t` executes increments `C_t[t]`; at an acquire (a successful mbarrier wait, for example), `C_t` takes the entrywise maximum with the clock of the matching release. The `e`-th event of `u` then happens before the current event of `t` if and only if `C_t[u] >= e`.

For each held byte, MegaVerify records the earlier reads and writes with their thread `u` and event index `e`. A new access by `t` that conflicts with an earlier one is a race if `C_t[u] < e`.

<p class="fig-wide"><img src="/img/megaverify/vector-clock.svg" width="560" alt="Vector clocks of three threads in one task run: t1 receives the clock of t0 through the barrier, so its read comes after t0's write; t2 does not, so its read races with the write"></p>

The decomposition keeps this cost bounded: a vector clock only needs to cover the threads of one run of a task, not those of the whole kernel, and the access history of a piece of data can be dropped once the task gives it away.

</details>

## Results

We evaluate MegaVerify on 97 kernels, all written and decomposed in TIRx by agents: 82 transcribed from FlashInfer, cuDNN Frontend, DeepGEMM, FlashMLA, FlashAttention, MiniMax Sparse Attention and DeepEP, and 15 written from scratch. Besides megakernels such as MoE and sparse-attention decode, the corpus covers common kernels for attention, linear attention, GEMM, normalization and quantization, with synchronization ranging from mbarrier pipelines within a CTA to grid-wide counters and Lamport records polled across GPUs. Each kernel comes with several check configurations, 1,114 in all. Checks run on a 16-core CPU; GPU measurements use B200.

### Bugs found

On the original code of the 97 kernels, MegaVerify found 52 distinct bugs in 51 of them (bugs with the same root cause in the same source family count once). After the repairs, every kernel passes the check on all of its check configurations.

<p class="fig-wide"><img src="/img/megaverify/bugs-by-kind.svg" width="711" alt="The 52 bugs by kind: asynchronous operation not waited for 20, missing proxy fence 11, mbarrier phase mismatch 7, missing synchronization between threads 7, memory released while in use 6, out-of-bounds read 1"></p>

The largest class is an asynchronous operation not waited for (20): a `tcgen05.ld`, a tensor-core instruction or a bulk copy may still be running on a piece of memory when that memory is reused, handed to another thread or freed, for example Tensor Memory handed back without `tcgen05.wait::ld`. Next come a missing proxy fence when generic accesses and TMA or `tcgen05` access the same memory (11), missing synchronization between threads (7), an mbarrier wait that can land on the wrong phase or never complete (7), and memory released while in use, for example Tensor Memory freed before the peer CTA is done with it (6); one more bug is an out-of-bounds read.

Both cases below come from a sparse-attention decode megakernel, which in one launch first computes the partial attention of each split and then merges the splits across CTAs.

**Case 1: a reader that never says it is done.** A prep warp writes the metadata of each work item into one of two slots, and both the softmax warps and the MMA warp read it. The slot's barrier `free` counts only the 256 softmax threads, not the MMA warp; once the prep warp runs two work items ahead of the MMA warp, it overwrites a slot while the MMA warp is still reading it.

<div class="language-python highlighter-rouge"><div class="highlight"><pre class="highlight"><code><span class="c1"># Work item t uses slot s = t % 2</span>
<span class="n">free</span><span class="o">.</span><span class="n">init</span><span class="p">(</span><span class="n">count</span><span class="o">=</span><span class="mi">256</span><span class="p">)</span>      <span class="c1"># = the softmax threads</span>

<span class="c1"># Prep warp, for each work item t</span>
<span class="n">free</span><span class="o">.</span><span class="n">wait</span><span class="p">(</span><span class="n">s</span><span class="p">)</span>              <span class="c1"># wait until slot s is free</span>
<span class="mv-bad">meta[s] = ...             # write the metadata</span>
<span class="n">ready</span><span class="o">.</span><span class="n">arrive</span><span class="p">(</span><span class="n">s</span><span class="p">)</span>

<span class="c1"># Softmax warps (256 threads), for each work item t</span>
<span class="n">ready</span><span class="o">.</span><span class="n">wait</span><span class="p">(</span><span class="n">s</span><span class="p">);</span> <span class="n">use</span><span class="p">(</span><span class="n">meta</span><span class="p">[</span><span class="n">s</span><span class="p">])</span>
<span class="n">free</span><span class="o">.</span><span class="n">arrive</span><span class="p">(</span><span class="n">s</span><span class="p">)</span>            <span class="c1"># done reading</span>

<span class="c1"># MMA warp, for each work item t</span>
<span class="n">ready</span><span class="o">.</span><span class="n">wait</span><span class="p">(</span><span class="n">s</span><span class="p">)</span>
<span class="mv-bad">n = meta[s].n_blocks      # read the metadata</span>
                          <span class="c1"># never arrives on free</span>

<span class="c1"># Error: the prep warp's write of the slot for work item t+2</span>
<span class="c1">#   is unordered with the MMA warp's read of it for work item t</span>
</code></pre></div></div>

<p class="code-note">In red: the two conflicting accesses MegaVerify reports.</p>

MegaVerify catches it because a link transfers permissions, not just signals: to write the slot again, the prep task must take back exclusive write permission, so every reader's read permission has to come back through `free`. The MMA task never returns its permission, so MegaVerify reports that the two accesses above are unordered. The fix raises the count of `free` to 256 + 32 and has each of the MMA warp's 32 threads arrive once it is done reading.

**Case 2: one thread clears the flag for every thread.** The attention of each work item is computed half by each of two CTAs. Once split 0 has written its partial result, its thread 0 sets a global flag; all 128 threads of split 1 poll the flag, and thread 0 clears it as soon as it has merged its own share. If a warp of the same warpgroup has not started polling by then, it never sees the flag and waits forever.

<div class="language-python highlighter-rouge"><div class="highlight"><pre class="highlight"><code><span class="c1"># Split 0 (one warpgroup of CTA a), for each work item</span>
<span class="n">store</span><span class="p">(</span><span class="n">partial_m</span><span class="p">,</span> <span class="n">partial_l</span><span class="p">,</span> <span class="n">partial_O</span><span class="p">)</span>
<span class="n">bar</span><span class="o">.</span><span class="n">sync</span><span class="p">(</span><span class="n">wg</span><span class="p">)</span>                     <span class="c1"># all 128 threads have stored</span>
<span class="k">if</span> <span class="n">tid</span> <span class="o">==</span> <span class="mi">0</span><span class="p">:</span>
    <span class="n">flag</span><span class="o">.</span><span class="n">store</span><span class="p">(</span><span class="mi">1</span><span class="p">,</span> <span class="n">release</span><span class="p">)</span>       <span class="c1"># partial result ready</span>

<span class="c1"># Split 1 (one warpgroup of CTA b), for each work item</span>
<span class="mv-bad">while flag.load(acquire) == 0:   # all 128 threads poll</span>
    <span class="k">pass</span>
<span class="n">merge</span><span class="p">(</span><span class="n">load</span><span class="p">(</span><span class="n">partial_m</span><span class="p">,</span> <span class="n">partial_l</span><span class="p">,</span> <span class="n">partial_O</span><span class="p">))</span>
<span class="k">if</span> <span class="n">tid</span> <span class="o">==</span> <span class="mi">0</span><span class="p">:</span>
<span class="mv-bad">    flag.store(0)                # clear, without waiting for the other 127</span>

<span class="c1"># Error: a thread that starts polling after the clear</span>
<span class="c1">#   never sees the flag and waits forever (deadlock)</span>
</code></pre></div></div>

<p class="code-note">In red: the poll and the clear MegaVerify reports.</p>

In the decomposition, the flag is a Counter link, and every thread's poll is a take. The Counter contract requires the clear to happen after every take of the round; thread 0's clear is unordered with the other threads' takes, so MegaVerify reports this violation. The fix has only thread 0 poll, joins the whole warpgroup at a barrier before the partial result is read, and moves the clear after the join.

Both bugs appear only under particular schedules, which tests rarely hit; MegaVerify finds each of them by checking a single link, in a configuration the tests already cover.

### Checker performance

**Check time at real sizes.** We first run MegaVerify on representative kernels at their actual benchmark sizes. Most of them are checked in seconds to a few minutes. This holds even for complex megakernels such as MegaMoE, which runs on all 148 SMs and uses counters to coordinate fine-grained token exchanges between CTAs through global memory. MegaVerify checks MegaMoE at 4,096 tokens in 8 minutes.

| Kernel | Size | Check time |
|---|---|---:|
| BSA forward + combine | 8 heads, 2048 queries | 6.5 s |
| Mamba SSU (MTP) | batch 64, 64 heads, 128 states | 21.3 s |
| MSA forward + combine | 16 query heads, ring of 16 | 19.8 s |
| Gather grouped GEMM | 4 groups, 512 × 4096 × 7168 | 67.9 s |
| GDN decode (BF16) | batch 512, 8 tokens | 109.6 s |
| Gather grouped GEMM | 4 groups, 1024 × 4096 × 7168 | 131.9 s |
| GDN decode (FP32) | batch 128, 8 tokens | 227.5 s |
| MegaMoE | 148 SMs, 4096 tokens, 384 experts | 475.2 s |

**With and without the decomposition.** To see what the decomposition contributes to these times, we check the same launch twice: once decomposed, with MegaVerify, and once as the original kernel, with the Racecheck of TIRx Harness on the same simulator. Without the decomposition, the checker must order every pair of conflicting accesses in the launch from synchronization alone.

The figure below makes this comparison on two megakernels as the number of tokens grows. With few tokens the two checks take similar time; with more, they pull apart. Without the decomposition, the FP8 MoE megakernel already needs almost 30 minutes at 16 tokens, and MegaMoE at DeepSeek-V3 scale passes 20 minutes at 4096 tokens. With the decomposition, MegaVerify compares accesses only within each task and tracks only the permissions links transfer between tasks, so on these two kernels it stays within 2 minutes and 8 minutes respectively.

<p class="fig-wide"><img src="/img/megaverify/moe-scaling.svg" width="900" alt="Check time of two MoE megakernels as the number of tokens grows, with the decomposition (MegaVerify) and without it (Racecheck on the original kernel), and of the simulation alone. Left: the FP8 MoE megakernel (148 CTAs); MegaVerify takes 33 to 93 seconds from 1 to 2048 tokens; without the decomposition the check takes 18 seconds at 1 token, almost 29 minutes at 16 tokens, and more than 30 minutes at 32 tokens. Right: MegaMoE (148 CTAs, 384 experts); MegaVerify takes 8 minutes at 4096 tokens, the check without the decomposition more than 20 minutes. A triangle marks a run stopped at its time limit"></p>

Further, other representative kernels whose warps, CTAs or stages hand data to each other, such as sparse attention, MLA decode and FlashAttention-4, are also checked 2 to 21 times faster with the decomposition.

**Scalability.** More generally, check time grows about linearly with the work of the kernel, not rapidly with its size. We enlarge representative kernels step by step (more work items, longer sequences, more heads), and their check time stays close to linear in the instructions they execute:

<p class="fig-wide"><img src="/img/megaverify/checker-growth.svg" width="600" alt="Check time of representative kernels as they grow step by step, against the instructions they execute, both relative to the smallest size; the curves stay close to the dashed linear line"></p>

### Performance of the lowered kernels

MegaVerify checks the kernel that runs, so lowering a decomposition to a kernel must not cost performance. The lowered kernel keeps each task's code and the loop that assigns work, and replaces only the hand-written synchronization: each link is lowered through a contract of the library. On B200, we compare the lowered kernels with the originals over 2,227 configurations of 92 kernels.

The lowered kernels run as fast as the originals. 83% of the configurations are within 1% of the original and 96% within 3%, and the few larger differences go both ways. Synchronization generated from link contracts is as efficient as the hand-written synchronization it replaces. So the kernel MegaVerify checked can be deployed as is.

<p class="fig-wide"><img src="/img/megaverify/gpu-overhead.svg" width="600" alt="Cumulative distribution of the latency change of the lowered kernel relative to the original over 2,227 configurations of 92 kernels on B200"></p>


## Getting started

MegaVerify is part of TIRx Harness (`tirx_harness.megaverify`). To try it, start with the [GitHub repository](https://github.com/mlc-ai/TIRx-harness), which covers installation. The [MegaVerify section](https://github.com/mlc-ai/TIRx-harness/blob/main/docs/components/tools.md#megaverify) of its documentation explains how to decompose and check your own kernel, and [`tools/examples/megaverify`](https://github.com/mlc-ai/TIRx-harness/tree/main/tools/examples/megaverify) holds the 97 example kernels of this post.

## Acknowledgments

We thank the NVIDIA CAKE team and the Kernel Design Agent (KDA) team for helpful discussions and feedback on this post.
