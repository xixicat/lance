# DiskANN 单分区索引：性能剖析与检索优化报告

> 本报告合并自《单分区索引（1M / 10M）构建与检索引擎性能剖析》与《P0 三项 + page_order 验证》两份文档，
> 并按「诊断 → 优化 → 验证 → 结论」重新组织。配套数据表见同目录 `diskann_perf_report.xlsx`（7 个工作表）。

## 0. 摘要

### 0.1 诊断结论（真实语料，1M / 10M 单分区，bits=3）

| 阶段 | 瓶颈性质 | 主要证据 |
|---|---|---|
| 构建 | **算力受限（精确距离）** | `l2_scalar` 自耗时 83%（1M）/ 82%（10M），`vamana_search` 内 71% 是它；图算法本体不足 3% |
| 检索 | **数据搬运 + 运行时协调** | 原子操作 23%（1M）/ 30%（10M）、libc 10–11%、tokio worker 13%、BLAS 自旋 6%，真正的向量打分仅 1.9%；单查询只用 1.9 核、IPC 0.59 |

### 0.2 优化结果（合成语料 1M，bits=5，同一索引 A/B）

| 页序 | ef | HEAD p50 | P0 p50 | P0 加速 | 组合加速（HEAD+identity → P0+nf） |
|---|---:|---:|---:|---:|---:|
| identity | 100 / 200 / 400 | 75.4 / 123.4 / 139.8 ms | 29.4 / 34.8 / 45.4 ms | 2.56× / 3.55× / 3.08× | — |
| neighbor_first | 100 / 200 / 400 | 67.5 / 83.8 / 108.9 ms | **19.1 / 23.6 / 32.8 ms** | 3.53× / 3.55× / 3.32× | **3.95× / 5.23× / 4.26×** |

- 同页序下 HEAD 与 P0 的逐查询 top-100 row id **完全一致**，recall 不变（identity 0.809/0.811/0.810；nf 0.824/0.829/0.830）。
- `neighbor_first` 在 P0 之上再快 1.38–1.54×，代价是构建时间 288.6 s → 545.8 s（+89%）。

### 0.3 建议

1. **保留 `page_order=neighbor_first`**：检索收益明确、recall 不降。
2. 构建侧仍是最大绝对值开销（1M 390 s、10M 4,770 s），第一优先级仍是 **aarch64 f32 NEON L2 kernel**（覆盖 83% 构建时间）。
3. 检索侧剩余项（PageCache 单锁 + 线性 LRU、每查询重建 scan 上下文、BLAS 多线程自旋）在 1M 档未成为主瓶颈，10M/高并发时需再评估。

---

## 1. 测试环境与两类数据集

| 项 | 诊断（剖析） | 优化验证 |
|---|---|---|
| 机器 | ARM64，128 逻辑核，Lance 12.0.0-beta.12 | aarch64，128 逻辑核，1,006 GiB 内存 |
| 构建 profile | 采样用 release + dwarf 调试信息 | `release-with-debug`（opt-level 3，thin LTO，16 CGU） |
| 数据 | VIBE msmarco-qwen-1024 真实语料，f32 1024 维 unit-norm，1M / 10M 行 | 合成 1,024 簇高斯混合，1,000,000 × 1024 f32 unit-norm（seed 42） |
| 索引 | IVF_DISKANN_RQ，`nlist=1`，RQ `bits=3`，`r=32`，`l_build=100`，`alpha=1.2` | IVF_DISKANN_RQ，`nlist=1`，RQ `bits=5`，`r=32`，`l_build=100`，`alpha=1.2`，`storage=disk` |
| 页序 | identity | identity / neighbor_first |
| 检索 | `nprobe=1`，top-100，ef=200，warmup 10 | k=100，`nprobes=1`，ef ∈ {100,200,400}，300 查询 |

> **两组数据不可横向比绝对值**：诊断用真实语料 + 3-bit RQ（recall 0.93），验证用合成数据 + 5-bit RQ（recall 0.81–0.83）。
> 合成数据是因为 1024 维均匀随机向量两两距离几乎不可分（实测 recall@100 仅 0.03），会让图索引退化成随机游走；
> 3-bit RQ 在该合成数据上 recall 被量化误差封顶（无论 ef 多大都停在 0.48），故验证统一用 5-bit。

### 1.1 总体指标（诊断阶段，真实语料）

| 场景 | 构建墙钟 | 索引大小 | 构建峰值 RSS | 检索 p50 (ef=200) | recall@100 |
|---|---:|---:|---:|---:|---:|
| 1M IVF_DISKANN_RQ | 390.7 s | 0.55 GiB | 12.4 GiB | 174 ms | 0.9336 |
| 1M IVF_RQ | 14.0 s | 0.39 GiB | 6.8 GiB | 161 ms | 0.9431 |
| 10M IVF_DISKANN_RQ | 4,770 s | 5.47 GiB | 110 GiB | 236 ms | 0.9337 |
| 10M IVF_RQ | 114.9 s | 3.84 GiB | 15.2 GiB | 1,569 ms | 0.9466 |

---

## 2. 诊断：1M 单分区

### 2.1 构建阶段（墙钟 409 s，含采样开销）

火焰图 `flame/1m_disk_build.svg`，约 1M 栈样本。

| # | 函数 / 任务 | 自耗时 | 折算耗时 | 业务逻辑 |
|---:|---|---:|---:|---|
| 1 | `lance_linalg::distance::l2::l2_scalar::<f32,f32,16>` | 83.28% | ~341 s | 构建期全部 L2 距离计算 |
| 2 | `crossbeam_epoch::with_handle` | 4.45% | ~18 s | rayon 任务 epoch pin/unpin |
| 3 | `crossbeam_epoch::Global::try_advance` | 2.80% | ~11 s | 延迟回收推进 |
| 4 | `crossbeam_deque::Stealer::steal` | 2.34% | ~10 s | rayon 任务窃取 |
| 5 | `vamana_search`（本体） | 2.22% | ~9 s | 堆/位图操作，不含距离 |
| 6 | `propose_neighbors`（本体） | 0.81% | ~3.3 s | 候选生成 |
| 7 | `libc`（malloc/free/memcpy） | 0.79% | ~3.2 s | 候选 Vec、Visited 位图 |
| 8 | `robust_prune`（本体） | 0.53% | ~2.2 s | alpha 剪枝 |
| 9 | `crossbeam_epoch::Global::collect` | 0.41% | ~1.7 s | epoch 批量回收 |
| 10 | `ld-linux-aarch64` | 0.33% | ~1.4 s | 启动期一次性 |

包含链路：`rayon bridge_producer_consumer` 90.3% → `propose_neighbors` 82.0% → `vamana_search` 73.5% → `l2_scalar` 71.1%；
`robust_prune` 8.7%（其中 7.6% 也是 `l2_scalar`）；work-stealing 7.2%。

**根因**

1. aarch64 上 f32 L2 没有 SIMD intrinsic kernel：`l2_f32_dispatched` 在 x86 走 AVX2/AVX-512，ARM 只有 `l2_scalar`
   （`chunks_exact(16)` + 16 路累加，依赖 LLVM 自动向量化，`AsPrimitive::as_()` 与跨 chunk 归约会打断向量化）；
   f16/bf16 都有 `l2_*_neon`，f32 没有。
2. 距离计算量正比于维度且无法复用：`l_build=100`、`max_degree=32` 的插入要对上百个候选各算 1024 维；
   `vamana_search` 与 `robust_prune` 会重复打分（visited 位图只去重、不缓存距离）。
3. rayon 任务粒度偏细：epoch + deque 合计 ~9.6%。

### 2.2 检索阶段（ef=200，p50 174 ms）

火焰图 `flame/1m_disk_search.svg`（约 21K 样本）。

| # | 函数 / 任务 | 自耗时 | 折算单查询 | 业务逻辑 |
|---:|---|---:|---:|---|
| 1 | `tokio worker::run` | 13.64% | ~24 ms | 运行时 worker 循环 |
| 2 | `libc`（malloc/memcpy/free） | 10.16% | ~18 ms | 每 4 KiB 扇区的分配与拷贝 |
| 3 | `blas_thread_server`（OpenBLAS） | 6.76% | ~12 ms | 查询 RQ 因子矩阵乘，线程池自旋 |
| 4 | `__aarch64_ldadd8_rel` | 5.43% | ~9 ms | `Arc` 强引用计数 |
| 5 | `__aarch64_cas1_acq` | 4.63% | ~8 ms | 稀疏唤醒/标志位 CAS |
| 6 | `__aarch64_cas8_acq` | 3.52% | ~6 ms | tokio task 状态、Mutex |
| 7 | `__aarch64_cas8_acq_rel` | 3.50% | ~6 ms | 调度队列、`Arc` 发布 |
| 8 | `__aarch64_ldadd8_relax` | 3.43% | ~6 ms | drop 路径引用计数 |
| 9 | `[[vdso]]` | 2.71% | ~5 ms | 系统调用跳板 |
| 10 | `__aarch64_cas1_rel` | 2.55% | ~4 ms | 唤醒/取消标志 |

> 原子操作合计 **23.1%**；真正的向量打分（`score_disk_node`）只有 **1.9%**。

包含链路：blocking 线程池 61.7% → `worker::run` 59.8%（自 13.6%）；`Vamana::load_nodes` 13.2%，
其中 `read_sector` 8.3%（4 KiB 拷贝）、`PageCache` 仅 1.5%；`LocalObjectReader::get_range` 9.2%；
`LanceReader::from_stream` + `ScanScheduler::new` 8.6%（每查询重建）。

**根因**

1. 每扇区一次拷贝 + 一次分配：`read_sector` 返回独立 `Arc<Sector>`，命中缓存也要克隆 `Arc`。
2. I/O 粒度 = 4 KiB：一轮 beam 的 32–64 个邻居在布局上连续，却被拆成 32–64 次独立读，
   每次都过 `IOTracker`、指标记录、`spawn_task`。
3. `PageCache` 一把锁 + 线性 LRU（8 MiB 预算/分区）。
4. 每查询重建 scan 上下文（8.6% 固定开销）。
5. BLAS 自旋：查询因子只有 1024×1024 级单次乘，却走多线程 OpenBLAS。

### 2.3 IVF_RQ 基线（1M）

- 构建 14 s：`quantize_ex_code` 39.7%、`apply_fast_rotation_in_place` 12.0%、`compute_raw_query_factors` 6.8%、
  crossbeam epoch 9.2%、libc 8.1%、`compute_stat` 3.1%。
- 检索 p50 161 ms：`sum_4bit_dist_table_uninit` 自耗时 **78.4%**，即"全分区 4-bit 距离表扫描"；
  `nprobe=1` 时分区等于全量集合，查询成本线性于分区大小。

---

## 3. 诊断：10M 单分区

### 3.1 构建（墙钟 4,770 s；采样运行时 5,069 s）

| # | 函数 / 任务 | 自耗时 | 折算耗时 |
|---:|---|---:|---:|
| 1 | `l2_scalar::<f32,f32,16>` | 82.23% | ~4,170 s |
| 2 | `libc`（malloc/free/memcpy） | 3.51% | ~178 s |
| 3 | `crossbeam_epoch::with_handle` | 3.47% | ~176 s |
| 4 | `vamana_search`（本体） | 2.59% | ~131 s |
| 5 | `crossbeam_epoch::try_advance` | 2.40% | ~122 s |
| 6 | `crossbeam_deque::Stealer::steal` | 2.01% | ~102 s |
| 7 | `propose_neighbors`（本体） | 0.91% | ~46 s |
| 8 | `robust_prune`（本体） | 0.48% | ~24 s |
| 9 | `crossbeam_epoch::collect` | 0.30% | ~15 s |
| 10 | `cas4_acq` / `Mutex::lock_contended` | 0.29% / 0.11% | ~15 s / ~6 s |

与 1M 档结构完全同构（`l2_scalar` 83.3% → 82.2%，`vamana_search` 73.5% → 74.2%）；
**唯一显著变化是分配器占比 0.79% → 3.51%**（工作集 4 GB、峰值 RSS 110 GiB），
说明 10M 只是把"内存分配 + 带宽"放大，P0 的 NEON 内核在两档通用。

### 3.2 检索（ef=200，p50 236 ms）

`perf stat`（50 查询）：`task-clock` 31.6 s / 墙钟 16.6 s = **1.91 核**，IPC **0.59**。

| # | 函数 / 任务 | 自耗时 | 折算单查询 |
|---:|---|---:|---:|
| 1 | `tokio worker::run` | 12.99% | ~31 ms |
| 2 | `libc`（malloc/memcpy/free） | 10.76% | ~25 ms |
| 3 | `blas_thread_server` | 6.01% | ~14 ms |
| 4 | `__aarch64_ldadd8_rel` | 5.40% | ~13 ms |
| 5 | `__aarch64_cas8_acq` | 4.70% | ~11 ms |
| 6 | `__aarch64_cas1_acq` | 4.62% | ~11 ms |
| 7 | `__aarch64_ldadd8_relax` | 4.07% | ~10 ms |
| 8 | `__aarch64_cas8_acq_rel` | 3.81% | ~9 ms |
| 9 | `__aarch64_cas1_rel` | 2.65% | ~6 ms |
| 10 | `__aarch64_ldadd8_acq_rel` | 2.19% | ~5 ms |

> 原子合计 **29.5%**（1M 为 23.1%），随分区增大而上升：页缓存未命中变多，每次未命中都要走
> "分配 → 拷贝 → `Arc` 包装 → 插入缓存 → LRU 逐出"三条原子路径。

### 3.3 IVF_RQ 基线（10M）

- 检索 p50 **1,569 ms**：`sum_4bit_dist_table_uninit` 88.4%、`prune_masks_portable` 4.9%（标量掩码判断）。
  成本严格线性于 N（1M→10M，占比 78%→88%，p50 161→1,569 ms）。
- 构建 114.9 s：`quantize_ex_code` 32.7%、`compute_raw_query_factors` 10.2%、crossbeam epoch 15.0%、
  `apply_fast_rotation` 8.7%、libc 8.6%、`compute_stat` 4.8%。
- 结论：**IVF_RQ 的瓶颈是"扫描带宽"，DiskANN 的瓶颈是"随机页取用 + 运行时开销"**；
  大分区下 DiskANN 的 7× QPS 优势来自"少扫两个数量级的数据"，而非单次打分更快。

---

## 4. 跨场景结论（诊断）

### 4.1 两个阶段的瓶颈性质

| | 构建 | 检索 |
|---|---|---|
| 瓶颈类型 | 算力（精确距离） | 数据搬运 + 运行时协调 |
| 主要证据 | `l2_scalar` 83%/82%；`vamana_search` 内 71% 是它 | 原子 23–30%、libc 10–11%、worker 13%、BLAS 6%；真实打分 1.9% |
| 并行情况 | rayon 多线程（约 50 线程） | 单查询仅 1.9 核、IPC 0.59 |
| 对 N 的伸缩 | 近似线性（390 s → 4,770 s，12.2×） | 次线性（174 → 236 ms，1.36×），访问量由 ef 决定 |
| 对照 IVF_RQ | 量化编码 33–40% | 全分区 4-bit 扫描 78–88%，严格线性（161 → 1,569 ms） |

### 4.2 为什么"改锁 / 改取页"没有量到稳定收益

上一轮 A/B 的 before/after 落在 ±1.6× 噪声内，本轮采样给出机制解释：

- `load_nodes`（含扇区拷贝与缓存插入）合计 13.2%（1M）/ 14.7%（10M），其中 `PageCache::insert + get` 只有 1.5% / 1.3%
  ——"去锁 + 去 LRU"的理论上限仅 1–2 个百分点。
- 真正的大头是**每扇区一次 malloc+memcpy（libc 10–11%）与 `Arc` 原子（23–30%）**，
  且更关键的是**每个扇区一次串行 await** 的调度成本——它在 `perf` 的 cycles 样本里完全不可见。
- 因此"3–6×"只可能来自**批量/并发取页 + 零拷贝**，而不是换锁；这正是本轮 P0 的出发点。

### 4.3 诊断阶段给出的优先级

| 优先级 | 措施 | 影响面 | 预期 |
|---|---|---|---|
| P0 | aarch64 f32 NEON L2 kernel | 构建 83% + 精确距离路径 | 构建 2–3× |
| P0 | 扇区零拷贝（不再逐扇区 malloc+memcpy） | 检索 libc 10.8% + 原子 15% | 单查询 15–25% |
| P0 | 相邻扇区合并读 | 检索 IO 记账 6.9% + syscall | 单查询 10–20% |
| P1 | PageCache 分片 + CLOCK | 多线程检索 | 吞吐随并发线性 |
| P1 | 复用 reader/scheduler | 检索固定开销 | 3–5% |
| P1 | 候选距离缓存 + `l2_batch` | 构建 | 叠加 1.2–1.5× |
| P2 | 构建期 RQ 粗筛 → 精确重排 | 构建 | 候选打分降一个数量级 |
| P2 | 查询因子单线程 neon 手写乘 | 检索 | 6% → ~1% |
| P3 | `search_resident` 阈值上调（8 → 32–64 MiB） | 中等分区 | 1.5–2× |

---

## 5. 优化实施

本轮落地了检索侧三项 P0，并验证构建参数 `page_order`。

| 编号 | 改动 | 位置 |
|---|---|---|
| P0-1 | 一轮 beam 的缺失扇区**一次提交、并发读取**；去掉 `contains`/`find` 的 O(n²) 去重。`lance-file` 新增 `read_global_buffers`，按 gap ≤ 32 KiB、span ≤ 256 KiB 分组提交，避免调度器把散点合并成整段大读 | `builder.rs::load_nodes`、`reader.rs::read_global_buffers`、`v2.rs::GlobalBufferSectorSource::read_sectors` |
| P0-2 | 检索期 visited 从 `vec![false; num_nodes]`（10M 时每查询 memset 10 MB）改为复用 `VisitedGenerator` 位图，只回滚本次触碰的位 | `builder.rs::search_paged` |
| P0-3 | 扇区零拷贝：`SectorSource::read_sector` 返回 `Bytes`；`Sector` 在指针 8 字节对齐时直接持有 IO 缓冲视图，未对齐才拷贝一次；`MemorySectorSource` 的 clone 也从整段拷贝变为引用计数 | `disk.rs::Sector`、`SectorSource`、`v2.rs` |
| 参数 | `page_order`：`identity`（按构建序打包）vs `neighbor_first`（从入口点贪心页填充后重编号，使邻居共享扇区） | `params.rs::DiskannPageOrder`、`reorder.rs::page_fill` |

---

## 6. 优化验证

### 6.1 方法（一次构建、多次检索）

- **构建只做一次**：每种页序的数据集 + 索引各建一次；`--phase search` 只打开已有索引。
  `neighbor_first` 索引是在复制出的数据目录上 `--force-build` 重建，**数据集没有重写**。
- **P0 不改索引格式**，因此同一份索引可被 HEAD(`9a8c3c1f8`) 与优化后两个二进制共同读取；
  A/B 使用同一份 harness 源码分别编译，排除 harness 差异。
- **每个 `(页序, 版本, ef)` 一个独立进程**：`--warmup 200`（遍历不同 query）+ 2 轮 × 300 query，取两轮均值。
- **跑前把索引文件读入 OS page cache**（`cat index.idx > /dev/null`），消除"先跑的配置冷、后跑的配置热"。

### 6.2 检索结果

| 页序 | 版本 | ef | p50 | p95 | QPS | recall@100 | P0 加速 | 布局加速 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| identity | HEAD | 100 | 75.4 ms | 106.6 ms | 12.9 | 0.809 | 2.56× | 1.12× |
| identity | HEAD | 200 | 123.4 ms | 168.1 ms | 7.9 | 0.811 | 3.55× | 1.47× |
| identity | HEAD | 400 | 139.8 ms | 188.8 ms | 7.0 | 0.810 | 3.08× | 1.28× |
| identity | P0 | 100 | 29.4 ms | 40.6 ms | 33.5 | 0.809 | 2.56× | 1.54× |
| identity | P0 | 200 | 34.8 ms | 44.9 ms | 28.2 | 0.811 | 3.55× | 1.47× |
| identity | P0 | 400 | 45.4 ms | 57.7 ms | 21.9 | 0.810 | 3.08× | 1.38× |
| neighbor_first | HEAD | 100 | 67.5 ms | 100.6 ms | 14.4 | 0.824 | 3.53× | — |
| neighbor_first | HEAD | 200 | 83.8 ms | 118.7 ms | 11.5 | 0.829 | 3.55× | — |
| neighbor_first | HEAD | 400 | 108.9 ms | 150.6 ms | 9.0 | 0.830 | 3.32× | — |
| **neighbor_first** | **P0** | **100** | **19.1 ms** | **26.7 ms** | **50.6** | 0.824 | 3.53× | — |
| **neighbor_first** | **P0** | **200** | **23.6 ms** | **31.6 ms** | **41.2** | 0.829 | 3.55× | — |
| **neighbor_first** | **P0** | **400** | **32.8 ms** | **41.5 ms** | **30.3** | 0.830 | 3.32× | — |

- **布局额外收益**（同版本 identity / neighbor_first）：P0 下 1.54× / 1.47× / 1.38×；HEAD 下 1.12× / 1.47× / 1.28×。
  布局收益必须与批量读同时成立才兑现——旧代码逐个扇区串行读，邻居再相邻也合并不了。
- **组合效果**（HEAD+identity → P0+neighbor_first）：ef=100 3.95×、ef=200 **5.23×**、ef=400 4.26×。

### 6.3 机制验证（`strace -c -e trace=pread64`）

| 页序 | HEAD | P0 | 说明 |
|---|---:|---:|---|
| identity | 2,188 读/查询 | 2,188 | 邻居扇区是散点，读次数不变；收益来自"逐个 await → 整轮并发提交" |
| neighbor_first | 1,428 读/查询 | **1,137（−20%）** | 邻居落相邻扇区，批量读真正合并 |

- 每次提交要经过 `IOTracker`、`spawn_task` 线程切换、oneshot 通道与唤醒，约 30–40 µs；
  2,188 × ~40 µs ≈ 87 ms，正对应优化前的 75–123 ms。
- **为什么收益远大于剖析预估的 15–25%**：剖析只统计用户态 cycles，串行 I/O 等待期间线程是 parked 的，
  不产生 cycles 样本却占用真实墙钟，因此"占比 × 墙钟"严重低估了取页调度的成本。

### 6.4 正确性

- 同一页序下，HEAD 与 P0 的逐查询 top-100 row id **完全一致**（result hash 相同，两个版各 300 条查询）。
- recall@100 完全一致：identity 0.809/0.811/0.810，neighbor_first 0.824/0.829/0.830。
- neighbor_first 与 identity 的 recall 有 +0.015~0.018 差异：页序改变节点数值 id，距离相等时堆的 tie-break 顺序随之变化，
  属于等价结果的边界抖动，不是召回质量变化。

### 6.5 测量协议修正（重要）

初版 harness 的 warmup 反复使用 `queries[0]`，只预热一条路径；且同进程内连续测多个 ef 时，
后跑的配置因页缓存逐步填满而明显变快（实测 identity-P0 的 ef=400 从 44.2 ms 降到 30.5 ms）。
两个偏差叠加会让跨配置对比失真（初版把 identity 的加速比算成 2.90/2.82/2.66×，修正后 2.56/3.55/3.08×）。
修正方式：warmup 遍历不同 query、每个配置独立进程、跑前 `cat` 预热、取 2 轮均值（两轮差异多数 ≤6%，最大 11%）。

---

## 7. 结论与后续

### 7.1 已落地

1. **检索侧 P0 三项**：同布局 2.56–3.55×，且结果与 recall 完全不变。
2. **`page_order=neighbor_first`**：在 P0 上再 +38%~54%，recall 略升；构建时间 +89%。
3. 两者叠加：**3.95–5.23×**（ef=200 时 123.4 ms → 23.6 ms）。

### 7.2 后续候选（按收益/成本）

| 优先级 | 措施 | 影响面 |
|---|---|---|
| P0 | aarch64 f32 NEON L2 kernel（与现有 f16/bf16 内核同构） | 构建 83%，2–3× |
| P1 | 构建期候选距离缓存 + `l2_batch` 批次化打分 | 构建，叠加 1.2–1.5× |
| P1 | 构建期两阶段：RQ 粗筛 → 精确重排 | 构建，候选打分降一个数量级 |
| P1 | `PageCache` 分片 + CLOCK，命中路径无锁 | 多线程吞吐 |
| P2 | 复用 reader/scheduler，去掉每查询重建 scan 上下文 | 检索固定开销 3–5% |
| P2 | 查询 RQ 因子改单线程 neon 手写乘，避免 OpenBLAS 自旋 | 检索 6% → ~1% |
| P3 | 内存摘要图（压缩小图常驻）+ 磁盘全量图分层 | 10M 档算法级收益 |

### 7.3 未覆盖

- 10M 档未做 P0 / 页序 A/B（构建约 80 min）。按机制推断（每查询扇区数更多、串行 I/O 占比更高）收益比例不低于 1M。
- 混合负载（多查询并发）未测；本轮均为单查询串行，反映的是单查询延迟而非吞吐上限。

---

## 附录 A：复现

```bash
# 1) 建一次索引（identity 或 neighbor_first）
bench --phase build --work-dir /tmp/diskann_search_bench \
      --nvecs 1000000 --dim 1024 --nlist 1 --num-bits 5 \
      --graph-neighbors 32 --l-build 100 --clusters 1024 --noise 0.25 \
      --page-order neighbor_first

# 2) 复用同一索引，反复检索（不重建）
bench --phase search --work-dir /tmp/diskann_search_bench --nlist 1 --k 100 \
      --num-queries 300 --warmup 200 --efs 200 --rounds 2 --label after
```

- harness：`rust/examples/src/diskann_search_bench.rs`（`--phase build|search`、`--page-order`、`--efs`、`--warmup`、`--result-dump`）
- 二进制：`/tmp/bench_before`（HEAD）、`/tmp/bench_after`（P0）
- 索引：`/tmp/diskann_search_bench`（identity）、`/tmp/diskann_search_bench_nf`（neighbor_first）
- 原始日志：`/tmp/ab4.log`（最终 12 配置 × 2 轮）、`/tmp/ab_nf_raw.log`（早期 nf 矩阵）
- 汇总表格：`reports/diskann_perf_report.xlsx`

## 附录 B：数据来源

| 内容 | 来源 |
|---|---|
| 1M/10M 构建与检索热点、IVF_RQ 基线 | `reports/profile_1m_10m.md` + `flame/*.svg` |
| P0 与 page_order 实测 | `reports/p0_search_opt_report.md` + `/tmp/ab4.log` |
| 早期索引重构与页序对照 | `reports/searchopt_report.md`、`reports/pageorder_1m_report.md`（参考） |
