# IVF_DISKANN_RQ 设计

日期：2026-10-12。本文描述当前代码里的磁盘索引，不是尚未实现的目标架构。格式仍是 **unstable**：扇区布局、元数据和 global buffer 的排法都可以改，不保证读旧的未发布文件。

`IVF_DISKANN_MEM_RQ` 是同一套 Vamana 的内存布局，邻接表写在 Arrow 行里，RQ code 写在辅助文件里。下文只在需要区分时提到它。默认 `DiskannBuildParams.storage` 是 `Memory`；`storage = Disk` 时索引类型才是 `IVF_DISKANN_RQ`。

## 1. 要解决的问题

IVF 把数据集分成目标大小约 `1 << 20` 个点的分区。分区内部如果把整张 Vamana 图和全部 RQ code 放进内存，分区一大，索引常驻内存就跟着涨。DiskANN 的做法是图放在磁盘上，查询时只把搜索碰到的页读上来。

Lance 已经有 IVF、RabitQ 和内存 Vamana。磁盘索引要接进这条路径，同时满足：

- 查询按 4KB 读，不把整个分区的 code 矩阵或邻接表载入内存。
- 构图仍用分区内的全精度 residual，搜索用 RabitQ。这是方案 B。
- 一个扇区里放多个节点，节点不跨扇区，读上来的页可以直接按字段解释。
- 合并、压缩、分裂时能重建磁盘分区。辅助文件里没有可拆开的邻接表。
- 内存布局 `IVF_DISKANN_MEM_RQ` 的构图和搜索保持原样。

不做的事情也是设计的一部分：不恢复独立的 DiskANN crate，不上 io_uring，不在已提交页里原地插入，不做 SQ / PQ / FLAT 的磁盘图，不做 Gorder，不接受 `page_order = "neighbor"` 这个旧别名。

## 2. 为什么是 IVF + 磁盘 Vamana + 内嵌 RQ

三层各管一件事。

IVF 负责把十亿级数据切成约百万点的分区，并选出要搜的分区。磁盘图的节点编号、入口点和页缓存都是分区内的。visited、扇区编号和 `num_nodes` 因此跟分区走，不跟全表走。

Vamana 负责分区内的近似最近邻。构建仍是内存里的 robust prune：出度 `r`（默认 32），`max_degree = ceil(r * 1.3)`，`l_build`、`alpha`、反向边和 medoid 入口点都沿用内存实现。计算线程多于 1 时，分区内按 minibatch 并行搜索，剪枝规则不变。磁盘只改变建完之后的存放和查询时的取页方式。

RabitQ 负责查询时的距离。全精度向量不进索引文件。每个磁盘节点自带一条 RQ 记录，共享的 quantizer（旋转、估计器、维数、bit 数）留在辅助文件的元数据里。搜索一个节点时，距离只依赖这条记录和已经准备好的查询状态，不依赖辅助文件里的 code 行。

方案 B 把这两段拆开：构图看 residual float，搜索看 RQ。量化误差不进入剪枝。代价是构建期分区里要同时留下 residual 和 code，建完再把 code 打进扇区。方案 A（用 `dist_calculator_from_id` 在量化空间构图）没有做。

## 3. 构建

流水线：

```text
原始向量
  → IVF 分配分区，减去该分区质心，得到 residual
  → 保留 residual float，同时算出 RQ code
  → 在 residual 上建 Vamana
  → 按 page_order 把节点装进 4KB 扇区，并写入该节点的 row id 和 RQ 记录
  → 每个扇区写成 index.idx 的一个 global buffer
  → 辅助文件只保留 quantizer 元数据和长度为 0 的分区目录
```

`Vamana::index_on_full_precision()` 为真。shuffle 批次里同时有 residual 列和 RQ 列。图用 `FlatFloatStorage` 来建。`storage = Disk` 时 `stores_quantization_in_graph` 为真：先 `pack_disk_graph` 装入邻接和 row id，再 `with_disk_records` 用同一套编号把 RQ 记录打进去。`new_to_old` 只活在这次打包里，用来把 code 和 row id 换到新编号，不写入文件。

### 分区内并行构图

原先每个分区在一个 `spawn_cpu` 里按洗牌顺序逐点插入：全精度 `vamana_search`、`robust_prune`、立刻写反向边。距离已经是单条向量的 SIMD，时间几乎全在这 `n` 次搜索上，分区内部用不满核。扇区布局和页缓存不参与构图，它们只在图写完之后打包。

计算线程数来自 `get_num_compute_intensive_cpus()`。只有 1 个线程时仍走逐点插入。多于 1 个时，`build_vamana` 用 `VamanaLinking::Minibatch`，块宽等于这个线程数。这是 DiskANN `multi_insert` 的三阶段，收在内存图上，不移植 provider、tokio 任务或分片锁：

1. **搜索。** 这一块的点一起做 `vamana_search` 和 `robust_prune`。图只读，每个点用自己的 `VisitedGenerator` 和 `SearchScratch`。同一块里的点还看不见彼此的新出边，所以剪枝池再补上块内其他点的距离。出边先留在私有缓冲里。`par_iter` 的 `collect` 保持块内顺序。
2. **发布出边。** 按块内顺序 `set_neighbors`。前面的块已经在图里，后面的搜索能看见。
3. **反向边。** 只取每个点的前 `max_backedges` 个邻居，按 `(目的地, 源)` 排序后分片。每个线程只改自己那一段邻接表，剪枝仍是 `apply_backedge`。不同目的地互不影响，所以并行结果与按这个顺序串行写反向边相同。

rayon 用自己的线程池。`build_vamana` 常常从 `spawn_cpu` 调进来，那条 CPU 池线程只等 rayon 结束，不再等另一条 `spawn_cpu` 任务。多个分区共用同一个 rayon 池。

块宽为 1 的 minibatch 发布与逐点插入写出同一张邻接表。`diskann::builder::tests` 覆盖三件事：宽度 1 与串行邻接表一致、并行构建两次的邻接表一致、小集上的召回不低于 0.5。

索引字节数由点数、`max_degree` 槽位和 RQ 记录长度决定，不由具体边决定，所以并行构图不改变索引大小。边的集合会变：同一块里的点搜索时看不见彼此的出边。2026-10-21 同机测量，884 万行 full 构建从串行 4.01 小时降到 23.4 分钟（约 10.3 倍，平均约 65 核），索引约 5.20 GB。100 万行、`nlist = 128` 的同口径对比从 20.8 分钟降到 2.58 分钟（约 8.1 倍），索引 588.2 MB 不变。Recall@100 在 `nprobe = 8` 下降约 0.007–0.009，`nprobe = 32` 下降约 0.002，`nprobe = 128` 不变。这是低 nprobe 上的小取舍，不是距离或扇区格式变了。

和同日 IVF_RQ 比，full 构建墙钟仍约 9 倍（23.4 分钟对 2.56 分钟）。按墙钟乘平均核数，CPU 工作量仍约 17 倍。剩下的差距是算法上的：每个点都要做一次列表长度为 `l_build` 的全精度图搜索，而 IVF_RQ 的分区只量化一次。把核数加到机器上限也不能把两边的 CPU 工作量拉平。

内存布局不走打包。它把邻接写成 Arrow 行，RQ 行写入辅助文件。构图走同一条 `build_vamana`，所以 minibatch 对 `IVF_DISKANN_MEM_RQ` 同样生效。

在线 `OnlineVamanaBuilder` 在 `storage = Disk` 时直接 `NotSupported`。已写出的扇区不能再插入节点。表级追加仍是新的 IVF delta，等 optimize / merge 再整分区重建。

## 4. 扇区记录

扇区长度 `SECTOR_LEN = 4096`，按 SSD 页对齐。一个节点一条定长记录，记录不跨扇区。扇区尾部放不下一整条记录时补零。

```text
sector (4096)
├── record 0
│   ├── row_id          u64
│   ├── RQ record       code_len，再补齐到 8 字节
│   ├── degree          u32
│   ├── neighbors       u32 × max_degree，未用槽位为 0
│   └── tail pad        使整条 node_len 是 8 的倍数
├── record 1
└── ...
```

RQ 记录本身是 `[binary][add f32][scale f32]`。`num_bits > 1` 时再加 `[blocked ex-code][ex_add f32][ex_scale f32]`。这条字节串作为上面的 opaque code 放进记录，再按 8 字节补齐。

`node_len` 和每条记录的起点都是 8 的倍数。页对象是 `repr(align(8))` 的 `Sector`。搜索因此用 `NodeRef` 直接看页里的 `row_id`、code 和邻居，不再把节点拆成一份解码后的缓存对象。`degree` 大于 `max_degree`、记录长度不符、一页装不下两个节点，都在写入或解析时拒绝。

一页至少两个节点，所以 `node_len` 不能大到一页只放一个点。默认 `r = 32` 时 `max_degree = 42`。128 维、1 bit 的 RQ 记录约 24 字节，整条记录约 208 字节，一页大约 19 个节点。

节点编号是分区内的 `u32`。编号 `id` 在扇区 `id / nodes_per_sector` 的槽位 `id % nodes_per_sector`。

## 5. 为什么用页缓存，而不是节点缓存

一次搜索连续访问的往往是同一页上的几个邻居。缓存对象如果是解码后的节点，同一页会被拆开保存，淘汰和预取都对不齐实际 I/O。缓存对象定为原始 4KB 页之后，命中的是一次 `read_global_buffer`，邻居视图从这页里现切。

每个已打开的磁盘分区有一个 `PageCache`：

- 容量上限是 `PAGE_CACHE_BUDGET_BYTES = 8MB`，即最多 2048 页。空缓存不占页，页只在读到之后才进入 `HashMap`。
- 入口点所在页被 pin，不参与淘汰。其余按 LRU 淘汰。
- 缓存挂在 `Vamana` 上。`Vamana` 是 `Arc`，`IVFIndex.disk_shells` 按分区保存第一次打开的 shell，同一分区后来的查询共用这只缓存。
- 查缓存、插入和淘汰都拿这只 `Mutex`。读盘发生在锁外面：先算出缺失扇区，再逐个 `read_sector`，然后加锁插入。

8MB 是上限。一个分区的图本身远大于 8MB，热页留在缓存里，冷页被淘汰。

## 6. 页内顺序

`page_order` 只在磁盘打包时使用。

| 取值 | 行为 |
| --- | --- |
| `identity`（默认） | 保持构图时的节点编号，按编号顺序装页 |
| `neighbor_first` | 从入口点开始按页填充，再重编号 |

`neighbor_first` 填满一页的规则是：在尚未分配、且指向当前页的出邻里，选进入该页边数最多的点，平局取较小的旧编号。这一页的前沿空了，就从入口点的 BFS 里取下一个未分配点开新页。重编号之后，邻居、RQ 记录和 row id 一起换到新编号，文件里的节点编号就是最终下标。

默认用 `identity`，是因为重排会改编号，而它是否减少跨页读还没有在目标数据上作为默认值被接受。两种顺序都可以建，用来对比。不实现 Gorder。字符串 `"neighbor"` 直接报错，只接受 `neighbor_first`。

## 7. 文件里各放什么

`index.idx`：

- schema 元数据 `lance:diskann`：每个分区一条 `VamanaMetadata`。磁盘分区记下入口点、构建参数、`node_len`、`nodes_per_sector`、`code_len`、`max_degree_slots`、`sector_buffer_base`、`num_sectors`、`num_nodes` 和删除位图。
- 扇区从 `sector_buffer_base` 起连续占用 global buffer，一个扇区一个 buffer。
- 磁盘分区不写邻接 Arrow 行。`index` 侧的 IVF 分区长度记 0。`num_nodes` 才是这个分区有多少点。
- `INDEX_METADATA_SCHEMA_KEY` 写 `IVF_DISKANN_RQ`。

`auxiliary.idx`：

- quantizer 元数据、距离类型、IVF 质心。
- 磁盘分区的存储长度为 0，没有 row id 行，也没有 RQ code 行。row id 和 code 都在扇区记录里。
- 需要分区的 row id 列表时，`partition_reader` 按扇区扫一遍记录。它不返回原始向量。

查询时 `open_disk_shell` 只解析这份元数据，得到一个没有邻接表的 `Vamana` 和 `DiskPlacement`。字节通过 `GlobalBufferSectorSource` 按 buffer 下标读取。

## 8. 查询

磁盘索引不走 `load_partition`，也不走内存分区的预计算搜索。`search_partitions` 只要发现分区元数据是 `storage = disk`，就整段改走 `search_disk_partition_range`。`query_parallelism <= 1` 也一样。

单个分区：

1. 取出或创建该分区的 shell，pin 入口点所在页。
2. 用 IVF 质心做 `preprocess_partition_query`。距离函数读扇区里的 RQ 记录，并带上查询的 `approx_mode`、`dist_q_c`、上下界。
3. `l_search` 来自查询的 `ef`，缺省为 `k * refine_factor` 再加一半。`beam_width` 在 `From<&Query>` 里固定写成 `DEFAULT_BEAM_WIDTH`（4）。
4. 从入口点做 beam search。每一轮取出最多 4 个待扩展点，先读这些点所在的页，收集未见过的邻居，再读邻居所在的页，用 RQ 记录打分。结果堆里存的是数据集 row id。
5. 一个点进入结果前要同时通过分区内删除位图和 prefilter。prefilter 看的是记录里的 row id。

搜索留在异步调用方上，扇区读不进 CPU 池。同一分区的并发查询共享页缓存那把锁；I/O 本身在锁外，但缺失页目前是 for 循环里一个一个 await。

`disk.rs` 里的 `disk_search` 是另一份 beam 实现，只被本文件测试调用。生产路径是 `Vamana::search_from_source`。

## 9. 追加、删除、合并

追加不改已有扇区。新数据写成 IVF delta。查询要覆盖 delta 里的点，直到 optimize 把它们收进重建后的分区。

删除不改扇区字节。查询时 prefilter 丢掉已经删除的 row id。元数据里的 `deleted` 位图是分区内节点编号，静态构建之后是空的。

optimize 的 merge、压缩、分裂要重建磁盘分区，因为扇区里的邻居编号只在本分区内有意义，辅助文件里也没有可拼接的图。重建步骤：

1. 扫该分区全部分区扇区，收集 row id。
2. 用覆盖范围滤掉已失效的行。
3. 按这些 row id 回表读取原始向量。
4. `transform_assigned_rq_partition` 用该分区原来的质心重新做 residual 和 RQ。最近质心重分配会把点分到别的分区，所以这里固定使用原来的分区号。
5. 走和第 3 节相同的新建图、重新打包路径。

没有源数据集时，重建直接失败。改变分区大小的 remap 同样拒绝，并指向这条重建路径。

## 10. 和内存索引的分界

| | `IVF_DISKANN_RQ` | `IVF_DISKANN_MEM_RQ` |
| --- | --- | --- |
| 邻接 | 扇区记录 | Arrow 邻接列 |
| RQ | 扇区记录 | 辅助文件的 code 行 |
| 搜索 | 按页读取，页缓存 | 内存图，`VisitedGenerator` |
| 分区 shell | 只含 placement 和页缓存 | 加载整张图 |
| 在线插入 | 拒绝 | 沿用内存 builder |

## 11. 遗留问题和改进

优先级按对正确性和磁盘索引目标的影响排列。P0 会写出不能搜索的索引。P1 是规模上来之后的查询或文件成本。P2 是参数、检测、测试和发布缺口。P3 是当前明确不做、以后要扩范围时再做的事。

| 优先级 | 问题 | 原因 | 影响 | 改进方向 |
| --- | --- | --- | --- | --- |
| P0 | 分布式合并得到的 `index.idx` 没有图，也没有扇区 | `merge_partial_vector_auxiliary_files_inner` 只合并辅助文件里的 code 行。磁盘分区的辅助长度是 0，行里也没有图。`write_root_vector_index_from_auxiliary` 只为 `IVF_HNSW_*` 重做子图；`IVF_DISKANN_RQ` 落入空 batch 分支，不写 `lance:diskann`，也不复制扇区 | 打开合并结果时，`IVFIndex::try_new` 要读 `lance:diskann`，键不存在就失败，查询不会开始。`IVF_DISKANN_MEM_RQ` 的邻接行同样不会被重做。不能把各分片的扇区按分区拼起来：邻居编号是分区内局部编号，分片之间没有边 | 按合并后的每个分区重做第 9 节的重建：回表、用原质心量化、新建 Vamana、重新打包。这和 HNSW 合并时重做图是同一类问题 |
| P1 | 每次磁盘查询分配并清零一整块 visited | `search_from_source` 使用 `vec![false; num_nodes]`。Rust 的 `bool` 是 1 字节。内存搜索用的 `VisitedGenerator` 没有接到这条路径 | 目标分区约 100 万点时，每个分区每次查询分配并清零约 1MB。高 QPS 时这部分会占查询时间。它不按全表十亿点分配；IVF 已经把图切成分区 | 复用 `VisitedGenerator` 的位图，按分区节点数池化，查询结束只清扫过的位。若要进一步脱离分区大小，再改成按当次搜索宽度限容的集合 |
| P1 | 一轮 beam 里缺失的扇区串行读取 | `cache_nodes` 先算出 `sectors_missing`，再对每个扇区 `await read_sector`。生产路径没有把这些读并发出去，也没有 io_uring | 页不在缓存里时，查询延迟近似等于缺失页数乘单次 4KB 读。beam 固定为 4 时，先把缺失页并行读上来，比先加大 beam 更能缩短等待 | 同一轮缺失扇区并发读，完成后再加锁插入页缓存。I/O 提交接口保持 `SectorSource`，避免搜索逻辑绑死某一种运行时 |
| P1 | 每个 4KB 扇区占用一个 global buffer | `attach_disk_sectors` 对每个扇区调用一次 `add_global_buffer`，查询再用 `sector_buffer_base + sector_id` 去读 | 约 100 万点、每页约 19 个节点时，一个分区约 5.5 万个 buffer。分区数上来之后，索引文件的 buffer 目录跟着扇区数涨，打开和列举的成本单独成为一块 | 扇区字节连续存放，查询仍按 4096 字节和扇区号取页。页缓存和 `NodeRef` 不用改 |
| P1 | 分区 shell 一旦打开就不淘汰，同一分区的页缓存只有一把锁 | `disk_shells` 只增不删。`PageCache` 的 LRU 更新要线性扫描队列，所有缓存操作共用 `VamanaCore` 上的那把 `Mutex` | 搜索过的每个分区都会留下最多 8MB 的页。碰过的分区多时，常驻内存是「8MB × 分区数」，而不是单分区 8MB。同一分区上的并发查询在缓存命中路径上串行 | 给 shell 做按分区的淘汰；缓存锁缩到单页或分片，LRU 改成 O(1) 移动。预算仍然是上限，不预分配 |
| P2 | `beam_width` 不能从查询参数改 | `DiskannQueryParams::from(&Query)` 总是写入 `DEFAULT_BEAM_WIDTH`（4）。分区搜索也写死这个常量 | 调用方只能用 `ef` / `l_search` 调整候选集大小，不能单独加宽每一轮扩展。在缺失页仍串行读取时，加大 beam 会先增加每轮 I/O | 保持默认 4。等 P1 的并发读落地后，再把 beam 做成查询参数，并用页读次数和召回一起衡量 |
| P2 | 辅助文件回退检测会把 DiskANN-RQ 看成 IVF_RQ | `detect_from_reader_and_schema` 只按 PQ / SQ / RQ 列和 HNSW 列分类。两条 DiskANN 索引的辅助文件都只有 RabitQ 元数据 | 当前写入会在 `index.idx` 里放 `INDEX_METADATA_SCHEMA_KEY`，合并时优先读这个键，正常文件不会走回退。键缺失时，合并会把类型记成 `IvfRq`，随后的空索引更不会带上扇区。检测函数看不到 `lance:diskann`，那个键在 `index.idx` 上 | 回退时读取同目录 `index.idx` 的 `lance:diskann` 或已有的索引类型键。不要在辅助 schema 里找 Vamana 列 |
| P2 | 磁盘删除没有数据集级测试 | 删除依赖查询期 prefilter 和记录中的 row id。静态扇区不会因为删除而改写 | 掩码或 row id 解析错了，已删行仍会出现在结果里。现有测试覆盖了召回、追加和 optimize merge，没有覆盖 delete | 补一条 `IVF_DISKANN_RQ` 的 delete 用例：删除后的结果集不含该 row id，未删除邻居仍可被搜到 |
| P2 | 对外格式合同还没有写 | 扇区布局、`page_order` 和 global buffer 排法只在代码和本文里。`docs/src/format` 未改 | 调用方不能把当前排法当成稳定格式。这也是它保持 unstable 的原因 | 布局不再变动之后，单独做格式评审，再写入格式文档 |
| P2 | 语言绑定没有跟构建参数对齐 | Python 已解析 `page_order`，但扩展需要按这次改动重新编译才带得上这个字段。Java 没有 DiskANN 构建参数类 | 未重编译的 Python 扩展里设置 `page_order` 不会到达 Rust。Java 调用方不能选择磁盘布局或页顺序 | 发布绑定前重编译 Python 扩展并跑对应测试；Java 若要暴露该索引，补与 Rust 同名的构建参数 |
| P3 | 磁盘图不能在线插入 | `OnlineVamanaBuilder` 拒绝 `storage = Disk`。已提交页不改写 | MemWAL 和图构建期的增量不能产生磁盘页。表级追加仍是 delta，功能上符合第 9 节，只是没有页内插入 | 若要做，就在新页或 delta 图里插入，合并时再打包。不要把已写扇区改成可变页 |
| P3 | 只有 RabitQ，构图是方案 B | 磁盘记录长度、打分和 `with_disk_records` 都按 RQ 记录实现。`index_on_full_precision` 让剪枝看 residual float | 不能为 SQ、PQ 或 FLAT 选择磁盘页。量化误差不进构图，构建期要保留 residual | 换量化时只替换记录布局和 `score`。方案 A 要单独证明量化空间构图的召回，再考虑作为构建选项 |
| P3 | 页重排只有两种，默认不重排 | `neighbor_first` 是入口点出发的贪心填页。没有 Gorder，也没有把扇区命中率做成默认选择的基准 | 可以做 A/B，不能把 `neighbor_first` 当成跨页读的下界。默认 `identity` 是为了编号稳定、行为可预期 | 用同一数据集比较两种 `page_order` 的扇区读次数和召回。确认收益后再决定是否改默认值 |
| P3 | `disk_search` 与生产搜索各写一套 | `disk.rs` 的 `disk_search` 也分配 `vec![false; num_nodes]`，扩展方式也和生产路径不完全相同 | 测试通过不代表 `search_from_source` 的 beam、缓存和预过滤行为被这份函数覆盖。以后改一处容易漏另一处 | 测试直接调用 `search_from_source`，或让 `disk_search` 变成它的薄包装，去掉第二份 visited 和扩展循环 |
