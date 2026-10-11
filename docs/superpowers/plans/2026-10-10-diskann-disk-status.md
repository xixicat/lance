# DiskANN 磁盘布局：完成情况与遗留

状态：2026-10-10。`IVF_DISKANN_RQ` 是磁盘扇区图，`IVF_DISKANN_MEM_RQ` 是内存邻接图。下面各项还没做完。格式仍是 **unstable**。

## 已经落地

- 4KB sector，一页多个节点，节点不跨页。记录是 `u32` 度数、`max_degree` 个邻居槽、`u64` row id，以及该节点的 RQ 记录（sign bits、add/scale；多 bit 再加 blocked ex-code、ex_add/ex_scale）。
- `page_order`：`identity`（默认，保持构图时的 node id）或 `neighbor_first`（从入口点填页后重编号）。不接受旧字符串 `neighbor`。
- 每个 sector 是 index 文件里单独的 global buffer。搜索按页 `read_global_buffer`，距离用扇区里的 RQ 记录和共享 quantizer，不读整段 code 矩阵。
- 节点缓存按字节淘汰，入口点不淘汰。同一分区的缓存挂在已加载的 `Vamana` 上，后续查询可以命中。
- 不持久化 `new_to_old`。`neighbor_first` 在打包时把邻居、RQ 记录和 row id 一起换到新编号，之后 node id 就是最终下标。
- 图分区不写 Arrow 行。分区有多少个点记在 `VamanaMetadata.num_nodes`。辅助文件只留 quantizer 元数据，不再写 row id 数据行。
- 单线程和多线程搜索都走扇区：`query_parallelism <= 1` 的 `search_partitions` 也不再 `load_partition`。
- 合并、压缩、分裂时从数据集重读原始向量，按该分区原来的质心重新量化并走新建图路径。不从辅助文件拆 RQ code。未分裂追加仍写新的 IVF delta。内存布局的构图和搜索没有改。

已跑过：`lance-index` 的 DiskANN 单测；`IVF_DISKANN_MEM_RQ` 的 L2 / Cosine / Dot 召回；`IVF_DISKANN_RQ` 磁盘模式 L2 recall ≥ 0.9，`query_parallelism(1)`，追加后的 delta，以及 `optimize merge` 之后仍是一个索引且 recall ≥ 0.9。

## 遗留

### 1. 磁盘搜索的 beam 仍固定为 4

磁盘分支会做 `preprocess_partition_query`，并用查询的 `approx_mode`、`lower_bound`、`upper_bound` 给扇区里的 RQ 记录打分。`beam_width` 固定为 4。

影响：beam 不能从查询参数改。

### 2. 删除没有单独的磁盘测试

磁盘搜索用 prefilter 掩码判断扇区里的 row id，被删行不进结果。没有对 `IVF_DISKANN_RQ` 做 dataset delete 的端到端测试。

影响：删除语义是接上了，但是回归没覆盖。prefilter 或行号映射如果错了，被删行仍可能出现在结果里。

### 3. 在线构图拒绝磁盘布局

`OnlineVamanaBuilder` 在 `storage=disk` 时返回 `NotSupported`。已提交页不能原地插入。

影响：MemWAL 和构图期增量不能产出磁盘页。表级追加仍是新 delta，要等 optimize / 重建才会重新填页。这和当前设计一致，但还没有磁盘版的图内 insert。

### 4. 只接了 `IVF_DISKANN_RQ` / `IVF_DISKANN_MEM_RQ`

没有 `IVF_DISKANN_SQ` / `PQ` / `FLAT`，也没有方案 A（`RabitStorage::dist_calculator_from_id`）。

影响：其他量化方式不能选磁盘页。RQ 构图仍是方案 B（residual float 构图，RQ code 搜索）。

### 5. 页面重排只有两种

`neighbor_first` 是入口点出发的贪心填页。`identity` 不重排，并且是默认值。没有 Gorder，也没有按扇区命中率的基准。

影响：可以做 A/B，但不能认为 `neighbor_first` 已经接近“邻居都在同一页”的下界。收益需要用 `page_order` 实测量。

### 6. Python 参数写了，绑定没编过

`diskann.page_order` 已进 Python 解析和 docstring。这次没有重建 pylance，也没有跑 Python 测试。Java 没有 DiskANN 构建参数类。

影响：不重新编译 Python 扩展时，`page_order` 不会生效。Java 调用方还不能设这个参数。

### 7. 格式规范没写

`docs/src/format` 未改。那份文档的改动需要单独的格式评审。

影响：sector 布局、`page_order` 和 global buffer 的排法只存在于代码和本说明。没有对外的稳定格式合同。
