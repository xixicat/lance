# Lance 离线算子 DPA 下沉：实现细节与接口规格

> 文档版本：v1.0
> 配套文档：《Lance 离线计算任务的 DPA 下沉分析》v1.0
> 分析对象：Lance Rust 核心（`rust/`）
> 状态：接口设计稿，未实现

本文补充配套分析文档缺失的**可执行接口层**：描述符 ABI、主机运行时、内存与生命周期、4 上下文编排协议、逐算子参数规格、Lance 接入点和验收方法。算子选择与优先级仍以前置文档为准；本文只回答“怎么接、接口长什么样、错误和边界怎么定义”。

规范用词：**必须**（MUST）、**应当**（SHOULD）、**可以**（MAY）。

---

## 0. 交付边界

本文定义以下五件交付物：

| 编号 | 交付物 | 位置（建议） | 说明 |
|---|---|---|---|
| D1 | C ABI 头文件与 `repr(C)` 定义 | `rust/dpa-sys/include/dpa_abi.h`、`rust/dpa-sys/src/abi.rs` | 设备固件与主机共用的唯一契约 |
| D2 | 主机运行时与描述符构造器 | `rust/lance-dpa/` | 安全封装、提交/完成、buffer 注册 |
| D3 | Mock 后端 | `rust/lance-dpa/src/mock/` | 同一 ABI 的 CPU 参考实现，用于 CI 差分测试 |
| D4 | Lance 适配层 | `lance-encoding`、`lance-index`、`lance` 的 `dpa` feature | 统计、编码、排序、位图、量化接入 |
| D5 | 验证套件 | `rust/lance-dpa/tests/`、各 crate 的集成测试 | 差分、边界、确定性、故障注入 |

设备固件、驱动、IOMMU 配置不在本文范围内；本文只约束主机侧可见行为。

---

## 1. 设计基线

### 1.1 硬件基线

| 项 | 取值 | 对接口的约束 |
|---|---|---|
| 并发上下文 | ≤ 4 | 所有编排模板最多 4 路并行；第 5 路必须排队 |
| FPU | 无 | 描述符不接受需要浮点运算的算子；浮点只允许按位操作（BQ sign）或预量化后的定点 |
| 最小对齐 | 64 B | 所有 `addr`/`len` 按 64 B 对齐；变长数据区也按 64 B 分配 |
| 设备地址空间 | 独立 VA | 描述符中只出现 `DpaAddr`，禁止宿主指针 |
| 动态分配 | 不支持 | 所有输出 buffer 由主机预分配，设备只写 |
| 同步原语 | 单上下文内顺序执行 | 跨上下文依赖由主机 fence 承担（v1） |
| 缓存一致性 | 可配置 | 非一致性平台在 submit/reap 时由运行时做 cache sync |

### 1.2 语义基线

1. **整数/位/定点算子必须与 CPU 路径逐位一致**（排序结果、permutation、统计值、编码输出）。
2. **排序语义等同于 Arrow 的 `totalOrder`**：有符号整数按数值，NULL 按 `nulls_first` 放在最前或最后；升降序都不改变 NULL 的优先侧。
3. **稳定性是一等契约**：`FLAG_STABLE` 打开时，相等 key 的相对顺序必须与输入行序一致。降序不能通过“升序后整体反转”实现，否则相等 key 顺序反转。
4. **确定性**：同一输入、同一描述符、任意上下文分配，输出字节必须完全一致（padding 必须清零）。
5. **近似算子单独约定容差**：HLL 基数、定点向量距离、SQ 量化属于此类，不要求逐位一致，但必须满足第 7 章各自的容差和下游质量门槛。
6. **失败即整体失败**：一个描述符的任一输出容量不足时，该描述符的所有输出视为未定义，主机不得读取部分结果。

### 1.3 与源码核对后的修正

前置文档的结论方向成立，但以下细节按当前代码修正；接口按修正后的事实设计。

| 编号 | 前置文档说法 | 源码事实 | 对接口的影响 |
|---|---|---|---|
| C1 | HLL 精度默认 14 | `lance-encoding` 使用 `PRECISION: u8 = 4`，哈希为 `xxh3`（[statistics.rs:232](file:///workspace/rust/lance-encoding/src/statistics.rs#L232-L242)、[statistics.rs:414](file:///workspace/rust/lance-encoding/src/statistics.rs#L410-L420)） | `hll_precision` 必须允许 4；适配层固定传 4，禁止用 14 的结果做编码决策，否则与 CPU 路径的字典开关不一致 |
| C2 | Bitmap 索引构建使用 HashAgg 按值分组 | 训练流已按值排序，`build_index_map` 用 `current_key` 对相邻相等 key 做 run 分组（[bitmap.rs:2203](file:///workspace/rust/lance-index/src/scalar/bitmap.rs#L2203-L2265)）；`BitmapBatchWriter::emit` 是写盘唯一入口（[bitmap.rs:1433](file:///workspace/rust/lance-index/src/scalar/bitmap.rs#L1433)） | 新增 `GroupSortedKeys`（有序 run 分组 + 每组位图）作为 Bitmap 索引的主算子；`HashAgg` 保留给 mem_wal、LabelList、索引 shard 合并等无序场景 |
| C3 | 标量索引排序直接替换 `order_by` | `scan_training_data` 通过 DataFusion `order_by` 排序并开启 spilling（[scalar.rs:203](file:///workspace/rust/lance/src/index/scalar.rs#L203-L207)、[:234](file:///workspace/rust/lance/src/index/scalar.rs#L234-L239)） | v1 不改 DataFusion 计划，改用“扫描流 → DPA 外部排序流”适配器；多列排序回退 CPU |
| C4 | SQ 量化可下沉 | Lance 的 SQ 是浮点 `scale_to_u8`（[sq.rs:245](file:///workspace/rust/lance-index/src/vector/sq.rs#L245-L259)），无 FPU 无法逐位复现 | 仅接受已预量化的 `I16/I32` 输入；`F32` 输入直接拒绝（`ERR_UNSUPPORTED_DTYPE`），并定义容差而非逐位一致 |
| C5 | 位图是 Roaring 风格 | 持久化格式是 `RowAddrTreeMap`：`fragment_id u32 → Full 或 RoaringBitmap`，序列化为 `u32` 条目数 + 每条目 `(fragment_id, size, roaring bytes)`（[mask.rs:407](file:///workspace/rust/lance-select/src/mask.rs#L407-L418)、[mask.rs:762](file:///workspace/rust/lance-select/src/mask.rs#L762-L800)） | DPA 输出 “fragment → 标准 Roaring 容器”，由主机组装 `RowAddrTreeMap`；不得假设存在 `Full` 容器，`Full` 由主机优化 |
| C6 | 统计枚举未提 `FixedSize` | `Stat` 还包含 `FixedSize`，且 `BytePositionEntropy` 需要 `log2`（[statistics.rs:20](file:///workspace/rust/lance-encoding/src/statistics.rs#L20-L29)） | 统计槽位表加入 `FixedSize`；`BytePositionEntropy` 保留 CPU |
| C7 | `RunCount` 按带 NULL 语义比较 | `FixedWidthDataBlock::run_count` 直接对原始值做 `!=` 比较，不感知 validity（[statistics.rs:451](file:///workspace/rust/lance-encoding/src/statistics.rs#L451-L482)） | `RunCount` 必须按原始值计算并忽略 validity；NULL 只影响 `NullCount`/`MinMax`/`Sum` |

### 1.4 非目标

- 在线查询路径的完整下沉（仅复用已有算子）。
- FP32 训练、质心更新、旋转、zstd/lz4、分词、HNSW 图构建。
- 设备侧动态内存分配、设备侧 IO、设备侧 spill。
- 跨设备/多卡并行。

---

## 2. 分层与代码组织

```text
 lance / lance-index / lance-encoding
   │  只依赖安全 API，不出现 FFI
   ▼
 rust/lance-dpa             (host runtime, descriptor builder, Arrow/DataBlock adapter, mock)
   │  安全封装 + 校验 + 生命周期
   ▼
 rust/dpa-sys               (repr(C) ABI, ioctl/mmap wrappers, ring management)
   ▼
 /dev/dpa0 .. /dev/dpa3     (driver)
   ▼
 DPA firmware
```

### 2.1 crate 与依赖

| crate | 职责 | 允许依赖 | 备注 |
|---|---|---|---|
| `dpa-sys` | ABI 结构、ioctl 常量、ring/eventfd 封装 | `libc` | 不含 Arrow；`unsafe` 集中在此 |
| `lance-dpa` | `DpaRuntime`/`DpaContext`/`DpaBuffer`、描述符构造、Mock 后端、Arrow 绑定 | `dpa-sys`、`arrow-*`、`lance-core` | **不得**依赖 `lance-encoding`/`lance-index`，避免环 |
| `lance-encoding`（feature `dpa`） | `DataBlock → BufferRef` 适配、统计/编码调用点 | `lance-dpa`（optional） | 无设备时行为与现状完全一致 |
| `lance-index`（feature `dpa`） | Bitmap/PQ/SQ/BQ/shuffle 调用点 | `lance-dpa`（optional） | 量化器保持现有 trait 边界 |
| `lance`（feature `dpa`） | 会话配置、训练排序流、Compaction gather | 上述 crate | 对外 API 不新增必选参数 |

Feature 关系：

```toml
# rust/lance/Cargo.toml
[features]
dpa = ["lance-index/dpa", "lance-encoding/dpa", "dep:lance-dpa"]
```

`lance-dpa` 自身提供：

| feature | 作用 |
|---|---|
| `mock`（默认开启用于测试） | 编译 CPU 参考后端；`DpaRuntime::open` 在无设备时可用 `mock://` |
| `hardware` | 编译 `dpa-sys` 的 ioctl 路径 |
| `strict` | 描述符校验失败直接 panic（仅测试/CI） |

### 2.2 设备能力查询

启动时通过 `DPA_IOCTL_GET_CAPS` 获取能力，构造 `DeviceCaps`，所有描述符在主机侧先按能力校验，避免把不支持的类型发到设备再失败。

```rust
#[derive(Clone, Debug)]
pub struct DeviceCaps {
    pub abi_major: u16,
    pub abi_minor: u16,
    pub context_count: u8,          // 1..=4
    pub max_descriptor_bytes: u32,  // >= 8192 建议
    pub max_rows_per_op: u64,       // 通常是 u32::MAX
    pub supported_ops: [u64; 4],    // 256 位，按 OpCode 索引；见 4.4
    pub max_bitpack_width: u8,
    pub max_dim: u32,               // 向量算子
    pub max_top_k: u8,
    pub is_cache_coherent: bool,
}
```

能力不足时 `DpaRuntime::open` 返回 `Error::not_supported`，由上层决定回退或报错。

---

## 3. 主机运行时接口

### 3.1 配置

```rust
#[derive(Clone, Debug)]
pub struct DpaConfig {
    /// 设备节点前缀，例如 /dev/dpa；mock 后端使用 "mock://"。
    pub device: String,
    /// 使用的上下文数，1..=4；超过设备能力时截断并记录 warning。
    pub num_contexts: u8,
    /// 单个上下文允许的在途描述符数。
    pub max_inflight_per_context: u16,
    /// 小于该行数的批次不下沉（摊销描述符开销）。
    pub min_batch_rows: u64,
    /// Off：完全不使用；Opportunistic：设备忙或类型不支持时回退；Required：失败即报错。
    pub mode: DpaMode,
    /// 非一致性平台的 cache 维护策略。
    pub cache_policy: CachePolicy,
    /// 回退时是否打印一次性 warning（按 op + 原因去重）。
    pub log_fallback: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpaMode { Off, Opportunistic, Required }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CachePolicy { Coherent, SyncOnSubmitAndReap }
```

默认值：`num_contexts=4`、`max_inflight_per_context=8`、`min_batch_rows=65_536`、`mode=Off`、`cache_policy=Coherent`。DPA 必须显式开启（配置或环境变量），避免升级后无意改变性能与能耗。

### 3.2 核心类型

```rust
pub struct DpaRuntime { /* Arc 内部状态 */ }

impl DpaRuntime {
    /// 进程内单例；重复打开返回同一实例。线程安全。
    pub fn open(config: DpaConfig) -> Result<Arc<Self>>;
    /// 当前可用上下文数。
    pub fn context_count(&self) -> u8;
    /// 按索引取上下文；索引必须 < context_count。
    pub fn context(&self, index: u8) -> Result<&DpaContext>;
    /// 分配设备可见内存（64 B 对齐），返回 RAII 句柄。
    pub fn alloc(&self, bytes: u64) -> Result<DpaBuffer>;
    /// 注册外部内存（Arrow buffer / LanceBuffer），返回租约。
    pub fn register(&self, host: HostRegion, direction: Direction) -> Result<RegisteredBuffer>;
    pub fn caps(&self) -> &DeviceCaps;
}

pub struct DpaContext { /* id + ring */ }

impl DpaContext {
    pub fn id(&self) -> u8;
    /// 提交并等待完成；达到 inflight 上限时异步等待空位。
    pub async fn submit(&self, desc: &OpDescriptor) -> Result<Completion>;
    /// 仅入队，返回可等待的任务，用于流水线重叠。
    pub fn spawn(&self, desc: &OpDescriptor) -> Result<DpaTask>;
    /// 依赖若干 fence 后再入队；fence 在主机侧等待，不占用设备。
    pub async fn submit_after(&self, deps: &[DpaFence], desc: &OpDescriptor) -> Result<Completion>;
    /// 本上下文已入队的最后一个序号。
    pub fn fence(&self) -> DpaFence;
    pub fn inflight(&self) -> u16;
}

pub struct DpaTask { /* oneshot receiver + buffer leases */ }
impl DpaTask {
    pub fn fence(&self) -> DpaFence;
    pub async fn await_completion(self) -> Result<Completion>;
    /// 尽力取消：设备在下一个块边界检查；返回是否成功取消。
    pub fn cancel(&self) -> bool;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpaFence { pub context: u8, pub seq: u64 }

#[derive(Clone, Debug, Default)]
pub struct Completion {
    pub code: DpaErrorCode,
    /// 设备侧的附加错误位置（输出索引或参数偏移）。
    pub fault_offset: u32,
    /// 每个输出实际写入的字节数；错误时为 0。
    pub bytes_written: [u64; MAX_OUTPUTS],
    /// 容量不足时每个输出需要的字节数；其他错误为 0。
    pub required_bytes: [u64; MAX_OUTPUTS],
}
```

配套的基础类型（完整 dtype 编号见 4.3）：

```rust
/// 设备虚拟地址；newtype 防止与宿主指针混用。
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct DpaAddr(pub u64);

/// 宿主侧一段只读/可写内存，用于注册。
pub struct HostRegion {
    pub ptr: NonNull<u8>,
    pub len: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Direction { Read, Write, ReadWrite }

#[repr(u16)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DType {
    U8 = 1, U16 = 2, U32 = 3, U64 = 4,
    I8 = 5, I16 = 6, I32 = 7, I64 = 8,
    F32 = 9, F64 = 10,
    Bitmap = 11, Bytes = 12, Off32 = 13, Off64 = 14, I128 = 15,
}
```

### 3.3 提交路径

1. 主机侧 `OpDescriptor::validate(caps)`：magic、版本、长度、对齐、dtype、参数范围、输出容量。
2. 描述符必须是 64 B 对齐的只读内存；运行时按上下文维护一个深度为 `max_inflight` 的描述符环形缓冲区，提交时 memcpy 到槽位（描述符本身很小，拷贝成本可忽略）。
3. 写 doorbell（`ioctl(DPA_IOCTL_SUBMIT)`），记录 `seq`。
4. 完成线程通过 `eventfd`/`epoll` 收完成记录，按 `user_token` 找回 `oneshot` 并唤醒。**不得**在完成线程里做阻塞 IO 或用户回调。
5. 完成时释放该任务持有的 `RegisteredBuffer`/`DpaBuffer` 租约；注册缓存的回收见 5.3。

`submit` 是异步的：若上下文 inflight 达到上限，等待一个完成事件再入队，避免 `EBUSY` 自旋。

### 3.4 错误码

| 码 | 名称 | 触发条件 | 主机动作 |
|---|---|---|---|
| 0 | `OK` | 成功 | — |
| 1 | `INVALID_DESCRIPTOR` | magic/版本/长度/计数/对齐/参数越界 | 编程错误，`Error::invalid_input` |
| 2 | `UNSUPPORTED_DTYPE` | 设备能力不支持的 dtype | 回退 CPU（Opportunistic） |
| 3 | `UNSUPPORTED_PARAM` | 合法但未实现的参数组合（如 `PACKED` 布局） | 回退或报错 |
| 4 | `OUTPUT_TOO_SMALL` | 输出容量不足 | 按 `required_bytes` 重新分配后重试一次 |
| 5 | `OVERFLOW` | 整数溢出且未设置 `FLAG_SATURATE` | 回退 CPU 或报错 |
| 6 | `DICT_OVERFLOW` | 字典超过 `max_dict_size` | 回退普通编码 |
| 7 | `INVALID_SELECTION` | 位图/范围/索引选择非法 | 编程错误 |
| 8 | `DEVICE_FAULT` | 设备异常、DMA 错误、看门狗 | 隔离设备，所有在途任务失败 |
| 9 | `TIMEOUT` | 超过 per-op 超时（默认 5 s） | 隔离上下文并重置 |
| 10 | `CANCELLED` | 已被取消 | 上层可重试 CPU 路径 |
| 11 | `BUSY` | 仅 `try_submit` 返回 | 退避或走 CPU |

`Opportunistic` 模式下，`UNSUPPORTED_*`、`OVERFLOW`、`DICT_OVERFLOW`、`BUSY` 回退 CPU；`INVALID_*` 与 `DEVICE_FAULT` 不回退，直接返回错误（前者是 bug，后者说明设备不可信）。`Required` 模式下一切失败都返回错误。

```rust
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DpaErrorCode {
    Ok = 0,
    InvalidDescriptor = 1,
    UnsupportedDtype = 2,
    UnsupportedParam = 3,
    OutputTooSmall = 4,
    Overflow = 5,
    DictOverflow = 6,
    InvalidSelection = 7,
    DeviceFault = 8,
    Timeout = 9,
    Cancelled = 10,
    Busy = 11,
}
```

### 3.5 取消与超时

- `cancel` 只能保证“设备在下一个块边界停止”；完成事件仍会归来，状态为 `CANCELLED`。
- 超时后运行时把该上下文标记为 `Quarantined`：在途任务全部以 `DEVICE_FAULT` 结束，随后 `reset` 并重新初始化；已注册 buffer 全部失效，需重新注册。
- 设备 reset 期间 `submit` 返回 `DEVICE_FAULT`，上层整批走 CPU。

---

## 4. 描述符 ABI

### 4.1 通用约定

- 仅支持小端；多字节字段按自然对齐。
- 描述符起始地址 64 B 对齐，总长度 64 B 对齐。
- `MAX_INPUTS = MAX_OUTPUTS = 64`；统计算子占用 12 个输出槽，Gather 每列最多 3 个输出槽。
- 描述符总长 ≤ `DeviceCaps::max_descriptor_bytes`（建议 8192：64+64 个 buffer ref 已占 5184 B）。
- 所有未使用字段、参数尾部 padding **必须**清零。
- 所有 `addr` 是 `DpaAddr`（设备 VA），不是宿主指针；主机侧用 `DpaAddr` newtype 防止误传。

### 4.2 结构布局

```rust
pub const DPA_MAGIC: u32 = 0x4C44_5041; // "LDPA"
pub const ABI_MAJOR: u16 = 1;
pub const ABI_MINOR: u16 = 0;
pub const MAX_INPUTS: usize = 64;
pub const MAX_OUTPUTS: usize = 64;
pub const MAX_COLUMN_PLANS: usize = 64;
pub const MAX_PARAM_BYTES: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DpaOpHeader {
    pub magic: u32,              // 0   "LDPA"
    pub abi_major: u16,          // 4
    pub abi_minor: u16,          // 6
    pub op: u16,                 // 8   OpCode
    pub op_version: u16,         // 10  算子参数版本
    pub flags: u32,              // 12
    pub descriptor_bytes: u32,   // 16
    pub num_inputs: u16,         // 20
    pub num_outputs: u16,        // 22
    pub selection_kind: u8,      // 24  SelectionKind
    pub reserved0: u8,           // 25  必须为 0
    pub param_bytes: u16,        // 26
    pub num_column_plans: u16,   // 28
    pub _padding: u16,           // 30  必须为 0
    pub seq: u64,                // 32  由运行时代填
    pub user_token: u64,         // 40  由运行时代填
    pub reserved1: u64,          // 48  必须为 0
    pub reserved2: u64,          // 56  必须为 0
}                                 // 64

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DpaBufferRef {
    pub addr: u64,               // 0   设备 VA
    pub len_bytes: u64,          // 8   已用字节数
    pub capacity_bytes: u64,     // 16  分配容量（输出必填）
    pub elem_count: u64,         // 24  元素数（BYTES 为字节数）
    pub dtype: u16,              // 32
    pub flags: u16,              // 34  BufferFlags
    pub reserved: u32,           // 36  必须为 0
}                                 // 40

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DpaSelection {
    pub kind: u16,               // 0   All/Bitmap/Ranges/Indices
    pub dtype: u16,              // 2   Indices 的元素类型
    pub reserved: u32,           // 4   必须为 0
    pub addr: u64,               // 8
    pub row_base: u64,           // 16  加到每个选中行号上
    pub count: u64,              // 24  Ranges: 范围对数；Bitmap: 位图字节数；Indices: 索引数；All: 0
}                                 // 32

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DpaColumnPlan {
    pub input_data: u16,         // 0   输入槽索引，0xFFFF=无
    pub input_offsets: u16,      // 2
    pub input_validity: u16,     // 4
    pub output_data: u16,        // 6
    pub output_offsets: u16,     // 8
    pub output_validity: u16,    // 10
    pub flags: u16,              // 12  见 ColumnFlags
    pub reserved: u16,           // 14  必须为 0
}                                 // 16
```

> `DpaBufferRef` 为 40 B 而非 32 B：`capacity_bytes` 与 `len_bytes` 分离，设备可以独立校验输出容量，避免把“输入长度”误当“可写容量”。

描述符布局（偏移均为 8 B 对齐）：

| 偏移 | 内容 | 大小 |
|---|---|---|
| 0 | `DpaOpHeader` | 64 |
| 64 | `inputs[num_inputs]` | `40 × num_inputs` |
| 64 + 40·N_in | `outputs[num_outputs]` | `40 × num_outputs` |
| … | `DpaSelection` | 32（始终保留，kind=All 时忽略） |
| … | `column_plans[num_column_plans]` | `16 × num_column_plans` |
| … | `params[param_bytes]` | ≤ 1024 |
| … | zero padding | 到 64 B 边界 |

### 4.3 dtype 编码

| 值 | dtype | 备注 |
|---|---|---|
| 1 | `U8` | BOOL 用 U8 + `DT_FLAG_BOOL` |
| 2 | `U16` | |
| 3 | `U32` | 也用于 OFF32 |
| 4 | `U64` | 也用于 OFF64、RowAddr |
| 5 | `I8` | 向量定点 |
| 6 | `I16` | |
| 7 | `I32` | |
| 8 | `I64` | |
| 9 | `F32` | 仅允许 BQ sign / 位模式读取 |
| 10 | `F64` | 占位，v1 不使用 |
| 11 | `BITMAP` | 1 bit/row，LSB-first |
| 12 | `BYTES` | 变长字节流，必须配 offsets |
| 13 | `OFF32` | N+1 个 u32 |
| 14 | `OFF64` | N+1 个 u64 |
| 15 | `I128` | 占位，v1 不支持 |

`DT_FLAG_BOOL = 0x0001`、`DT_FLAG_SIGNED = 0x0002`（由 dtype 隐含，主机必须填 0，保留）。

`BufferFlags`：`BF_READ = 0x0001`、`BF_WRITE = 0x0002`、`BF_PINNED = 0x0004`、`BF_STAGED = 0x0008`。输入必须含 `BF_READ`，输出必须含 `BF_WRITE`。

`DpaSelection.kind`：`0=All`、`1=Bitmap`、`2=Ranges`、`3=Indices`。

`DpaColumnPlan.flags`：`CF_OFF64 = 0x0001`（变长列的 offsets 为 u64）、`CF_HAS_VALIDITY = 0x0002`（冗余标记，必须与槽位一致）、`CF_FIXED_WIDTH = 0x0004`。

### 4.4 算子编号

| 编号 | 算子 | 批次 |
|---|---|---|
| `0x0001` | `StatisticsScan` | 第一批 |
| `0x0002` | `PrefixSum` | 第一批 |
| `0x0010` | `RadixSortByKey` | 第一批 |
| `0x0011` | `MergeSortedRuns` | 第一批 |
| `0x0012` | `RadixPartition` | 第一批（排序的专门化） |
| `0x0020` | `GatherPermute` | 第一批 |
| `0x0030` | `HashAgg` | 第一批 |
| `0x0031` | `GroupSortedKeys` | 第一批（Bitmap 索引主路径） |
| `0x0040` | `DictionaryEncode` | 第二批 |
| `0x0050` | `RleEncode` | 第二批 |
| `0x0051` | `BitpackEncode` | 第二批 |
| `0x0052` | `DeltaEncode` | 第二批 |
| `0x0060` | `BitmapBuild` | 第一批 |
| `0x0061` | `BitmapCombine` | 第一批 |
| `0x0070` | `FixedPointArgMin` | 第三批 |
| `0x0071` | `LutArgMinEncode` | 第三批 |
| `0x0072` | `LutArgMinScan` | 第三批 |
| `0x0080` | `QuantizeSQ` | 第三批 |
| `0x0081` | `BinarizePack` | 第三批 |
| `0x0082` | `RabitPack` | 第三批 |

`FLAG_DRY_RUN` 是描述符 flags 的 `0x0100` 位，可与任意算子组合，见 4.5。

```rust
#[repr(u16)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OpCode {
    StatisticsScan = 0x0001,
    PrefixSum = 0x0002,
    RadixSortByKey = 0x0010,
    MergeSortedRuns = 0x0011,
    RadixPartition = 0x0012,
    GatherPermute = 0x0020,
    HashAgg = 0x0030,
    GroupSortedKeys = 0x0031,
    DictionaryEncode = 0x0040,
    RleEncode = 0x0050,
    BitpackEncode = 0x0051,
    DeltaEncode = 0x0052,
    BitmapBuild = 0x0060,
    BitmapCombine = 0x0061,
    FixedPointArgMin = 0x0070,
    LutArgMinEncode = 0x0071,
    LutArgMinScan = 0x0072,
    QuantizeSq = 0x0080,
    BinarizePack = 0x0081,
    RabitPack = 0x0082,
}
```

### 4.5 通用 flags

| 位 | 名称 | 语义 |
|---|---|---|
| `0x0001` | `FLAG_SATURATE` | 溢出饱和；默认溢出报 `OVERFLOW` |
| `0x0002` | `FLAG_INCLUSIVE` | 前缀和包含当前元素 |
| `0x0004` | `FLAG_NULLS_FIRST` | NULL 排在最前（仅排序类） |
| `0x0008` | `FLAG_STABLE` | 稳定排序/稳定分组 |
| `0x0010` | `FLAG_LITTLE_ENDIAN` | 必须置位；保留给将来大端设备 |
| `0x0020` | `FLAG_VALIDATE` | 设备额外做边界校验（调试） |
| `0x0100` | `FLAG_DRY_RUN` | 只返回 `required_bytes`，不写输出 |
| `0x0200` | `FLAG_IN_PLACE` | 允许输出与输入重叠；只有显式支持 in-place 的算子可置位 |
| `0x0400` | `FLAG_RAW_VALUES` | 统计/编码按原始值处理，忽略 validity（`RunCount` 必须置位） |

```rust
pub const FLAG_SATURATE: u32 = 0x0001;
pub const FLAG_INCLUSIVE: u32 = 0x0002;
pub const FLAG_NULLS_FIRST: u32 = 0x0004;
pub const FLAG_STABLE: u32 = 0x0008;
pub const FLAG_LITTLE_ENDIAN: u32 = 0x0010;
pub const FLAG_VALIDATE: u32 = 0x0020;
pub const FLAG_DRY_RUN: u32 = 0x0100;
pub const FLAG_IN_PLACE: u32 = 0x0200;
pub const FLAG_RAW_VALUES: u32 = 0x0400;
```

### 4.6 版本与兼容

- `abi_major` 不匹配：拒绝加载，`DpaRuntime::open` 失败。
- `abi_minor` 更大：主机可以使用；设备必须忽略未知的 reserved 字段和非零 padding。
- 每个算子的 `op_version` 独立演进；新增字段只能追加到参数块尾部，并通过 `param_bytes` 判断是否存在。
- 删除/改变字段语义必须提升 `op_version` 或 `abi_major`，不得静默复用 reserve。
- 设备能力位 `supported_ops` 决定算子是否可用；主机不得凭 ABI 版本假设算子存在。

### 4.7 校验清单（设备必须逐条执行）

1. `magic == LDPA`，`abi_major == 1`，`descriptor_bytes` 与布局计算值一致且 64 B 对齐。
2. `num_inputs/num_outputs ≤ 64`，`param_bytes ≤ 1024`，`num_column_plans ≤ 64`。
3. header、inputs、outputs、selection、column plans、params 以及尾部 padding 中的 reserved 字段为 0。
4. 所有 `addr` 64 B 对齐；`len_bytes ≤ capacity_bytes`；输出 `capacity_bytes` 64 B 对齐。
5. 输入区间互不重叠；输出区间互不重叠；除 `FLAG_IN_PLACE` 外输入输出不得重叠。
6. `dtype` 在能力范围内；`BYTES` 必须通过 `column_plans` 提供 offsets，且 `offsets[0] == 0`。
7. `selection.kind` 合法；`Ranges` 的 `(start, len)` 不越界；`Bitmap` 的行号加 `row_base` 后不越界。
8. 每个 `column_plan` 的输入/输出槽索引 `< num_inputs/num_outputs` 或为 `0xFFFF`；变长列必须有 offsets。
9. 参数取值在算子规定的闭区间内（如 `radix_bits ∈ [1, 16]`、`top_k ∈ [1, 16]`）。
10. 输出容量满足 `required_output_bytes`；不足时返回 `OUTPUT_TOO_SMALL` 并填写精确需求。
11. 使用位图 valid 的输入必须提供等长 `BITMAP`，长度覆盖所有行。
12. 任何一条失败都不得写入任何输出。

### 4.8 描述符示例（RadixSort）

```text
offset 0     header:
             magic=0x4C445041, abi=1.0, op=0x0010, flags=STABLE|LE,
             descriptor_bytes=64+2*40+3*40+32+0+params(24)→pad(320)
offset 64    inputs[0] keys        : addr=0x1000_0000, len=N*4, cap=N*4, dtype=U32
offset 104   inputs[1] null_mask   : addr=0, len=0, dtype=BITMAP（无 NULL 时全 0）
offset 144   outputs[0] sorted_keys: addr=0x2000_0000, cap=N*4, dtype=U32
offset 184   outputs[1] permutation: addr=0x2000_1000, cap=N*4, dtype=U32
offset 224   outputs[2] part_offs  : addr=0x2000_2000, cap=(2^8+1)*4, dtype=U32
offset 264   selection: kind=All（32 B）
offset 296   params: RadixSortParams（见 7.1）
offset ...   zero padding to 64 B
```

### 4.9 描述符构造器 API

```rust
pub struct OpDescriptor { /* 64 B 对齐的拥有型字节缓冲 */ }

impl OpDescriptor {
    pub fn new(op: OpCode) -> Self;
    pub fn with_flags(self, flags: u32) -> Self;
    pub fn with_input(self, buffer: DpaBufferRef) -> Self;
    /// 槽位由 builder 按 push 顺序分配；也可以显式指定索引。
    pub fn with_output(self, slot: u16, buffer: DpaBufferRef) -> Self;
    pub fn with_selection(self, selection: DpaSelection) -> Self;
    pub fn with_column_plan(self, plan: DpaColumnPlan) -> Self;
    /// 参数按 `#[repr(C)]` 原样写入 params 区，尾部 padding 清零。
    pub fn with_params<T: Copy + Pod>(self, params: &T) -> Self;
    pub fn with_raw_params(self, bytes: &[u8]) -> Self;
    pub fn validate(&self, caps: &DeviceCaps) -> Result<()>;
    pub fn required_output_bytes(&self) -> Result<(OutputSizes, bool)>;
}

/// 统计位掩码，与 7.5 的常量一致。
pub struct StatMask;
impl StatMask {
    pub const COUNT: u32 = 0x0001;
    pub const NULL: u32 = 0x0002;
    pub const MINMAX: u32 = 0x0004;
    pub const SUM: u32 = 0x0008;
    pub const RUN: u32 = 0x0010;
    pub const BITWIDTH: u32 = 0x0020;
    pub const MAXLEN: u32 = 0x0040;
    pub const DATASIZE: u32 = 0x0080;
    pub const CARDINALITY: u32 = 0x0100;
    pub const ZONE_BOUNDS: u32 = 0x0200;
}
```

调用示例（统计 + 编码决策）：

```rust
let mut desc = OpDescriptor::new(OpCode::StatisticsScan)
    .with_input(dpa.register(value_region, Direction::Read)?.buffer_ref(dtype, num_rows, BF_READ))
    .with_params(&StatisticsParams { num_rows, stats_mask, zone_rows: 8192, hll_precision: 4, ..Default::default() })
    .with_flags(FLAG_RAW_VALUES | FLAG_LITTLE_ENDIAN)
    .with_output(0, count_ref)
    .with_output(1, null_ref)
    .with_output(2, min_ref)
    .with_output(3, max_ref)
    .with_output(5, run_ref);

desc.validate(caps)?;
let (need, _) = desc.required_output_bytes()?;   // 固定尺寸算子：不应返回上界标志
let done = ctx0.submit(&desc).await?;
assert_eq!(done.code, DpaErrorCode::Ok);
```

构造器只做内存布局与边界检查；语义校验（例如 `zone_rows` 是否为 0、payload 与 column plan 数量是否一致）由各 `with_*` 的专用构造方法负责。

---

## 5. 内存模型与 buffer 注册

### 5.1 分配器

```rust
pub struct DpaBuffer { /* addr, capacity, runtime */ }
impl DpaBuffer {
    pub fn device_addr(&self) -> DpaAddr;
    pub fn capacity(&self) -> u64;
    /// 仅在设备完成后可读；由运行时做 cache invalidate。
    pub unsafe fn as_slice(&self) -> &[u8];
    pub fn len(&self) -> u64;          // 由 Completion 回填
}

pub struct RegisteredBuffer { /* dma map + lease */ }
impl RegisteredBuffer {
    pub fn buffer_ref(&self, dtype: DType, elem_count: u64, flags: u16) -> DpaBufferRef;
}
```

- 设备内存来自 `memfd_create` + `mmap` + dma-buf 导出；运行时按 2 的幂尺寸分级（64 KiB…256 MiB）维护每上下文自由链表。
- 小 buffer（< 256 KiB）不单独注册，统一走 per-context 的 staging 区，避免 DMA map 抖动。
- staging 区是双缓冲：`slot[seq & 1]`，保证上一批的 DMA 未完成时不会覆盖。

### 5.2 Arrow / LanceBuffer 零拷贝条件

| 条件 | 零拷贝 | 否则 |
|---|---|---|
| 起始地址 64 B 对齐 | 是 | 拷贝到 staging |
| `ArrayData::offset() == 0` | 是 | 规范化（拷贝/重排） |
| validity 位图按 LSB-first、长度 `ceil(N/8)` | 是 | 拷贝并重新打包 |
| 变长 offsets 为 `u32`/`u64` 且 `offsets[0] == 0` | 是 | 重新计算 offsets |
| Arrow View/BinaryView/Union 类型 | 否 | 回退 CPU |
| 源 buffer 生命周期覆盖任务 | 是 | 由租约延长 |

规范化是**适配层**的职责（`lance-dpa/src/arrow.rs`），不是设备职责。适配层必须记录是否发生拷贝，计入指标 `dpa_staged_bytes`。

### 5.3 别名与生命周期

- 输出之间不得别名；输入输出除 `FLAG_IN_PLACE` 外不得别名。
- `DpaTask` 持有所有输入/输出 buffer 的 `Arc` 租约；任务完成前宿主不得复用或释放。
- `RegisteredBuffer` 的 DMA unmap 由注册缓存的 epoch 回收触发：当所有上下文的 `safe_seq` 都超过该注册的最后使用序号时才能 unmap。
- 设备 reset 会使所有 `DpaBuffer`/`RegisteredBuffer` 失效；句柄上的后续操作返回 `DEVICE_FAULT`，不得静默重建。

### 5.4 输出容量协议

```rust
pub struct OutputSizes { pub bytes: [u64; MAX_OUTPUTS] }

impl OpDescriptor {
    /// 对固定尺寸算子直接计算；对变长算子返回上界（is_upper_bound=true）。
    pub fn required_output_bytes(&self) -> Result<(OutputSizes, bool)>;
}
```

- 固定尺寸算子：主机在提交前必须按公式分配（见附录 B），不允许多次试错。
- 变长算子（RLE、字典、Bitpack、Bitmap、Gather 变长列）：主机先发 `FLAG_DRY_RUN`，设备返回精确 `required_bytes`；主机分配后再提交正式描述符。Dry-run 必须 O(N) 且不写任何输出。
- 正式提交若仍 `OUTPUT_TOO_SMALL`（例如并发修改了输入，理论上不应发生），按 `required_bytes` 扩容并重试**一次**；再次失败返回 `Error::internal`。
- 错误完成时 `bytes_written` 全 0，输出内容未定义；主机不得读取。

### 5.5 缓存一致性

- `CachePolicy::Coherent`：设备与 CPU 一致，主机不做额外操作。
- `CachePolicy::SyncOnSubmitAndReap`：运行时在 doorbell 前对输入做 clean，在完成后对输出做 invalidate；同步粒度按 buffer 区间，不做全量 flush。
- 非一致性平台上，`DpaBuffer::as_slice` 只有在对应任务完成后才允许调用；运行时在 debug 构建中用状态机断言这一点。

---

## 6. 执行模型与 4 上下文编排

### 6.1 上下文不是线程

`DpaContext` 是**提交队列 + 完成通道**，不是 CPU 线程绑定的执行体。任何 tokio 任务都可以向任意上下文提交；同一上下文内按 fence 顺序执行，跨上下文无顺序保证。

### 6.2 依赖与 barrier

v1 只支持主机侧依赖：

```rust
// 正确：显式等待上游完成，再提交下游
let sorted = ctx0.submit(&sort_desc).await?;
let gathered = ctx1.submit(&gather_desc).await?;

// 或者保留流水：先 spawn，再按需 join
let t0 = ctx0.spawn(&sort_desc)?;
let t1 = ctx1.spawn(&stats_desc)?;   // 与 t0 无依赖，可并行
let sorted = t0.await_completion().await?;
```

规则：

1. **跨上下文数据依赖必须经过主机 fence**。设备不提供跨队列信号量；不要假设 `ctx0` 的写对 `ctx1` 可见。
2. 每个算子内部不得有全局 barrier；需要全局信息时拆成多阶段（见 6.4）。
3. 同一上下文的多个描述符按提交顺序执行，这是唯一的设备侧顺序保证。

### 6.3 分片与批次

| 参数 | 默认 | 说明 |
|---|---|---|
| 最小下沉行数 | 65,536 | 小于此值直接 CPU，描述符与同步开销不划算 |
| 单描述符最大行数 | 2^32-1 | 排序/分块类的 U32 permutation 限制；统计/前缀和可用 U64 行数 |
| 每上下文在途描述符 | 8 | 双缓冲 + 预取 |
| 输出 buffer 复用 | 是 | 同一 stage 的输出按尺寸分级复用，避免反复分配 |

粗略摊销：描述符约 300–500 B，64K 行的 key buffer 为 256 KiB（u32），描述符开销 < 0.2%。若批次降到 4K 行，描述符与 doorbell 开销会上升到个位数百分比，因此 `min_batch_rows` 是硬门槛。

### 6.4 两阶段 histogram + prefix sum 协议

用于 `RadixPartition`、`RadixSort` 的全局 offset，以及任何“先统计再散射”的算子。

```text
阶段 A（4 上下文并行）
  ctx[i].submit(Histogram{ rows = shard[i], buckets = B })
  → local_hist[i][B]

阶段 B（主机，O(4B)）
  global_hist[b] = Σ local_hist[i][b]
  // 若需要全局稳定顺序，还要按 shard 再拆一层：
  base[i][b] = Σ_{j<i} local_hist[j][b] + exclusive_prefix(global_hist)[b]

阶段 C（4 上下文并行）
  ctx[i].submit(Scatter{ rows = shard[i], offsets = base[i], bucket = b })
  → 输出区间 [global_prefix[b] + base_within_shard, ...)
```

- 阶段 B 在主机完成，数据量只有 `4×B`，不构成瓶颈。
- 稳定性：同一 bucket 内按 `(shard_id, row_id)` 排列，因为 shard 按行序切分且阶段 C 使用稳定局部计数。
- barrier 次数固定为 1（阶段 A 完成 → 阶段 B → 阶段 C），不随批次数增长。
- 若 `B` 很小（≤ 256），阶段 B 也可以在一个上下文上用 `PrefixSum` 完成，减少主机往返。

### 6.5 外部排序编排

```text
扫描流 ──┬─► run0 (ctx0) ─┐
         ├─► run1 (ctx1) ─┼─► 主机 k 路归并调度 ─► 有序流
         ├─► run2 (ctx2) ─┤
         └─► run3 (ctx3) ─┘
```

规则：

1. 主机按内存预算切分 run；每个 run 由单个上下文 `RadixSortByKey` 排序，输出 `(sorted_keys, permutation)`。
2. 若 key 列之外还需要 row_id/row_addr，用 `GatherPermute` 按 permutation 取出窄 payload（训练流只投影 value + row id/addr，见 C3），不要重排整行。
3. run 数 > 4 时，主机做多轮 `MergeSortedRuns`；每轮把相邻 run 两两配对，固定用 4 路并发。
4. 内存不足时主机把 run 写成 Arrow IPC 临时文件（spill），DPA 只处理内存中的 run，不接触文件 IO。
5. 稳定性：全局相等 key 的顺序 = `(run_id, row_id)` 升序，因为 run 按输入行序切分且归并时 run_id 小者优先。降序排序时相等 key 仍按该顺序，不做反转。
6. 多列排序（`order_by` 多列）、浮点 key、变长 key 在 v1 回退 DataFusion；适配层必须在提交前判断，不得让设备返回 `UNSUPPORTED_PARAM` 再回退（避免无谓开销）。

### 6.6 写入 / Compaction 流水线

```text
Ctx0: StatisticsScan（当前列块）
Ctx1: CodecEncode（RLE/Bitpack/Delta，当前列块）
Ctx2: DictionaryEncode（字符串列）或 CodecEncode（下一列块）
Ctx3: DataMove（写回 staging / 输出页）
CPU : zstd/lz4 压缩、页组织、IO
```

- 以列块为单位流水，同一列块内统计必须先于编码；不同列块之间可并行。
- `min_batch_rows` 按列块行数判断；小列块直接走现有 CPU 编码。
- 压缩始终在 CPU；DPA 不接收 zstd 任务。

### 6.7 向量索引流水线

```text
CPU : 采样、FP32 kmeans、PQ 码本训练、scale/zero_point 计算、F32→I16 预缩放
Ctx0..3: QuantizePack → FixedPointArgMin / LutArgMinEncode
         → Histogram → PrefixSum → RadixPartition → Gather → DataMove
```

- 训练永远在 CPU；DPA 只处理“码本/质心已固定”的编码与分配。
- 4 个上下文按向量块并行；分区阶段按 6.4 协议。
- SQ 的浮点输入必须由 CPU 预缩放为 `I16`；若上游没有整数表示，DPA 路径不启用（见 C4）。

### 6.8 故障与降级

| 场景 | 处理 |
|---|---|
| 设备打开失败 | `mode=Opportunistic` 时全局禁用 DPA 并打一次 warning；`Required` 时启动失败 |
| 单算子 `UNSUPPORTED_*` | 当前批次回退 CPU，后续批次仍可尝试（按 op 缓存不支持结果） |
| `OUTPUT_TOO_SMALL` | 扩容重试一次 |
| `OVERFLOW`/`DICT_OVERFLOW` | 当前批次回退 CPU |
| `DEVICE_FAULT`/`TIMEOUT` | 隔离上下文、失败在途任务；若所有上下文都隔离则全局回退 |
| 进程收到取消 | 取消在途任务；已提交的降级为 `CANCELLED` 后在 CPU 重算该批次 |

降级必须是**批次级**的：一个批次要么完整走 DPA，要么完整走 CPU；不得混用部分输出。

### 6.9 确定性检查

- 所有输出 padding 必须清零；`Completion` 不改变输出内容。
- 多上下文结果合并顺序固定为 `context_id` 升序。
- HashAgg 的输出必须按 key 排序后写出；排序比较使用 key 的规范化字节序（见 7.6），不使用设备侧哈希值排序。
- 浮点参与的输出（BQ 的 NaN、-0.0）按 IEEE 位模式定义，不依赖宿主语言比较。

---

## 7. 算子参数规格

下列参数结构均放入描述符 `params` 区，`param_bytes` 等于结构大小（含 padding，且 padding 为零）。结构字段使用 `#[repr(C)]`，新增字段只能追加。

### 7.1 `RadixSortByKey`（0x0010）

```rust
#[repr(C)]
pub struct RadixSortParams {
    pub num_rows: u64,          // 参与排序的行数
    pub key_dtype: u16,         // U8/U16/U32/U64/I8/I16/I32/I64；其他拒绝
    pub key_bits: u8,           // 有效位宽，默认 dtype 位宽
    pub radix_bits: u8,         // 1..=16，默认 8
    pub key_stride: u32,        // 默认 dtype 位宽/8；支持定长多字节 key 的步长
    pub num_payloads: u16,      // 随 permutation 重排的定宽列数，对应 column_plans
    pub reserved: u16,
}
```

输入槽：`[0]=keys`，`[1]=null_mask`（无 NULL 时全零 BufferRef），`[2..]=payload 列`。
输出槽：`[0]=sorted_keys`，`[1]=permutation`（U32），`[2]=partition_offsets`（U32，可为空），`[3..]=sorted_payload`（与输入 payload 一一对应）。

语义：

- 有符号 key 先做符号位翻转（`k ^ (1 << (bits-1))`）转为无符号序；浮点 key 不支持。
- NULL 行不参与 key 排序：先按输入顺序**稳定**地把 NULL 行剥离到前端（`nulls_first`）或后端，再对非 NULL 子集做基数排序，最后拼接。禁止给 NULL 行一个占位 key 让它参与排序——那会让 NULL 行之间按占位值重排，破坏稳定性。
- 非 NULL 子集的 permutation 必须回填原始行号；若输出 `partition_offsets`，按拼接后的最终位置给出（`nulls_first` 时整体加上 `null_count`）。
- 降序：对**每个 key digit** 取反（`radix_mask - digit`）。NULL 行已在排序前剥离，不参与 digit 处理。禁止用最终反转实现降序。
- `partition_offsets`：若输出槽非空，设备在排序完成后再做一次有序 key 的直方图，输出 `2^radix_bits + 1` 个边界；该输出不影响排序结果。不需要分桶时主机传空槽，避免额外 O(N) 扫描。
- `permutation[i]` 是原始行号（0-based）。`num_rows > u32::MAX` 时拒绝，使用 U64 permutation 变体留在后续版本。
- 空输入（`num_rows=0`）返回成功，所有输出长度 0。

输出尺寸：`sorted_keys = N*key_size`、`permutation = 4N`、`partition_offsets = (2^radix_bits+1)*4`（仅非空时）、payload 同输入长度。

错误：`UNSUPPORTED_DTYPE`（浮点/变长/128 位）、`OVERFLOW`（N 超限）、`OUTPUT_TOO_SMALL`。

### 7.2 `MergeSortedRuns`（0x0011）

```rust
#[repr(C)]
pub struct MergeSortedRunsParams {
    pub num_runs: u16,          // 1..=4（设备侧），主机做多轮
    pub key_dtype: u16,
    pub key_bits: u8,
    pub reserved0: u8,
    pub flags: u16,             // 使用描述符 flags 的 NULLS_FIRST/STABLE
    pub run_lens: [u64; 4],     // 各 run 行数
}
```

输入槽：每个 run 依次 `keys`、`payload...`（固定 1 个 key + `num_payloads` 个定宽 payload；变长 payload 不支持）。
输出槽：`[0]=merged_keys`，`[1]=run_ids`（U16[N]），`[2]=row_ids`（U64[N]），`[3..]=merged_payload`。

语义：

- 升序时相等 key 比较 `(run_id, row_id)` 升序；降序时相等 key 仍比较 `(run_id, row_id)` 升序，以保持全局稳定性。
- NULL 行之间视为相等，不比较原始值，仅按 `(run_id, row_id)` 决定顺序；`FLAG_NULLS_FIRST` 只决定 NULL 整体在两端中的哪一端，与升降序无关。
- `run_lens` 之和必须等于所有输入长度之和；设备逐 run 校验。

输出尺寸：`N*key_size + 2N + 8N + payload`。

### 7.3 `RadixPartition`（0x0012）

排序的专门化，用于 IVF shuffle 与任何“按小基数 key 稳定分桶”的场景，避免全排序。

```rust
#[repr(C)]
pub struct RadixPartitionParams {
    pub num_rows: u64,
    pub num_partitions: u32,    // 1..=65536
    pub part_bits: u8,          // 必须满足 1<<part_bits == num_partitions
    pub flags: u8,              // FLAG_STABLE 必须置位
    pub num_payloads: u16,
    pub reserved: u16,
}
```

两阶段协议按 6.4。阶段 A：输入槽 `[0]=part_ids`，输出槽 `[0]=local_hist`（U32[shard][B]）。阶段 C：输入槽 `[0]=part_ids`、`[1]=scatter_offsets`（U64[shard][B]，阶段 B 由主机写好后提交）、`[2..]=payload`；输出槽 `[0]=part_offsets`（U64[B+1]）、`[1..]=重排后的 payload`。

输出尺寸：`(B+1)*8 + N*(payload_width) + 4*N`（若需要 per-row partition id 输出）。

### 7.4 `GatherPermute`（0x0020）

```rust
#[repr(C)]
pub struct GatherParams {
    pub num_rows_out: u64,      // 已知时填写；0 表示由 selection 决定
    pub num_columns: u16,
    pub output_layout: u8,      // 0=PER_COLUMN（v1 仅支持），1=PACKED（保留）
    pub flags: u8,              // 必须含 FLAG_LITTLE_ENDIAN
    pub reserved: u32,
}
```

- `selection` 使用 `DpaSelection`：
  - `All`：输出 = 输入，`num_rows_out = 输入行数`。
  - `Indices`：`addr` 指向 U32/U64 索引数组，`count` 为索引数；`row_base` 加到每个索引。
  - `Bitmap`：`addr` 指向 BITMAP，`count` 为位图字节数；`row_base` 加到展开后的行号。
  - `Ranges`：`addr` 指向 `(u64 start, u64 len)` 数组，`count` 为范围对数。
- `column_plans` 描述每列的 3 个输入/3 个输出槽；定宽列只有 data（可选 validity），变长列必须有 offsets。
- 变长列：输出 `offsets` 为 `N+1` 个 u32/u64（由 `COLUMN_FLAG_OFF64` 选择），`data` 容量由 dry-run 的 `required_bytes` 给出。
- validity：输入有 validity 时，`column_plan.output_validity` 必须非 `0xFFFF`，否则 `INVALID_DESCRIPTOR`；输入无 validity 时输出槽必须为空。
- 零行：成功，输出长度 0；不得写 `offsets[0]` 之外的内容（`offsets[0]=0` 必须写）。

输出尺寸（每列）：

```text
fixed:  N * width
var:    data_total + (N+1) * offset_width + ceil(N/8)   // validity 需要时
indices 数组不输出
```

### 7.5 `StatisticsScan`（0x0001）

```rust
#[repr(C)]
pub struct StatisticsParams {
    pub num_rows: u64,
    pub stats_mask: u32,        // 见下
    pub zone_rows: u64,         // 0=全局一个 zone；Z 由 N 与 zone_rows 推导
    pub hll_precision: u8,      // 必须为 4 以匹配 lance-encoding
    pub reserved: u8,
    pub reserved2: u16,
    pub bitwidth_chunk_rows: u32, // 位宽统计的块大小，默认 1024（匹配 CHUNK_SIZE）
}
```

统计位：

| 位 | 名称 | 输出槽 | 类型 |
|---|---|---|---|
| `0x0001` | `COUNT` | 0 | U64[Z] |
| `0x0002` | `NULL` | 1 | U64[Z] |
| `0x0004` | `MINMAX` | 2,3 | 输入 dtype[Z] |
| `0x0008` | `SUM` | 4 | I64[Z]（仅整数） |
| `0x0010` | `RUN` | 5 | U64[Z] |
| `0x0020` | `BITWIDTH` | 6 | U8[C]，C=ceil(N/bitwidth_chunk_rows) |
| `0x0040` | `MAXLEN` | 7 | U64[Z]（变长） |
| `0x0080` | `DATASIZE` | 8 | U64[Z]（变长） |
| `0x0100` | `CARDINALITY` | 9 | U8[Z × 2^p] |
| `0x0200` | `ZONE_BOUNDS` | 10,11 | 输入 dtype[Z] first/last（RUN 合并用，仅定宽列） |
| 保留 | `FIXED_SIZE` | — | 由主机从 dtype 推导，不占槽 |

语义：

- `zone_rows=0` 时 `Z=1`；否则 `Z = ceil(N/zone_rows)`。空输入 `Z=1`，所有统计为 0（`RUN` 也为 0，与 CPU `run_count` 对齐）。
- `RUN` 按**原始值**比较，忽略 validity（`FLAG_RAW_VALUES` 必须置位），与 `FixedWidthDataBlock::run_count` 一致（C7）。跨 zone 合并：`total = Σ runs[z] - count(z 的 last == z+1 的 first)`；`ZONE_BOUNDS` 提供首尾原始值。
- `BITWIDTH` 与 zone 无关：按 `bitwidth_chunk_rows` 分块，每块 `bits_per_value - leading_zeros(块内原始值按位或)`，忽略 validity；空输入输出 `[0]`。这与 `FixedWidthDataBlock::max_bit_widths` 的 1024 行分块语义一致（[statistics.rs:354](file:///workspace/rust/lance-encoding/src/statistics.rs#L353-L406)）。
- `MINMAX/SUM` 跳过 NULL；`SUM` 只用整数（含日期/时间戳），溢出按 flags 饱和或报 `OVERFLOW`。
- `CARDINALITY` 使用 xxh3-64，`hll_precision=4`；`Z>1` 时每个 zone 独立 HLL，主机不得跨 zone 合并基数（会引入额外误差），需要全局基数时用 `Z=1` 单独跑一次。
- 变长列的 `MAXLEN/DATASIZE` 依赖 offsets；`offsets[0]==0`，最后一元素等于 data 长度。
- 浮点列只允许 `COUNT/NULL`；`MINMAX/SUM/BITWIDTH` 涉及浮点语义，`mode=Opportunistic` 时直接回退 CPU，`Required` 时报 `UNSUPPORTED_DTYPE`。
- `BytePositionEntropy` 不提供（需要 log2），始终 CPU。

输出尺寸：按 `stats_mask` 逐槽计算；`BITWIDTH` 用 `C=ceil(N/bitwidth_chunk_rows)`，其余用 `Z`。未请求的槽必须为空 BufferRef。

### 7.6 `HashAgg` / `GroupSortedKeys`（0x0030 / 0x0031）

```rust
#[repr(C)]
pub struct HashAggParams {
    pub num_rows: u64,
    pub num_keys: u16,          // v1 = 1
    pub key_dtype: u16,         // 定宽整数/日期；BYTES 时仅输出哈希（见下），其余变长拒绝
    pub num_values: u16,
    pub agg_spec_len: u16,      // 必须等于 num_values
    pub key_is_sorted: u8,      // 1=走 GroupSortedKeys
    pub emit_bitmap: u8,
    pub max_groups: u64,        // 0=不限；超限报 OVERFLOW
}
// 紧随 params 之后：agg_spec: u8[num_values]
// 0=COUNT, 1=SUM_I64, 2=MIN, 3=MAX, 4=BITMAP_UNION
```

聚合方式：`COUNT`、`SUM_I64`、`MIN`、`MAX`、`BITMAP_UNION`。输入槽：`[0]=keys`、`[1]=row_ids`（仅 `emit_bitmap=1`）、`[2..]=values`。输出槽：`[0]=unique_keys (G)`、`[1]=group_offsets (U32/G+1)`、`[2..2+num_values)=每个 value 列的聚合结果`、`[next]=bitmap_bytes`、`[next]=bitmap_offsets (U64/G+1)`、`[next]=key_bytes`（仅 `key_dtype=BYTES`）。

语义与约束：

- `key_is_sorted=1` 时（Bitmap 索引主路径，对应 `build_index_map`）：只检测相邻 key 是否相等，不做哈希表；输出 group 顺序就是输入顺序。**这是 Bitmap 索引的推荐形态**（C2）。op `0x0031` 复用同一参数块，要求 `key_is_sorted=1`；op `0x0030` 要求 `key_is_sorted=0`。
- `key_is_sorted=0` 时：每个上下文构建本地开放寻址表，输出本地 group；主机按 key 规范化字节序合并，再按键排序输出，保证确定性。v1 不支持设备侧跨上下文合并。
- 字符串 key：先由设备做 xxh3-64 哈希并把哈希作为 key 输出，主机负责碰撞校验（必要时回退 CPU）；`key_dtype=BYTES` 时 `unique_keys` 输出哈希，另用输出槽 `key_bytes`（BYTES + offsets）供主机建全局字典。
- `BITMAP_UNION`：输入 `row_ids` 为 U64 RowAddr（`fragment_id << 32 | offset`）。设备按 fragment 分组输出标准 Roaring 容器；主机负责组装 `RowAddrTreeMap`（C5），不得让设备直接写 Lance 的序列化格式。
- 空输入：`G=0`，`group_offsets=[0]`。

输出尺寸：`G*key_width + (G+1)*4 + Σ value_width(G) + bitmap_bytes + (G+1)*8`；`G` 由 dry-run 返回。

### 7.7 `PrefixSum`（0x0002）

```rust
#[repr(C)]
pub struct PrefixSumParams {
    pub num_elems: u64,
    pub input_dtype: u16,       // U32/U64/I32/I64/U8/U16
    pub output_dtype: u16,      // 位宽不得小于输入
    pub block_elems: u32,       // 默认 4096
    pub add_total: u8,
    pub reserved: [u8; 3],
}
```

- 两阶段：各上下文算 `block_sums`；主机做 `4 × num_blocks` 的 exclusive scan；广播后再写块内前缀和。
- `out_len = N + (inclusive ? 0 : 1)`；`add_total=1` 时额外用输出槽 1 写一个 U64 标量（总和不塞进 offsets 数组），否则槽 1 必须为空。exclusive 模式下 `offsets[N]` 本身即总和。
- 溢出：默认 `OVERFLOW`；`FLAG_SATURATE` 时饱和到类型最大值。负 delta 只在有符号输入时允许；无符号输入出现负值即参数错误。
- 输出与输入不得 in-place 别名（v1）。

输出尺寸：`out_len * out_width + (add_total ? 8 : 0)`。

### 7.8 `DictionaryEncode`（0x0040）

```rust
#[repr(C)]
pub struct DictionaryParams {
    pub num_rows: u64,
    pub code_width: u8,         // 1/2/4
    pub hash_seed: u64,         // 必须与 Lance 侧一致，v1 固定 xxh3 seed=0
    pub max_dict_size: u32,
    pub values_dtype: u16,      // BYTES 或定宽
    pub has_validity: u8,
    pub reserved: [u8; 5],
}
```

- 输入槽：`[0]=values`，`[1]=offsets`（变长时），`[2]=validity`。
- 输出槽：`[0]=dict_values`，`[1]=dict_offsets`（U32，D+1），`[2]=codes`，`[3]=dict_size`（U32 标量）。
- 字典顺序 = 首次出现顺序；NULL 不分配 code，`codes` 在 NULL 行的值未定义，必须由 validity 区分；`code_width=1` 且 `D>255` 时返回 `DICT_OVERFLOW`（不写任何输出）。
- 哈希：xxh3-64（无种子，与 `lance-encoding` 字典编码一致），线性探测；碰撞必须比较原始字节，不得只比哈希。
- 多上下文：各上下文先建局部字典，主机按 shard 顺序合并为全局字典并生成 remap 表；remap 用 `GatherPermute`（码值作为索引）完成，保证 O(N) 且确定性。
- Dry-run 返回 `D*value_width + (D+1)*4 + N*code_width + 4`。

### 7.9 编码算子（0x0050–0x0052）

**RLE**

```rust
#[repr(C)]
pub struct RleParams { pub num_values: u64, pub dtype: u16, pub min_run: u32, pub reserved: u32 }
```

输出 `run_values`、`run_lengths (U32)`、`run_count (U32 标量)`：输出槽 `[0]=run_values`、`[1]=run_lengths`、`[2]=run_count`。RLE 的 run 值按完整宽度存储（不做 bitpack），由后续页编码决定压缩。RLE 是数据相关分支，但实现为固定流水线（比较-计数-写 run）。`run` 不得跨描述符边界；跨批次的 run 由主机在拼页时合并。

**Bitpack**

```rust
#[repr(C)]
pub struct BitpackParams {
    pub num_values: u64,
    pub bit_width: u8,          // 1..=64
    pub chunk_size: u16,        // 默认 1024
    pub reserved: [u8; 3],
}
```

输出 `packed`、`chunk_bits (U8[num_chunks])`、`num_chunks`：输出槽 `[0]=packed`、`[1]=chunk_bits`、`[2]=num_chunks`。位序必须与 `rust/compression/bitpacking` 一致：LSB-first、字节内低位在前、chunk 内连续、尾 chunk 补零。

**Delta**

```rust
#[repr(C)]
pub struct DeltaParams { pub num_values: u64, pub dtype: u16, pub reserved: u16 }
```

输出 `first_value`（标量）与 `deltas`：输出槽 `[0]=first_value`、`[1]=deltas`。仅接受有序输入；`num_values=0` 时输出空并令 `first_value` 未定义（主机不得读取）。溢出按 flags 处理。

### 7.10 `BitmapBuild` / `BitmapCombine`（0x0060 / 0x0061）

```rust
#[repr(C)]
pub struct BitmapBuildParams {
    pub num_ids: u64,
    pub id_dtype: u16,          // U32/U64；U64 时视为 RowAddr
    pub row_base: u64,
    pub container_mode: u8,     // 0=AUTO, 1=ARRAY, 2=BITMAP, 3=RUN
    pub reserved: [u8; 5],
}

#[repr(C)]
pub struct BitmapCombineParams {
    pub bitmap_a_len: u64,
    pub bitmap_b_len: u64,
    pub op: u8,                 // 0=AND, 1=OR, 2=ANDNOT, 3=XOR
    pub reserved: [u8; 7],
}
```

- 输出是**标准 Roaring portable 格式**的容器序列：`u32 num_fragments`，随后每项 `u32 fragment_id, u32 roaring_len, u8[roaring_len]`，按 `fragment_id` 升序。`roaring_len=0` 表示整 fragment 全选，只允许主机在组装时优化为 `Full`，设备不得输出 0 长度项。
- `U32` 输入视为 `fragment_id=0` 的纯行号；`U64` 输入按 `fragment_id = id >> 32`、`offset = id & 0xFFFF_FFFF` 拆分。主机把容器转成 `RowAddrTreeMap` 的 `RowAddrSelection::Partial`（C5），再按需优化 `Full`。
- `row_base` 只对纯行号模式生效。
- 容器选择阈值必须与 `roaring` crate 的优化结果一致（ARRAY ≤ 4096、稠密用 BITMAP、连续段用 RUN），否则跨平台输出不唯一。
- `BitmapCombine` 只接受设备自己产出的 portable Roaring；输入长度必须精确。空位图输出 `num_containers=0`。
- 删除向量、fragment reuse、prefilter 的位图合并都走此算子；与 `RowAddrMask` 的 allow/block 语义在主机侧转换（[mask.rs:118](file:///workspace/rust/lance-select/src/mask.rs#L118-L148)）。

### 7.11 `FixedPointArgMin` / `LutArgMin`（0x0070–0x0072）

```rust
#[repr(C)]
pub struct FixedPointArgMinParams {
    pub num_vectors: u64,
    pub dim: u32,
    pub num_centroids: u32,
    pub top_k: u8,
    pub metric: u8,             // 0=L2, 1=DOT
    pub input_dtype: u16,       // I8/I16
    pub reserved: u32,
}

#[repr(C)]
pub struct LutArgMinEncodeParams {
    pub num_vectors: u64,
    pub num_subvectors: u32,    // M
    pub sub_dim: u32,           // Ds
    pub num_bits: u8,           // 4/8
    pub metric: u8,
    pub input_dtype: u16,       // I8
    pub reserved: u32,
}

#[repr(C)]
pub struct LutArgMinScanParams {
    pub num_vectors: u64,
    pub num_subvectors: u32,
    pub num_bits: u8,
    pub reserved: [u8; 3],
}
```

约束：

- 输入/输出槽：`FixedPointArgMin` = `[0]=vectors, [1]=centroids` → `[0]=ids, [1]=dists`；`LutArgMinEncode` = `[0]=vectors, [1]=codebooks` → `[0]=codes, [1]=dists`；`LutArgMinScan` = `[0]=lut, [1]=codes` → `[0]=dists`。
- `I8` 的 L2 累加用 `i32`，要求 `dim * 255^2 ≤ i32::MAX`，即 `dim ≤ 33_025`；超出用 I16/I64 变体，`dim` 上限由 `DeviceCaps.max_dim` 再限制。
- `top_k ≤ 16`；输出按 `(distance, id)` 升序去重；距离相同取 id 小者，保证确定性。设备只做候选，FP32 精排由 CPU（或后续 rerank 算子）完成。
- `LutArgMinEncode` 的码本必须由 CPU 训练并量化；`num_bits=4` 时每字节低 nibble 是子向量 `2i`、高 nibble 是 `2i+1`，与 [distance.rs:704](file:///workspace/rust/lance-index/src/vector/pq/distance.rs#L692-L710) 的参考实现一致；`num_bits=8` 时每子向量一字节。码表布局 `[M][2^bits][Ds]`。
- `LutArgMinScan` 的 LUT 为 `i16[M][2^bits]`；累加 `i32`，溢出报 `OVERFLOW`（或由能力声明保证不溢出）。
- 定点精度改变 argmin：PQ 编码用“码字距离差”容差验收（见 9.2），IVF 分配用 `top_k≥2` + CPU 精排。

### 7.12 `QuantizePack`（0x0080–0x0082）

```rust
#[repr(C)]
pub struct QuantizeSqParams {
    pub num_vectors: u64,
    pub dim: u32,
    pub bits: u8,               // 4/8
    pub per_dim: u8,
    pub reserved: u16,
}
// 输入槽：[0]=vectors，[1]=inv_scale（I32[D] 或标量），[2]=zero_point（I32[D] 或标量）
// 输出槽：[0]=codes

#[repr(C)]
pub struct BinarizeParams {
    pub num_vectors: u64,
    pub dim: u32,
    pub mode: u8,               // 0=SIGN, 1=THRESHOLD
    pub reserved: [u8; 3],
    pub threshold_bits: u32,    // F32 位模式；SIGN 模式忽略
}
```

- `QuantizeSQ` 只接受 `I16/I32` 输入。公式为 `q = clamp(((x - zero_point) * inv_scale + (1<<15)) >> 16, 0, max_q)`；`bits=4` 时输出每字节两个码（低 nibble 先）。与 CPU `scale_to_u8` 不要求逐位一致，验收见 9.2。
- `BinarizePack` 输入槽 `[0]=vectors`，输出槽 `[0]=bits`；`RabitPack` 同。两者都直接读 IEEE/整数位模式：`SIGN` 模式取 `is_sign_positive`（+0.0 为 1，NaN 按符号位），每 8 维打包一字节，LSB 是第 0 维，尾部补 0；与 [bq.rs:79](file:///workspace/rust/lance-index/src/vector/bq.rs#L79-L99) 一致。
- `RabitPack` 输入是旋转后的 `I16`，取符号位打包，布局同 `BinarizePack(SIGN)`；旋转本身在 CPU。
- `Threshold` 模式涉及浮点比较，v1 不实现（`UNSUPPORTED_PARAM`），适配层直接回退。

### 7.13 第二批算子占位

| 算子 | 编号 | 关键参数 | v1 状态 |
|---|---|---|---|
| `PostingCodec` | `0x0090` | `block_size`、`codec=PFOR/VARINT/DELTA` | 设计预留，接口复用 `BitpackParams` + `DeltaParams` |
| `HashJoinProbe` | `0x0091` | `build_rows`、`probe_rows`、`output=matches/bitmap` | 设计预留，依赖 `HashAgg` 的哈希表布局 |
| `RowAddrRemap` | `0x0092` | `old_ids`、`new_ids`、`layout` | 可由 `GatherPermute` + `PrefixSum` 组合，无需独立算子 |
| `BloomBuild` | `0x0093` | `num_blocks`、`hashes`、`xxh64_seed=0` | 复用 `Sbbf` 的 XxHash64 与块布局，待评估 |

---

## 8. Lance 接入点

### 8.1 接入原则

1. 适配层只做“格式转换 + 调用 + 校验”，不在 Lance 业务逻辑里散落 FFI。
2. 所有接入点必须有 CPU 回退；关闭 `dpa` feature 时编译产物与当前行为逐位一致。
3. DPA 结果进入现有数据结构（`DataBlock` 统计、`RowAddrTreeMap`、Arrow `Array`），下游代码无需感知后端。
4. 任何接入点都不得改变持久化格式；DPA 只替换计算，不替换编码布局。

### 8.2 接入点总表

| 接入点 | 模块 | 现有函数 | DPA 算子 | 回退条件 |
|---|---|---|---|---|
| 编码统计 | `lance-encoding` | `DataBlock::compute_stat` / `get_stat` | `StatisticsScan` | 浮点 min/max、entropy、128 位 |
| 编码选择 | `lance-encoding` | `compression.rs` 的 `run_count/bit_width/data_size` 消费 | `StatisticsScan` | 同上 |
| RLE/Bitpack/Delta | `lance-encoding` | `encodings/physical/{rle,bitpacking}.rs` | `RleEncode` 等 | 变长/不支持 dtype |
| 训练排序 | `lance` | `scan_training_data` 的 `order_by`（[:203](file:///workspace/rust/lance/src/index/scalar.rs#L203-L207)） | `RadixSortByKey` + `MergeSortedRuns` | 多列/浮点 key |
| Bitmap 分组 | `lance-index` | `build_index_map`（[:2203](file:///workspace/rust/lance-index/src/scalar/bitmap.rs#L2203-L2265)） | `GroupSortedKeys` + `BitmapBuild` | 字符串 key 碰撞 |
| Bitmap 合并 | `lance-index` | `merge_segments` 位图并集 | `BitmapCombine` | 含 `Full` 容器的混合输入 |
| IVF shuffle | `lance-index` | `sort_to_indices` / `shuffle_to_partitions`（[shuffler.rs:22](file:///workspace/rust/lance-index/src/vector/ivf/shuffler.rs#L22)、[:655](file:///workspace/rust/lance-index/src/vector/ivf/shuffler.rs#L655)） | `Histogram` + `PrefixSum` + `RadixPartition` | 多列/非 u32 分区键 |
| PQ 编码 | `lance-index` | PQ 构建/编码 | `LutArgMinEncode` | 码本未量化 |
| SQ/BQ | `lance-index` | `scale_to_u8` / `binary_quantization` | `QuantizeSQ` / `BinarizePack` | 浮点输入 |
| Gather/Take | `lance` | `batch::take_batches`（[take.rs:420](file:///workspace/rust/lance/src/io/exec/take.rs#L420)） | `GatherPermute` | View/BinaryView/Blob |
| Compaction remap | `lance` | `optimize/remapping.rs` | `GatherPermute` + `RowAddrRemap` 组合 | — |

### 8.3 统计与编码接入

```rust
impl FixedWidthDataBlock {
    fn compute_stat_with_backend(&mut self, backend: &dyn StatBackend) -> Result<()> {
        let Some(dpa) = backend.dpa() else {
            return self.compute_stat();
        };
        if !dpa.supports(self.bits_per_value, Stat::BitWidth) {
            return self.compute_stat();
        }
        // 一次描述符同时算 DataSize/BitWidth/MaxLength/NullCount/RunCount
        let stats = dpa.scan_statistics(self)?;
        self.block_info.write().extend(stats);
        Ok(())
    }
}
```

- `compute_stat` 是构造 `DataBlock` 时的热路径；小 buffer（< `min_batch_rows`）直接 CPU。
- `Cardinality` 与 `RunCount` 是 lazy 的（[statistics.rs:97](file:///workspace/rust/lance-encoding/src/statistics.rs#L97-L100)），DPA 在 `get_stat` 首次调用时计算并缓存，避免无谓扫描。
- 统计结果必须写入原有 `block_info`，键仍是 `Stat` 枚举；下游 `compression.rs` 不改。

### 8.4 训练排序接入

新增流适配器，不修改 DataFusion 计划：

```rust
pub struct DpaExternalSortStream {
    input: SendableRecordBatchStream,
    key_column: String,
    payload_columns: Vec<String>,   // training 场景通常只有 row_id/row_addr
    runtime: Arc<DpaRuntime>,
    spill_dir: PathBuf,
    memory_budget: u64,
}
```

行为：

1. 消费扫描流，按预算切成 run；每个 run 用 4 个上下文排序。
2. 排序输出 `(sorted_keys, permutation)`；用 `GatherPermute` 取出 payload 列，组成有序 `RecordBatch`。
3. run 数 > 4 时做多轮归并；内存不足的 run 写 Arrow IPC。
4. 输出 schema 与输入一致；调用方（`lance-index` 的标量构建器）无需改动。
5. 仅当 `TrainingOrdering::Values`、单列 key、定宽整数/日期时启用；否则走原 `order_by`（C3）。
6. 接入方式：在 `scan_training_data` 中分支——DPA 可用时**不**设置 `scan.order_by`，把未排序流交给 `DpaExternalSortStream`；否则保持现有 `order_by` + spilling 路径。两条路径的输出 schema、NULL 顺序和稳定性必须一致。

### 8.5 Bitmap 索引接入

- `build_index_map` 的输入流本就有序；适配层把每个 batch 的 value + row_addr 交给 `GroupSortedKeys`，输出 `(group_keys, group_row_bitmaps)`。
- 同一 key 可能跨 batch：设备只保证 batch 内相邻 key 分组，主机必须沿用 `build_index_map` 的 `current_key` 逻辑合并跨 batch 的 run，不得把同一 key 写成多个条目。
- 主机把 bitmap 容器组装成 `RowAddrTreeMap`，再调用现有 `BitmapBatchWriter::emit`（[bitmap.rs:1433](file:///workspace/rust/lance-index/src/scalar/bitmap.rs#L1433)）写盘；序列化格式不变。
- 字符串 key：设备只输出 xxh3 哈希与 group 边界；主机对哈希碰撞组做精确比较，必要时该组回退 CPU。

### 8.6 向量接入

- `FixedPointArgMin`：只替换 `compute_partitions` 的候选阶段；输出 `top_k≥2` 候选，CPU 用 FP32 质心精排，保证分区质量。
- `LutArgMinEncode`：码本由 CPU 训练并量化为 `I8`；DPA 输出 codes。`num_bits=4` 的 nibble 顺序必须与 `pq/distance.rs` 参考实现一致。
- `QuantizeSQ`：仅在输入已经是 `I16/I32` 时启用；`F32` 输入由 CPU 先转 `I16`（这一步的浮点开销是 O(N·D)，DPA 只省下 clamp/打包的整数部分，收益有限，列为第三批）。
- `BinarizePack`：`SIGN` 模式是纯位操作，是量化链路里最适合 DPA 的；`THRESHOLD` 不实现。
- 所有向量算子的验收都必须包含 recall（≥0.5）与 partition balance，而不只是“算子能跑”。

### 8.7 会话配置

```rust
// lance::session::Session 上的新增可选配置
let session = Session::default().with_dpa(DpaConfig {
    mode: DpaMode::Opportunistic,
    num_contexts: 4,
    min_batch_rows: 65_536,
    ..Default::default()
});
```

- 未显式配置时读取环境变量 `LANCE_DPA_MODE`（`off|opportunistic|required`）与 `LANCE_DPA_DEVICE`；默认 `off`，避免无意启用。
- `DpaRuntime` 是进程级单例；不同 `Session` 共享设备，但 `mode` 可按会话关闭（`Off` 时不提交任何描述符）。

### 8.8 指标

| 指标 | 类型 | 标签 |
|---|---|---|
| `dpa_ops_total` | counter | `op`, `ctx`, `status` |
| `dpa_bytes_read/written` | counter | `op` |
| `dpa_staged_bytes` | counter | `reason`（对齐/offset/view） |
| `dpa_fallback_total` | counter | `op`, `reason` |
| `dpa_op_duration_seconds` | histogram | `op`, `rows` 分桶 |
| `dpa_inflight` | gauge | `ctx` |
| `dpa_device_faults_total` | counter | `code` |

回退日志按 `(op, reason)` 去重，每个进程只打一次 `warn`，避免刷屏。

---

## 9. 测试与验收

### 9.1 Mock 后端与差分测试

`mock` feature 用 CPU 实现同一 ABI；所有测试默认跑 `mock://`，硬件测试用 `--features hardware` 重跑同一套向量。

| 算子 | 参考实现 |
|---|---|
| `RadixSortByKey` | `arrow::compute::sort_to_indices`（`SortOptions{descending, nulls_first}`）+ 自写稳定性校验 |
| `MergeSortedRuns` | 逐元素 `k` 路归并；与 Arrow `SortPreservingMerge` 对比 |
| `GatherPermute` | `arrow::compute::take` / `batch::take_batches` |
| `StatisticsScan` | `FixedWidthDataBlock`/`VariableWidthBlock` 的现有统计函数 |
| `PrefixSum` | 标量循环 |
| `DictionaryEncode` | `dict_encode_variable_width` 的语义（字典/码值分别比较） |
| `HashAgg`/`GroupSortedKeys` | `BTreeMap` 分组 + `RowAddrTreeMap` |
| `RleEncode`/`BitpackEncode`/`DeltaEncode` | 现有 physical encoder 的参考解码往返 |
| `BitmapBuild`/`Combine` | `roaring` crate 的集合运算与序列化 |
| `FixedPointArgMin`/`LutArgMin` | FP64 精确距离 + 暴力 top-k；PQ 距离参考 `compute_pq_distance` |
| `QuantizeSQ`/`BinarizePack` | `scale_to_u8` / `binary_quantization`（容差比较） |

### 9.2 边界用例（每个算子必须覆盖）

- 空输入（N=0）、N=1、N=2、全部相同 key、全部 NULL、NULL 与非 NULL 交错。
- 排序：稳定/不稳定、升/降序、`nulls_first` 两种、相等 key 大量重复、`u32` 边界。
- 位图：fragment 边界（offset 0 / 0xFFFF_FFFF）、稀疏/稠密、跨容器、空 fragment、`Full` 优化路径。
- 变长：空字符串、长度 0 与 1 的交替、offsets 超过 4 GiB 的 `OFF64` 路径。
- 编码：跨批次 run、尾 chunk 不满、`bit_width=1/64`、delta 负值。
- 字典：`D=255/256/65535`、哈希碰撞构造、NULL 行。
- 向量：`dim` 非 8/64 倍数、`top_k > K`、NaN/±0.0（BQ）、PQ `num_bits=4` 的奇偶子向量。
- 溢出：`u32` 前缀和溢出、`i32` 距离溢出、`SUM_I64` 溢出。

### 9.3 集成回归

按仓库测试规范，接入点必须覆盖：

- 多 fragment、删除位图、fragment reuse、多索引 segment 合并。
- 同一数据集分别以 CPU/DPA 构建索引，比较：索引可读、检索结果集合一致（向量索引比较 recall）、`index_map` 键集合一致。
- `Session` 关闭 DPA 与开启 DPA 的持久化文件字节一致（除文件元数据时间戳外）。
- Arrow ordering 契约：DPA 排序的 NULL/浮点/字符串顺序必须通过 `rust/lance/tests/arrow_ordering.rs` 的同类 fixture（v1 只覆盖整数，但 fixture 要显式声明不支持的类型）。

### 9.4 性能验收

不设拍脑袋的加速比，按以下方法验收：

1. 同一数据集、同一构建参数，分别跑 `mode=off` 与 `mode=opportunistic`，记录 `dpa_op_duration`、端到端索引构建时间、CPU 利用率、能耗。
2. 描述符开销：64K 行批次下，`dpa_ops_total` 的提交耗时占端到端 < 5%；4K 行批次必须被 `min_batch_rows` 拦住（指标验证）。
3. 回退率：在声明的支持矩阵内，`dpa_fallback_total=0`；支持矩阵外不统计。
4. 无回归：`mode=off` 与未编译 `dpa` feature 的端到端性能差异 < 2%。

### 9.5 故障注入

Mock 后端支持按概率/序号注入：`OUTPUT_TOO_SMALL`、`OVERFLOW`、`DEVICE_FAULT`、超时、部分完成。验证：

- `OUTPUT_TOO_SMALL` 恰好重试一次且结果正确。
- `DEVICE_FAULT` 后上下文隔离、在途任务全部失败、整批 CPU 重算。
- 取消后不得泄漏 buffer 租约（用 `Arc::strong_count` 断言）。
- 设备 reset 后旧句柄返回 `DEVICE_FAULT`，不会静默复用。

---

## 10. 落地阶段与退出条件

| 阶段 | 内容 | 退出条件 |
|---|---|---|
| M0 | `dpa-sys` ABI、`lance-dpa` 运行时、Mock 后端、描述符校验、故障注入 | 所有算子空实现通过 ABI 校验测试；Mock 可跑通一个 64K 行排序 |
| M1 | `StatisticsScan`、`PrefixSum`、`GatherPermute`、`BitmapBuild/Combine` | 差分测试全绿；编码统计接入后索引构建结果与 CPU 一致 |
| M2 | `RadixSortByKey`、`MergeSortedRuns`、`RadixPartition`、`GroupSortedKeys`；训练排序流与 Bitmap 索引接入 | 单列标量索引构建端到端通过；多列/浮点自动回退；确定性测试 100 次字节一致 |
| M3 | `DictionaryEncode`、`RleEncode`、`BitpackEncode`、`DeltaEncode`；编码接入 | 写入/Compaction 产物与 CPU 逐字节一致；字典溢出/碰撞回退正确 |
| M4 | `FixedPointArgMin`、`LutArgMinEncode/Scan`、`BinarizePack`；SQ 视收益评估 | 向量索引 recall ≥ 0.5、partition balance 达标；PQ 编码误差在容差内 |

每阶段都必须同时交付：Mock 测试、硬件冒烟、指标、回退路径测试。没有回退路径的算子不得合入。

---

## 11. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 定点精度改变 argmin | 分区质量下降、recall 降低 | `top_k≥2` + CPU 精排；PQ 用码字误差容差验收 |
| 哈希不一致 | 字典/布隆/基数结果与 CPU 路径不同，编码选择漂移 | 统一 xxh3-64、seed=0；HLL 精度固定 4；碰撞比较原始字节 |
| 描述符校验遗漏 | 设备越界写、静默数据损坏 | 主机 + 设备双重校验；`strict` CI；fuzz 描述符 |
| 变长输出容量 | 反复 dry-run 或截断 | 强制 dry-run 精确尺寸；禁止截断；重试一次上限 |
| barrier 开销 | 小批次被同步吃掉 | `min_batch_rows` 门槛；两阶段协议固定 1 次 barrier |
| 非一致性平台 | 读到旧数据/丢写 | `CachePolicy` + buffer 状态机；硬件验收必须覆盖 |
| 设备 reset | 在途任务全失败 | 上下文隔离；批次级 CPU 重算；不自动重建句柄 |
| 确定性 | 同一输入不同输出，索引不可复现 | 清零 padding、固定合并顺序、按 key 排序输出、tie-break 固定 |
| 多列排序/浮点 key | 语义复杂，易与 Arrow 不一致 | v1 明确不支持，适配层前置判断回退 |
| SQ 浮点输入 | 无 FPU 无法复现 | 只接受预量化整数；浮点路径保留 CPU |

---

## 附录 A：C ABI 头文件（节选）

```c
#define DPA_MAGIC 0x4C445041u
#define DPA_ABI_MAJOR 1
#define DPA_ABI_MINOR 0
#define DPA_MAX_INPUTS 64
#define DPA_MAX_OUTPUTS 64
#define DPA_MAX_COLUMN_PLANS 64
#define DPA_MAX_PARAM_BYTES 1024

typedef struct __attribute__((aligned(8))) {
    uint32_t magic;
    uint16_t abi_major;
    uint16_t abi_minor;
    uint16_t op;
    uint16_t op_version;
    uint32_t flags;
    uint32_t descriptor_bytes;
    uint16_t num_inputs;
    uint16_t num_outputs;
    uint8_t  selection_kind;
    uint8_t  reserved0;
    uint16_t param_bytes;
    uint16_t num_column_plans;
    uint16_t padding;
    uint64_t seq;
    uint64_t user_token;
    uint64_t reserved1;
    uint64_t reserved2;
} dpa_op_header;   /* 64 bytes */

typedef struct {
    uint64_t addr;
    uint64_t len_bytes;
    uint64_t capacity_bytes;
    uint64_t elem_count;
    uint16_t dtype;
    uint16_t flags;
    uint32_t reserved;
} dpa_buffer_ref;  /* 40 bytes */

typedef struct {
    uint16_t kind;
    uint16_t dtype;
    uint32_t reserved;
    uint64_t addr;
    uint64_t row_base;
    uint64_t count;
} dpa_selection;   /* 32 bytes */

typedef struct {
    uint16_t input_data;
    uint16_t input_offsets;
    uint16_t input_validity;
    uint16_t output_data;
    uint16_t output_offsets;
    uint16_t output_validity;
    uint16_t flags;
    uint16_t reserved;
} dpa_column_plan; /* 16 bytes */

typedef struct {
    uint32_t code;
    uint32_t fault_offset;
    uint64_t bytes_written[DPA_MAX_OUTPUTS];
    uint64_t required_bytes[DPA_MAX_OUTPUTS];
} dpa_completion;  /* 1032 bytes */
```

## 附录 B：输出尺寸公式速查

| 算子 | 输出 | 公式 |
|---|---|---|
| `StatisticsScan` | 各槽 | `Z * width`，`BITWIDTH` 为 `C * 1`（见 7.5） |
| `PrefixSum` | offsets | `(N 或 N+1) * out_width + (add_total?8:0)` |
| `RadixSortByKey` | keys/perm/offsets | `N*W + 4N + (2^r+1)*4` |
| `MergeSortedRuns` | keys/run/row/payload | `N*W + 2N + 8N + Σpayload` |
| `RadixPartition` | offsets/payload | `(B+1)*8 + N*payload_width` |
| `GatherPermute` | 每列 | 定宽 `N*W`；变长 `data_total + (N+1)*off_w + ceil(N/8)` |
| `HashAgg` | 各槽 | `G*W + (G+1)*4 + Σvalue + bitmap_bytes + (G+1)*8` |
| `DictionaryEncode` | 各槽 | `D*V + (D+1)*4 + N*code_w + 8` |
| `RleEncode` | 三槽 | `≤ N*V + 4N + 4`（dry-run 精确） |
| `BitpackEncode` | packed/bits | `Σ ceil(chunk_len*bits/8) + num_chunks + 4` |
| `DeltaEncode` | first/deltas | `V + (N-1)*V` |
| `BitmapBuild` | 容器 | dry-run 精确；上界 `4 + 8*C + 8N` |
| `FixedPointArgMin` | ids/dists | `N*top_k*(4 + 4 或 8)` |
| `Lut*` | codes/dists | `N*M（4bit 时 ceil/2） + 4N` |
| `QuantizeSQ` | codes | `N*D（4bit 时 ceil(N*D/2)）` |
| `Binarize/Rabit` | bits | `N * ceil(D/8)` |

## 附录 C：与前置文档的章节映射

| 前置文档章节 | 本文补充 |
|---|---|
| 3.2 算子排序 | 不改变结论；补充 C2 的 `GroupSortedKeys` 与 7.3 的 `RadixPartition` |
| 4.0 通用数据模型 | 4.2 给出可落地的 ABI 结构、`DpaColumnPlan`、容量字段 |
| 4.1–4.10 算子输入输出/伪码 | 7.1–7.12 给出参数块、输出尺寸、错误码、确定性规则、接入点 |
| 5 其余算子 | 7.13 给出编号与状态，不展开 |
| 7 4 并发编排 | 6.4–6.7 给出两阶段协议、稳定性规则、流水线模板 |
| 9 风险与验证 | 9.1–9.5 给出 Mock 差分、边界矩阵、故障注入和验收门槛 |
