// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! On-demand sector reads, an evictable page cache, and beam search.
//!
//! Search depends on [`SectorSource`], not on a file scheduler. A memory
//! buffer and a Lance global-buffer reader are both sources.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use futures::FutureExt;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

use super::NodeId;
use super::layout::{self, NodeRef, SECTOR_LEN, encode_node};
use super::params::DiskannPageOrder;
use super::reorder;
use crate::vector::graph::{OrderedFloat, OrderedNode};

/// Default number of frontier nodes expanded before the next distance update.
pub const DEFAULT_BEAM_WIDTH: usize = 4;

/// Upper bound of one partition's page cache.
pub const PAGE_CACHE_BUDGET_BYTES: usize = 8 << 20;

/// Where a persisted sector image lives in an index file's global buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskPlacement {
    pub sector_buffer_base: u32,
    pub num_sectors: u32,
    pub entry_point: NodeId,
    pub node_len: u32,
    pub nodes_per_sector: u32,
    pub max_degree: u32,
    pub code_len: u32,
    pub num_nodes: u32,
}

/// Packed sectors. `new_to_old` exists only while the image is still in memory
/// so a float graph can score build-order rows. It is not written to the file.
#[derive(Debug, Clone)]
pub struct DiskSectorImage {
    pub bytes: Bytes,
    pub row_ids: Vec<u64>,
    pub new_to_old: Vec<NodeId>,
    pub entry_point: NodeId,
    pub node_len: u32,
    pub nodes_per_sector: u32,
    pub max_degree: u32,
    pub code_len: u32,
    pub num_nodes: u32,
}

impl DeepSizeOf for DiskSectorImage {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.bytes.len() + self.row_ids.len() * 8 + self.new_to_old.len() * 4
    }
}

/// Reads sector bytes for packed disk graphs.
///
/// The returned [`Bytes`] may be a zero-copy view into an I/O buffer, so
/// implementations must keep the backing memory alive as long as the `Bytes`
/// they hand out.
#[async_trait]
pub trait SectorSource: Send + Sync {
    /// Read exactly one 4KB sector.
    async fn read_sector(&self, sector_id: u32) -> Result<Bytes>;

    /// Read several sectors with one request.
    ///
    /// `sector_ids` must be sorted ascending and unique. Implementations
    /// SHOULD coalesce adjacent sectors into fewer, larger reads; the default
    /// issues all reads concurrently and returns one [`Bytes`] per id, in the
    /// same order.
    async fn read_sectors(&self, sector_ids: &[u32]) -> Result<Vec<Bytes>> {
        let futures: Vec<_> = sector_ids.iter().map(|&id| self.read_sector(id)).collect();
        futures::future::try_join_all(futures).await
    }
}

/// Sector bytes already resident in memory.
pub struct MemorySectorSource {
    bytes: Bytes,
}

impl MemorySectorSource {
    pub fn new(bytes: impl Into<Bytes>) -> Self {
        Self {
            bytes: bytes.into(),
        }
    }
}

#[async_trait]
impl SectorSource for MemorySectorSource {
    async fn read_sector(&self, sector_id: u32) -> Result<Bytes> {
        let start = sector_id as usize * SECTOR_LEN;
        let end = start + SECTOR_LEN;
        if end > self.bytes.len() {
            return Err(Error::invalid_input(format!(
                "sector {sector_id} is outside an image of {} bytes",
                self.bytes.len()
            )));
        }
        Ok(self.bytes.slice(start..end))
    }
}

/// Counts sector reads. The cache sits in front of this, so a hit does not
/// increment the counter.
pub struct CountingSectorSource<S> {
    inner: S,
    pub reads: std::sync::atomic::AtomicU32,
}

impl<S> CountingSectorSource<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            reads: std::sync::atomic::AtomicU32::new(0),
        }
    }

    pub fn reads(&self) -> u32 {
        self.reads.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[async_trait]
impl<S: SectorSource> SectorSource for CountingSectorSource<S> {
    async fn read_sector(&self, sector_id: u32) -> Result<Bytes> {
        self.reads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.read_sector(sector_id).await
    }

    async fn read_sectors(&self, sector_ids: &[u32]) -> Result<Vec<Bytes>> {
        self.reads.fetch_add(
            sector_ids.len() as u32,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.inner.read_sectors(sector_ids).await
    }
}

/// One 4KB sector whose bytes can be read in place.
///
/// Node records hold `u32` neighbor slots that are cast in place, so the page
/// must be at least 4-byte aligned. When the source bytes are already aligned
/// they are kept as a zero-copy [`Bytes`] view; otherwise they are copied once
/// into an aligned page.
#[derive(Clone)]
pub struct Sector {
    repr: SectorRepr,
}

#[derive(Clone)]
enum SectorRepr {
    /// Source-owned bytes; alignment was checked at construction.
    View(Bytes),
    /// Owned copy for the rare unaligned source buffer.
    Owned(Box<AlignedSector>),
}

#[derive(Clone)]
#[repr(align(8))]
struct AlignedSector([u8; SECTOR_LEN]);

impl Sector {
    /// Wrap `bytes` (exactly [`SECTOR_LEN`]) without copying when the pointer
    /// is 8-byte aligned.
    pub fn from_bytes(bytes: Bytes) -> Result<Self> {
        if bytes.len() != SECTOR_LEN {
            return Err(Error::index(format!(
                "sector len {} != {SECTOR_LEN}",
                bytes.len()
            )));
        }
        if (bytes.as_ptr() as usize).is_multiple_of(8) {
            return Ok(Self {
                repr: SectorRepr::View(bytes),
            });
        }
        let mut page = Box::new(AlignedSector([0; SECTOR_LEN]));
        page.0.copy_from_slice(&bytes);
        Ok(Self {
            repr: SectorRepr::Owned(page),
        })
    }

    /// Borrow the raw page.
    pub fn bytes(&self) -> &[u8] {
        match &self.repr {
            SectorRepr::View(bytes) => bytes,
            SectorRepr::Owned(page) => &page.0,
        }
    }
}

impl std::fmt::Debug for Sector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sector").field("len", &SECTOR_LEN).finish()
    }
}

/// Page cache for one disk partition.
///
/// The budget is a maximum page count. An empty cache occupies no pages, and
/// a page is stored only after it is read. The pinned page (the entry point's
/// sector) is not evicted.
pub struct PageCache {
    capacity: usize,
    map: HashMap<u32, Arc<Sector>>,
    lru: VecDeque<u32>,
    pinned: HashSet<u32>,
}

impl PageCache {
    /// Cache that holds at most `budget_bytes / 4096` pages, and at least one.
    pub fn new(budget_bytes: usize) -> Self {
        Self::with_page_capacity((budget_bytes / SECTOR_LEN).max(1))
    }

    /// Cache that holds at most `pages` pages.
    pub fn with_page_capacity(pages: usize) -> Self {
        Self {
            capacity: pages.max(1),
            map: HashMap::new(),
            lru: VecDeque::new(),
            pinned: HashSet::new(),
        }
    }

    /// Keep `page_id` resident when the cache is over budget.
    pub fn pin(&mut self, page_id: u32) {
        self.pinned.insert(page_id);
    }

    /// Borrow a cached page and mark it recently used.
    pub fn get(&mut self, page_id: u32) -> Option<Arc<Sector>> {
        let page = self.map.get(&page_id)?.clone();
        self.touch(page_id);
        Some(page)
    }

    /// Insert `page`. If `page_id` is already cached, the existing page is kept.
    pub fn insert(&mut self, page_id: u32, page: Arc<Sector>) -> Arc<Sector> {
        if self.map.contains_key(&page_id) {
            self.touch(page_id);
            return self.map.get(&page_id).expect("page was just found").clone();
        }
        self.evict_until_room();
        self.map.insert(page_id, page.clone());
        self.lru.push_back(page_id);
        page
    }

    /// Whether `page_id` is resident.
    pub fn contains(&self, page_id: u32) -> bool {
        self.map.contains_key(&page_id)
    }

    /// Number of resident pages.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether the cache holds no pages.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn touch(&mut self, page_id: u32) {
        if let Some(pos) = self.lru.iter().position(|id| *id == page_id) {
            self.lru.remove(pos);
        }
        self.lru.push_back(page_id);
    }

    fn evict_until_room(&mut self) {
        while self.map.len() >= self.capacity {
            let Some(victim) = self
                .lru
                .iter()
                .copied()
                .find(|id| !self.pinned.contains(id) && self.map.contains_key(id))
            else {
                break;
            };
            if let Some(pos) = self.lru.iter().position(|id| *id == victim) {
                self.lru.remove(pos);
            }
            self.map.remove(&victim);
        }
    }
}

/// Pack an in-memory adjacency list into 4KB sectors.
///
/// `codes` is either empty (no inline payload) or one blob per old node, all
/// the same length. `row_ids[old_id]` is the dataset row id.
pub fn pack_disk_graph(
    neighbors: &[Vec<NodeId>],
    entry: NodeId,
    codes: &[Vec<u8>],
    row_ids: &[u64],
    max_degree: usize,
    page_order: DiskannPageOrder,
) -> Result<DiskSectorImage> {
    let n = neighbors.len();
    if row_ids.len() != n {
        return Err(Error::invalid_input(format!(
            "row_ids len {} != graph len {n}",
            row_ids.len()
        )));
    }
    let code_len = if codes.is_empty() {
        0
    } else if codes.len() != n {
        return Err(Error::invalid_input(format!(
            "codes len {} != graph len {n}",
            codes.len()
        )));
    } else {
        let len = codes[0].len();
        if codes.iter().any(|code| code.len() != len) {
            return Err(Error::invalid_input(
                "every node code must have the same length".to_string(),
            ));
        }
        len
    };
    let record_len = layout::node_len(max_degree, code_len)?;
    let per_sector = layout::nodes_per_sector(record_len)?;
    let fill = match page_order {
        DiskannPageOrder::Identity => reorder::identity_order(n, entry)?,
        DiskannPageOrder::NeighborFirst => reorder::page_fill(neighbors, entry, per_sector)?,
    };
    let mapped = reorder::remap_neighbors(neighbors, &fill)?;
    let row_ids = reorder::permute_by_new_id(row_ids, &fill.new_to_old)?;
    let codes = if code_len == 0 {
        vec![Vec::new(); n]
    } else {
        reorder::permute_by_new_id(codes, &fill.new_to_old)?
    };

    let mut encoded = Vec::with_capacity(n);
    for ((neighbors, code), row_id) in mapped.into_iter().zip(codes).zip(row_ids.iter().copied()) {
        let mut record = vec![0u8; record_len];
        encode_node(max_degree, &neighbors, row_id, &code, &mut record)?;
        encoded.push(record);
    }
    let bytes = pack_sectors(&encoded, per_sector);
    Ok(DiskSectorImage {
        bytes: bytes.into(),
        row_ids,
        new_to_old: fill.new_to_old,
        entry_point: fill.entry_point,
        node_len: record_len as u32,
        nodes_per_sector: per_sector as u32,
        max_degree: max_degree as u32,
        code_len: code_len as u32,
        num_nodes: n as u32,
    })
}

/// Write encoded nodes into 4096-byte sectors. The last sector is zero-padded.
pub fn pack_sectors(nodes: &[Vec<u8>], nodes_per_sector: usize) -> Vec<u8> {
    if nodes.is_empty() {
        return Vec::new();
    }
    let num_sectors = nodes.len().div_ceil(nodes_per_sector);
    let mut bytes = vec![0u8; num_sectors * SECTOR_LEN];
    for (id, record) in nodes.iter().enumerate() {
        let sector = id / nodes_per_sector;
        let slot = id % nodes_per_sector;
        let start = sector * SECTOR_LEN + slot * record.len();
        bytes[start..start + record.len()].copy_from_slice(record);
    }
    bytes
}

/// View the node at `slot` inside a cached page.
pub fn node_in_sector<'a>(
    sector: &'a [u8],
    slot: usize,
    node_len: usize,
    max_degree: usize,
    code_len: usize,
) -> Result<NodeRef<'a>> {
    NodeRef::in_sector(sector, slot, node_len, max_degree, code_len)
}

/// Best-first search over packed sectors.
///
/// Returned ids are packed node ids. Row ids for those nodes live in
/// [`DiskSectorImage::row_ids`] during a build and in the auxiliary row-id
/// column after the index is written.
#[allow(clippy::too_many_arguments)]
pub async fn disk_search(
    source: &dyn SectorSource,
    cache: &mut PageCache,
    image: &DiskSectorImage,
    l_search: usize,
    beam_width: usize,
    mut distance: impl FnMut(NodeId) -> f32,
    mut accept: impl FnMut(NodeId) -> bool,
) -> Result<Vec<OrderedNode>> {
    if beam_width == 0 {
        return Err(Error::invalid_input(
            "beam_width must be at least 1".to_string(),
        ));
    }
    if l_search == 0 || image.num_nodes == 0 {
        return Ok(Vec::new());
    }
    if image.entry_point >= image.num_nodes {
        return Err(Error::index(format!(
            "disk entry_point {} is outside num_nodes {}",
            image.entry_point, image.num_nodes
        )));
    }

    let (entry_page, _) = layout::sector_slot(image.entry_point, image.nodes_per_sector as usize)?;
    cache.pin(entry_page);
    let mut candidates: BinaryHeap<Reverse<OrderedNode>> = BinaryHeap::new();
    let mut results: BinaryHeap<OrderedNode> = BinaryHeap::new();
    let mut visited = vec![false; image.num_nodes as usize];

    let entry_page_bytes = load_page(source, cache, image, image.entry_point).await?;
    let _entry = node_in_sector(
        entry_page_bytes.bytes(),
        image.entry_point as usize % image.nodes_per_sector as usize,
        image.node_len as usize,
        image.max_degree as usize,
        image.code_len as usize,
    )?;
    let entry_dist: OrderedFloat = distance(image.entry_point).into();
    visited[image.entry_point as usize] = true;
    let entry_node = OrderedNode::new(image.entry_point, entry_dist);
    candidates.push(Reverse(entry_node.clone()));
    if accept(image.entry_point) {
        push_result(&mut results, entry_node, l_search);
    }

    while candidates.peek().is_some() {
        let mut beam = Vec::with_capacity(beam_width);
        while beam.len() < beam_width {
            let Some(Reverse(current)) = candidates.pop() else {
                break;
            };
            let furthest = furthest_distance(&results);
            if current.dist > furthest && results.len() == l_search {
                if beam.is_empty() {
                    return Ok(finish_results(&mut results));
                }
                break;
            }
            beam.push(current.id);
        }
        if beam.is_empty() {
            break;
        }
        for id in beam {
            let page = load_page(source, cache, image, id).await?;
            let (_, slot) = layout::sector_slot(id, image.nodes_per_sector as usize)?;
            let node = node_in_sector(
                page.bytes(),
                slot,
                image.node_len as usize,
                image.max_degree as usize,
                image.code_len as usize,
            )?;
            expand_neighbors(
                node.neighbors(),
                &mut visited,
                &mut candidates,
                &mut results,
                l_search,
                &mut distance,
                &mut accept,
            );
        }
    }
    Ok(finish_results(&mut results))
}

/// Run [`disk_search`] against an in-memory image. The future is ready
/// immediately, so this does not park a worker on I/O.
pub fn disk_search_memory(
    cache: &mut PageCache,
    image: &DiskSectorImage,
    l_search: usize,
    beam_width: usize,
    distance: impl FnMut(NodeId) -> f32,
    accept: impl FnMut(NodeId) -> bool,
) -> Result<Vec<OrderedNode>> {
    let source = MemorySectorSource::new(image.bytes.clone());
    disk_search(
        &source, cache, image, l_search, beam_width, distance, accept,
    )
    .now_or_never()
    .expect("memory sector reads are ready")
}

/// Store one sector. An existing page for `sector_id` is kept.
pub fn insert_sector(cache: &mut PageCache, sector_id: u32, bytes: Bytes) -> Result<Arc<Sector>> {
    let page = Arc::new(Sector::from_bytes(bytes)?);
    Ok(cache.insert(sector_id, page))
}

async fn load_page(
    source: &dyn SectorSource,
    cache: &mut PageCache,
    image: &DiskSectorImage,
    id: NodeId,
) -> Result<Arc<Sector>> {
    let (sector_id, _) = layout::sector_slot(id, image.nodes_per_sector as usize)?;
    if let Some(page) = cache.get(sector_id) {
        return Ok(page);
    }
    let bytes = source.read_sector(sector_id).await?;
    insert_sector(cache, sector_id, bytes)
}

fn expand_neighbors(
    neighbors: &[NodeId],
    visited: &mut [bool],
    candidates: &mut BinaryHeap<Reverse<OrderedNode>>,
    results: &mut BinaryHeap<OrderedNode>,
    l_search: usize,
    distance: &mut impl FnMut(NodeId) -> f32,
    accept: &mut impl FnMut(NodeId) -> bool,
) {
    for &neighbor in neighbors {
        if neighbor as usize >= visited.len() {
            continue;
        }
        if visited[neighbor as usize] {
            continue;
        }
        visited[neighbor as usize] = true;
        let dist: OrderedFloat = distance(neighbor).into();
        let candidate = OrderedNode::new(neighbor, dist);
        let furthest = furthest_distance(results);
        if dist <= furthest || results.len() < l_search {
            if accept(neighbor) {
                push_result(results, candidate.clone(), l_search);
            }
            candidates.push(Reverse(candidate));
        }
    }
}

fn furthest_distance(results: &BinaryHeap<OrderedNode>) -> OrderedFloat {
    results
        .peek()
        .map(|node| node.dist)
        .unwrap_or(OrderedFloat(f32::INFINITY))
}

fn push_result(results: &mut BinaryHeap<OrderedNode>, candidate: OrderedNode, l_search: usize) {
    if results.len() < l_search {
        results.push(candidate);
    } else if candidate.dist < results.peek().expect("results is non-empty").dist {
        results.pop();
        results.push(candidate);
    }
}

fn finish_results(results: &mut BinaryHeap<OrderedNode>) -> Vec<OrderedNode> {
    let mut out: Vec<OrderedNode> = results.drain().collect();
    out.sort_unstable();
    out
}

/// Shared handle so IVF and in-memory search share one image.
pub type SharedDiskImage = Arc<DiskSectorImage>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::diskann::DiskannPageOrder;

    fn line_graph(n: usize) -> (Vec<Vec<NodeId>>, Vec<u64>) {
        let mut neighbors = Vec::with_capacity(n);
        for id in 0..n {
            let mut nbrs = Vec::new();
            if id > 0 {
                nbrs.push((id - 1) as NodeId);
            }
            if id + 1 < n {
                nbrs.push((id + 1) as NodeId);
            }
            neighbors.push(nbrs);
        }
        let row_ids: Vec<u64> = (0..n as u64).map(|id| 1000 + id).collect();
        (neighbors, row_ids)
    }

    #[test]
    fn pack_roundtrip_preserves_edges_and_row_ids() {
        let (neighbors, row_ids) = line_graph(5);
        let codes: Vec<Vec<u8>> = (0..5).map(|i| vec![i as u8, 9]).collect();
        let image = pack_disk_graph(
            &neighbors,
            0,
            &codes,
            &row_ids,
            2,
            DiskannPageOrder::NeighborFirst,
        )
        .unwrap();
        assert_eq!(image.bytes.len() % SECTOR_LEN, 0);
        assert!(image.bytes.len() >= SECTOR_LEN);
        assert_eq!(image.row_ids.len(), 5);
        let source = MemorySectorSource::new(image.bytes.clone());
        let mut cache = PageCache::new(1024 * 1024);
        for new_id in 0..5u32 {
            let page = load_page(&source, &mut cache, &image, new_id)
                .now_or_never()
                .unwrap()
                .unwrap();
            let (_, slot) = layout::sector_slot(new_id, image.nodes_per_sector as usize).unwrap();
            let node = node_in_sector(
                page.bytes(),
                slot,
                image.node_len as usize,
                image.max_degree as usize,
                image.code_len as usize,
            )
            .unwrap();
            let old = image.new_to_old[new_id as usize];
            assert_eq!(node.code(), codes[old as usize].as_slice());
            assert_eq!(node.row_id(), image.row_ids[new_id as usize]);
            let expected: Vec<NodeId> = neighbors[old as usize]
                .iter()
                .map(|id| {
                    image
                        .new_to_old
                        .iter()
                        .position(|old_id| old_id == id)
                        .unwrap() as NodeId
                })
                .collect();
            assert_eq!(node.neighbors(), expected.as_slice());
        }
        assert_eq!(image.row_ids[0], row_ids[image.new_to_old[0] as usize]);
    }

    #[test]
    fn identity_pack_keeps_ids_neighbor_first_pack_does_not() {
        let neighbors = vec![vec![2u32], vec![], vec![0]];
        let row_ids = vec![10u64, 11, 12];
        let identity =
            pack_disk_graph(&neighbors, 0, &[], &row_ids, 2, DiskannPageOrder::Identity).unwrap();
        let neighbor = pack_disk_graph(
            &neighbors,
            0,
            &[],
            &row_ids,
            2,
            DiskannPageOrder::NeighborFirst,
        )
        .unwrap();
        assert_eq!(identity.new_to_old, vec![0, 1, 2]);
        assert_eq!(identity.row_ids, row_ids);
        assert_eq!(neighbor.new_to_old, vec![0, 2, 1]);
        assert_ne!(identity.new_to_old, neighbor.new_to_old);
    }

    #[test]
    fn short_last_page_is_zero_padded_and_nodes_do_not_cross() {
        let (neighbors, row_ids) = line_graph(3);
        let image = pack_disk_graph(
            &neighbors,
            0,
            &[],
            &row_ids,
            2,
            DiskannPageOrder::NeighborFirst,
        )
        .unwrap();
        let per = image.nodes_per_sector as usize;
        assert!(per >= 2);
        assert_eq!(image.bytes.len(), SECTOR_LEN);
        let tail_start = 3 * image.node_len as usize;
        assert!(image.bytes[tail_start..].iter().all(|b| *b == 0));
    }

    #[test]
    fn beam_one_matches_id_distance_and_second_query_is_cached() {
        let (neighbors, row_ids) = line_graph(8);
        let image = pack_disk_graph(
            &neighbors,
            0,
            &[],
            &row_ids,
            2,
            DiskannPageOrder::NeighborFirst,
        )
        .unwrap();
        let source = CountingSectorSource::new(MemorySectorSource::new(image.bytes.clone()));
        let mut cache = PageCache::new(1024 * 1024);
        let distance = |id: NodeId| image.new_to_old[id as usize] as f32;
        let first = disk_search(&source, &mut cache, &image, 3, 1, distance, |_| true)
            .now_or_never()
            .unwrap()
            .unwrap();
        assert!(!first.is_empty());
        assert!(source.reads() > 0);
        let reads_after_first = source.reads();
        let _ = disk_search(&source, &mut cache, &image, 3, 1, distance, |_| true)
            .now_or_never()
            .unwrap()
            .unwrap();
        assert_eq!(source.reads(), reads_after_first);
    }

    #[test]
    fn cache_evicts_unpinned_pages_and_keeps_the_entry_page() {
        let (neighbors, row_ids) = line_graph(6);
        let image = pack_disk_graph(
            &neighbors,
            2,
            &[],
            &row_ids,
            400,
            DiskannPageOrder::Identity,
        )
        .unwrap();
        assert_eq!(
            image.nodes_per_sector, 2,
            "fixture should span multiple pages"
        );
        let source = MemorySectorSource::new(image.bytes.clone());
        let mut cache = PageCache::with_page_capacity(1);
        let (entry_page, _) =
            layout::sector_slot(image.entry_point, image.nodes_per_sector as usize).unwrap();
        cache.pin(entry_page);
        let _ = disk_search(&source, &mut cache, &image, 4, 1, |id| id as f32, |_| true)
            .now_or_never()
            .unwrap()
            .unwrap();
        let pages = image.num_nodes.div_ceil(image.nodes_per_sector);
        assert!(cache.contains(entry_page));
        assert!(cache.len() < pages as usize);
    }
}
