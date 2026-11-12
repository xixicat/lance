// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Static in-memory Vamana graph construction.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::fmt::Debug;
use std::sync::{Arc, Mutex};

use arrow::array::AsArray;
use arrow_array::{
    ArrayRef, Float16Array, Float32Array, RecordBatch, UInt64Array,
    types::{Float16Type, Float32Type},
};
use arrow_schema::DataType;
use bytes::Bytes;
use crossbeam_queue::ArrayQueue;
use half::f16;
use itertools::Itertools;
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, Result};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use tracing::instrument;

use super::disk::{self, DiskPlacement, DiskSectorImage};
use super::graph::{VamanaGraph, VamanaGraphBuilder};
use super::params::{
    DiskannBuildParams, DiskannBuildPrecision, DiskannQueryParams, DiskannStorageType,
};
use super::prune::{PruneKind, PruneScratch, prune_kind, robust_prune};
use super::search::{SearchScratch, vamana_search};
use super::storage::{VamanaMetadata, decode_graph, encode_graph};
use super::{DISKANN_METADATA_KEY, DISKANN_TYPE, NodeId, VAMANA_BUILD_RNG_SEED, VECTOR_ID_FIELD};
use crate::metrics::MetricsCollector;
use crate::prefilter::PreFilter;
use crate::vector::VECTOR_RESULT_SCHEMA;
use crate::vector::flat::storage::FlatFloatStorage;
use crate::vector::graph::{
    BorrowingGraph, DISTS_FIELD, NEIGHBORS_FIELD, OrderedFloat, OrderedNode, Visited,
    VisitedGenerator,
};
use crate::vector::storage::{
    DistCalculator, DistanceCalculatorOptions, QueryResidual, QueryScratch, VectorStore,
};
use crate::vector::v3::subindex::IvfSubIndex;

struct VamanaCore {
    params: DiskannBuildParams,
    graph: VamanaGraph,
    entry_point: NodeId,
    deleted: RoaringBitmap,
    visited_generator_queue: Arc<ArrayQueue<VisitedGenerator>>,
    /// Present after a `storage=disk` build, before the bytes move into file buffers.
    packed: Option<Arc<DiskSectorImage>>,
    /// Row ids in old id space, captured by a `storage=disk` build so the
    /// sector pack can be deferred until the quantization codes arrive via
    /// [`IvfSubIndex::with_disk_records`]. Absent once `packed` is set.
    deferred_disk_pack: Option<Vec<u64>>,
    /// Present after load, when sectors live in index-file global buffers.
    placement: Option<DiskPlacement>,
    /// Evictable page cache for this graph, shared across its searches.
    node_cache: Mutex<disk::PageCache>,
}

/// Scores an inline RQ code from a disk sector node record.
pub type CodeScoreFn = Arc<dyn Fn(&[u8]) -> f32 + Send + Sync>;

/// One node whose sector bytes are owned by the caller, not by the page cache.
///
/// A later insert can evict the page from `node_cache`; the `Arc` here keeps
/// the bytes alive so scoring does not read the sector again.
struct HeldNode {
    id: NodeId,
    page: Arc<disk::Sector>,
    slot: usize,
}

/// Reusable buffers for one search's [`Vamana::load_nodes`] calls.
///
/// `search_paged` allocates these once per query; every call clears and
/// refills the vectors instead of allocating fresh ones per beam round.
#[derive(Default)]
struct LoadScratch {
    /// (node id, sector id, slot) in request order.
    wanted: Vec<(NodeId, u32, usize)>,
    /// Distinct sector ids, ascending.
    sector_ids: Vec<u32>,
    /// Sector ids missing from the cache after the first pass, ascending.
    missing: Vec<u32>,
    /// Cache hits from the first pass: (sector id, page), ascending.
    hits: Vec<(u32, Arc<disk::Sector>)>,
    /// Pages read for `missing`, ascending.
    fresh: Vec<(u32, Arc<disk::Sector>)>,
    /// `hits` merged with `fresh`, ascending.
    pages: Vec<(u32, Arc<disk::Sector>)>,
}

/// In-memory Vamana graph built by [`build_vamana`].
#[derive(Clone)]
pub struct Vamana {
    inner: Arc<VamanaCore>,
}

impl Vamana {
    /// Number of nodes in the graph.
    pub fn len(&self) -> usize {
        self.inner.graph.len()
    }

    /// True when the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Search entry node. In `0..len` when the graph is non-empty.
    pub fn entry_point(&self) -> NodeId {
        self.inner.entry_point
    }

    /// Out-neighbors of `id`.
    pub fn neighbors(&self, id: NodeId) -> &[NodeId] {
        self.inner.graph.neighbors(id)
    }

    /// Borrow the built (or later loaded) adjacency.
    pub fn graph(&self) -> &VamanaGraph {
        &self.inner.graph
    }

    /// Build parameters used to construct this graph.
    pub fn params(&self) -> &DiskannBuildParams {
        &self.inner.params
    }

    /// Soft-deleted node ids. Empty after a static build.
    pub fn deleted(&self) -> &RoaringBitmap {
        &self.inner.deleted
    }

    /// Pooled visited-bit generators for concurrent search.
    pub fn visited_generator_queue(&self) -> &ArrayQueue<VisitedGenerator> {
        &self.inner.visited_generator_queue
    }

    /// Empty graph used when loading a zero-row batch.
    pub fn empty() -> Self {
        from_parts(
            DiskannBuildParams::default(),
            VamanaGraph::Built(VamanaGraphBuilder::with_capacity(0)),
            0,
            RoaringBitmap::new(),
        )
    }

    /// Search a disk graph whose sectors are fetched through `source`.
    ///
    /// Each sector record carries the dataset row id. `score` reads the RQ
    /// bytes. `accept_row` is the prefilter. This stays on the async caller
    /// so sector reads are not run inside the CPU pool.
    pub async fn search_from_source(
        &self,
        source: &dyn disk::SectorSource,
        k: usize,
        params: &DiskannQueryParams,
        score: &CodeScoreFn,
        accept_row: &Arc<dyn Fn(u64) -> bool + Send + Sync>,
    ) -> Result<RecordBatch> {
        let placement = self.disk_placement().ok_or_else(|| {
            Error::index(
                "disk sector search requires placement metadata from the index file".to_string(),
            )
        })?;
        if params.l_search < k {
            return Err(Error::index(
                "l_search must be greater than or equal to k".to_string(),
            ));
        }
        if placement.code_len == 0 {
            return Err(Error::index(
                "disk search requires an inline RQ record on each node".to_string(),
            ));
        }
        let image = DiskSectorImage {
            bytes: Bytes::new(),
            row_ids: Vec::new(),
            new_to_old: Vec::new(),
            entry_point: placement.entry_point,
            node_len: placement.node_len,
            nodes_per_sector: placement.nodes_per_sector,
            max_degree: placement.max_degree,
            code_len: placement.code_len,
            num_nodes: placement.num_nodes,
        };
        self.search_paged(source, &image, k, params, score, accept_row)
            .await
    }

    fn keep_row(
        &self,
        node_id: NodeId,
        row_id: u64,
        accept_row: &Arc<dyn Fn(u64) -> bool + Send + Sync>,
    ) -> bool {
        !self.inner.deleted.contains(node_id) && accept_row(row_id)
    }

    async fn search_paged(
        &self,
        source: &dyn disk::SectorSource,
        image: &DiskSectorImage,
        k: usize,
        params: &DiskannQueryParams,
        score: &CodeScoreFn,
        accept_row: &Arc<dyn Fn(u64) -> bool + Send + Sync>,
    ) -> Result<RecordBatch> {
        let code_len = image.code_len as usize;
        let mut candidates: BinaryHeap<Reverse<OrderedNode>> = BinaryHeap::new();
        let mut results: BinaryHeap<OrderedNode<u64>> = BinaryHeap::new();
        // Reused visited bitset: cleared incrementally on drop, so a search
        // costs only the bits it touched instead of zeroing `num_nodes` bytes.
        let mut visited_generator = self
            .inner
            .visited_generator_queue
            .pop()
            .unwrap_or_else(|| VisitedGenerator::new(image.num_nodes as usize));
        let mut visited = visited_generator.generate(image.num_nodes as usize);
        let (entry_page, _) = crate::vector::diskann::layout::sector_slot(
            image.entry_point,
            image.nodes_per_sector as usize,
        )?;
        // The entry sector is always needed, so pin it in the page cache.
        {
            let mut cache =
                self.inner.node_cache.lock().map_err(|_| {
                    Error::internal("DiskANN page cache lock was poisoned".to_string())
                })?;
            cache.pin(entry_page);
        }

        let entry = image.entry_point;
        // Buffers reused across beam rounds: one set of allocations per query
        // instead of a fresh Vec per round per load_nodes call.
        let beam_width = params.beam_width.max(1);
        let l_search = params.l_search;
        let mut beam = Vec::with_capacity(beam_width);
        let mut neighbors = Vec::new();
        let mut held = Vec::new();
        let mut scratch = LoadScratch::default();
        self.load_nodes(source, image, &[entry], &mut scratch, &mut held)
            .await?;
        let entry_node = held
            .first()
            .ok_or_else(|| Error::index(format!("disk entry {entry} was not loaded")))?;
        let (entry_dist, entry_row) =
            score_disk_node(held_node(image, entry_node)?, entry, code_len, score)?;
        visited.insert(entry);
        candidates.push(Reverse(OrderedNode::new(entry, entry_dist)));
        if self.keep_row(entry, entry_row, accept_row) {
            results.push(OrderedNode::new(entry_row, entry_dist));
        }

        while candidates.peek().is_some() {
            take_beam_into(&mut candidates, &results, beam_width, l_search, &mut beam);
            if beam.is_empty() {
                break;
            }
            self.load_nodes(source, image, &beam, &mut scratch, &mut held)
                .await?;
            neighbors.clear();
            for node in &held {
                for &neighbor in held_node(image, node)?.neighbors() {
                    if neighbor as usize >= image.num_nodes as usize || visited.contains(neighbor) {
                        continue;
                    }
                    visited.insert(neighbor);
                    neighbors.push(neighbor);
                }
            }
            // Hold every page this round needs before scoring. A later insert
            // can evict an earlier page from the cache; the `Arc` kept here
            // still has the bytes, so scoring does not read the sector again.
            self.load_nodes(source, image, &neighbors, &mut scratch, &mut held)
                .await?;
            for node in &held {
                let (dist, row_id) =
                    score_disk_node(held_node(image, node)?, node.id, code_len, score)?;
                admit_disk_candidate(
                    &mut candidates,
                    &mut results,
                    l_search,
                    node.id,
                    dist,
                    row_id,
                    self.keep_row(node.id, row_id, accept_row),
                );
            }
        }
        let mut hits: Vec<OrderedNode<u64>> = results.drain().collect();
        hits.sort_unstable();
        drop(visited);
        let _ = self.inner.visited_generator_queue.push(visited_generator);
        disk_hits_to_batch(hits, k, params)
    }

    /// Load `ids` through the page cache into `held`, reading each missing
    /// sector once. Held pages stay alive after the cache lock is dropped,
    /// including pages the cache then evicts.
    ///
    /// All missing sectors of one call are fetched with a single
    /// [`disk::SectorSource::read_sectors`] request, so adjacent sectors can
    /// be coalesced into one large read by the source.
    ///
    /// The cache is locked at most twice per call, never across a read: once
    /// to take the hits as `Arc` clones and collect the misses, once to
    /// publish the fresh reads. Every requested sector is either held from
    /// the first pass or freshly read by this call, so no eviction raced by
    /// another search can leave a requested sector unretained.
    async fn load_nodes(
        &self,
        source: &dyn disk::SectorSource,
        image: &DiskSectorImage,
        ids: &[NodeId],
        scratch: &mut LoadScratch,
        held: &mut Vec<HeldNode>,
    ) -> Result<()> {
        held.clear();
        scratch.wanted.clear();
        if ids.is_empty() {
            return Ok(());
        }
        let per = image.nodes_per_sector as usize;
        scratch.wanted.reserve(ids.len());
        for &id in ids {
            let (sector_id, slot) = crate::vector::diskann::layout::sector_slot(id, per)?;
            scratch.wanted.push((id, sector_id, slot));
        }
        scratch.sector_ids.clear();
        scratch
            .sector_ids
            .extend(scratch.wanted.iter().map(|&(_, sector, _)| sector));
        scratch.sector_ids.sort_unstable();
        scratch.sector_ids.dedup();

        // First pass under the lock: hits come out as Arc clones (immune to a
        // later eviction), misses are collected for one batched read.
        scratch.hits.clear();
        scratch.missing.clear();
        {
            let mut cache =
                self.inner.node_cache.lock().map_err(|_| {
                    Error::internal("DiskANN page cache lock was poisoned".to_string())
                })?;
            for &sector_id in scratch.sector_ids.iter() {
                if let Some(page) = cache.get(sector_id) {
                    scratch.hits.push((sector_id, page));
                } else {
                    scratch.missing.push(sector_id);
                }
            }
        }

        scratch.pages.clear();
        scratch.fresh.clear();
        if !scratch.missing.is_empty() {
            let sectors = source.read_sectors(&scratch.missing).await?;
            if sectors.len() != scratch.missing.len() {
                return Err(Error::internal(format!(
                    "sector source returned {} sectors for {} requested",
                    sectors.len(),
                    scratch.missing.len()
                )));
            }
            scratch.fresh.reserve(scratch.missing.len());
            for (sector_id, bytes) in scratch.missing.iter().copied().zip(sectors) {
                scratch
                    .fresh
                    .push((sector_id, Arc::new(disk::Sector::from_bytes(bytes)?)));
            }
            // Publish the reads. `insert` keeps an existing page when another
            // search raced the same sector in; this call holds its own Arc
            // either way.
            {
                let mut cache = self.inner.node_cache.lock().map_err(|_| {
                    Error::internal("DiskANN page cache lock was poisoned".to_string())
                })?;
                for (sector_id, page) in scratch.fresh.iter() {
                    cache.insert(*sector_id, page.clone());
                }
            }
        }

        // `hits` and `fresh` are each ascending and disjoint by construction;
        // merge in place so `pages` stays sorted for the binary search.
        scratch
            .pages
            .reserve(scratch.hits.len() + scratch.fresh.len());
        let (mut hit_index, mut fresh_index) = (0, 0);
        while hit_index < scratch.hits.len() && fresh_index < scratch.fresh.len() {
            if scratch.hits[hit_index].0 < scratch.fresh[fresh_index].0 {
                scratch.pages.push(scratch.hits[hit_index].clone());
                hit_index += 1;
            } else {
                scratch.pages.push(scratch.fresh[fresh_index].clone());
                fresh_index += 1;
            }
        }
        scratch.pages.extend_from_slice(&scratch.hits[hit_index..]);
        scratch
            .pages
            .extend_from_slice(&scratch.fresh[fresh_index..]);

        held.reserve(scratch.wanted.len());
        for &(id, sector_id, slot) in scratch.wanted.iter() {
            let page = scratch
                .pages
                .binary_search_by(|&(stored, _)| stored.cmp(&sector_id))
                .ok()
                .and_then(|index| scratch.pages.get(index).map(|(_, page)| page.clone()))
                .ok_or_else(|| {
                    Error::internal(format!(
                        "disk sector {sector_id} of node {id} was loaded but not retained"
                    ))
                })?;
            held.push(HeldNode { id, page, slot });
        }
        Ok(())
    }

    /// Disk graph with sector placement and no Arrow adjacency loaded.
    pub fn open_disk_shell(metadata_json: &str) -> Result<Self> {
        let metadata: VamanaMetadata = serde_json::from_str(metadata_json)
            .map_err(|e| Error::index(format!("Failed to decode DiskANN metadata: {e}")))?;
        if metadata.params.storage != DiskannStorageType::Disk {
            return Err(Error::index(
                "disk sector search requires storage=disk metadata".to_string(),
            ));
        }
        let (
            Some(sector_buffer_base),
            Some(num_sectors),
            Some(node_len),
            Some(nodes_per_sector),
            Some(max_degree),
            Some(code_len),
        ) = (
            metadata.sector_buffer_base,
            metadata.num_sectors,
            metadata.node_len,
            metadata.nodes_per_sector,
            metadata.max_degree_slots,
            metadata.code_len,
        )
        else {
            return Err(Error::index(
                "disk sector metadata is missing placement fields".to_string(),
            ));
        };
        let shell = from_parts(
            metadata.params,
            VamanaGraph::Built(VamanaGraphBuilder::with_capacity(0)),
            metadata.entry_point,
            metadata.deleted,
        );
        Ok(with_placement(
            shell,
            DiskPlacement {
                sector_buffer_base,
                num_sectors,
                entry_point: metadata.entry_point,
                node_len,
                nodes_per_sector,
                max_degree,
                code_len,
                num_nodes: metadata.num_nodes,
            },
        ))
    }

    /// In-memory sector image for a disk build. `None` for memory layout.
    pub fn disk_sector_image(&self) -> Option<Arc<DiskSectorImage>> {
        self.inner.packed.clone()
    }

    /// Where to range-read sectors after the image has been written to a file.
    pub fn disk_placement(&self) -> Option<DiskPlacement> {
        self.inner.placement
    }

    /// Metadata persisted in the Arrow batch schema under [`DISKANN_METADATA_KEY`].
    pub fn metadata(&self) -> VamanaMetadata {
        let packed = self.inner.packed.as_ref();
        let placement = self.inner.placement;
        VamanaMetadata {
            entry_point: packed
                .map(|image| image.entry_point)
                .unwrap_or(self.inner.entry_point),
            params: self.inner.params.clone(),
            node_len: packed.map(|image| image.node_len),
            nodes_per_sector: packed
                .map(|image| image.nodes_per_sector)
                .or_else(|| placement.map(|place| place.nodes_per_sector)),
            code_len: packed.map(|image| image.code_len),
            max_degree_slots: packed.map(|image| image.max_degree),
            sector_buffer_base: placement.map(|place| place.sector_buffer_base),
            num_sectors: placement.map(|place| place.num_sectors),
            num_nodes: self.len() as u32,
            deleted: self.inner.deleted.clone(),
        }
    }
}

impl Debug for Vamana {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Vamana(num_nodes: {}, entry_point: {})",
            self.len(),
            self.entry_point()
        )
    }
}

impl DeepSizeOf for Vamana {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

impl DeepSizeOf for VamanaCore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.params.deep_size_of_children(context)
            + self.graph.deep_size_of_children(context)
            + self.deleted.serialized_size()
            + self
                .packed
                .as_ref()
                .map(|image| image.deep_size_of_children(context))
                .unwrap_or(0)
            + self
                .deferred_disk_pack
                .as_ref()
                .map(|ids| ids.capacity() * std::mem::size_of::<u64>())
                .unwrap_or(0)
        // Skipping the visited_generator_queue and the page cache, which is
        // bounded by PAGE_CACHE_BUDGET_BYTES.
    }
}

pub(crate) fn new_visited_queue(n: usize) -> Arc<ArrayQueue<VisitedGenerator>> {
    let queue_size = get_num_compute_intensive_cpus().max(1) * 2;
    let queue = Arc::new(ArrayQueue::new(queue_size));
    for _ in 0..queue_size {
        let _ = queue.push(VisitedGenerator::new(n));
    }
    queue
}

pub(crate) fn from_parts(
    params: DiskannBuildParams,
    graph: VamanaGraph,
    entry_point: NodeId,
    deleted: RoaringBitmap,
) -> Vamana {
    let n = graph.len();
    Vamana {
        inner: Arc::new(VamanaCore {
            params,
            graph,
            entry_point,
            deleted,
            visited_generator_queue: new_visited_queue(n),
            packed: None,
            deferred_disk_pack: None,
            placement: None,
            node_cache: Mutex::new(disk::PageCache::new(disk::PAGE_CACHE_BUDGET_BYTES)),
        }),
    }
}

fn with_packed(vamana: Vamana, image: DiskSectorImage) -> Vamana {
    let inner = vamana.inner.as_ref();
    Vamana {
        inner: Arc::new(VamanaCore {
            params: inner.params.clone(),
            graph: match &inner.graph {
                VamanaGraph::Built(graph) => VamanaGraph::Built(graph.clone()),
                VamanaGraph::Loaded(graph) => VamanaGraph::Loaded(graph.clone()),
            },
            entry_point: inner.entry_point,
            deleted: inner.deleted.clone(),
            visited_generator_queue: inner.visited_generator_queue.clone(),
            packed: Some(Arc::new(image)),
            deferred_disk_pack: None,
            placement: None,
            node_cache: Mutex::new(disk::PageCache::new(disk::PAGE_CACHE_BUDGET_BYTES)),
        }),
    }
}

fn with_deferred_disk_pack(vamana: Vamana, row_ids: Vec<u64>) -> Vamana {
    let inner = vamana.inner.as_ref();
    Vamana {
        inner: Arc::new(VamanaCore {
            params: inner.params.clone(),
            graph: match &inner.graph {
                VamanaGraph::Built(graph) => VamanaGraph::Built(graph.clone()),
                VamanaGraph::Loaded(graph) => VamanaGraph::Loaded(graph.clone()),
            },
            entry_point: inner.entry_point,
            deleted: inner.deleted.clone(),
            visited_generator_queue: inner.visited_generator_queue.clone(),
            packed: None,
            deferred_disk_pack: Some(row_ids),
            placement: None,
            node_cache: Mutex::new(disk::PageCache::new(disk::PAGE_CACHE_BUDGET_BYTES)),
        }),
    }
}

fn with_placement(vamana: Vamana, placement: DiskPlacement) -> Vamana {
    let inner = vamana.inner.as_ref();
    Vamana {
        inner: Arc::new(VamanaCore {
            params: inner.params.clone(),
            graph: match &inner.graph {
                VamanaGraph::Built(graph) => VamanaGraph::Built(graph.clone()),
                VamanaGraph::Loaded(graph) => VamanaGraph::Loaded(graph.clone()),
            },
            entry_point: inner.entry_point,
            deleted: inner.deleted.clone(),
            visited_generator_queue: inner.visited_generator_queue.clone(),
            packed: inner.packed.clone(),
            deferred_disk_pack: None,
            placement: Some(placement),
            node_cache: Mutex::new(disk::PageCache::new(disk::PAGE_CACHE_BUDGET_BYTES)),
        }),
    }
}

fn finish(params: DiskannBuildParams, graph: VamanaGraphBuilder, entry_point: NodeId) -> Vamana {
    from_parts(
        params,
        VamanaGraph::Built(graph),
        entry_point,
        RoaringBitmap::new(),
    )
}

/// How a build pass links nodes.
///
/// [`VamanaLinking::Serial`] inserts one node at a time. [`VamanaLinking::Minibatch`]
/// searches a chunk against a frozen graph, then publishes out-edges and reverse
/// edges. Width 1 still uses the batch publisher so it can be compared with serial
/// insertion.
#[derive(Clone, Copy)]
pub(crate) enum VamanaLinking {
    Serial,
    Minibatch { width: usize },
}

/// Build an in-memory Vamana graph over `storage`.
///
/// Insert order is a seeded shuffle of `0..n`. Each node is connected by
/// [`vamana_search`] from [`DiskannBuildParams::l_build`], RobustPrune to `r`,
/// and reverse edges (capped by `max_backedges`). Extra `num_iterations`
/// overwrite out-edges.
///
/// When more than one compute thread is available, each pass links nodes in
/// minibatches of that width: the searches run together, and the graph is
/// updated only after the chunk's out-edges are known.
pub fn build_vamana(storage: &impl VectorStore, params: DiskannBuildParams) -> Result<Vamana> {
    let width = get_num_compute_intensive_cpus().max(1);
    let linking = if width == 1 {
        VamanaLinking::Serial
    } else {
        VamanaLinking::Minibatch { width }
    };
    build_vamana_linking(storage, params, linking)
}

pub(crate) fn build_vamana_linking(
    storage: &impl VectorStore,
    params: DiskannBuildParams,
    linking: VamanaLinking,
) -> Result<Vamana> {
    params.validate()?;
    let kind = prune_kind(storage.distance_type())?;
    let n = storage.len();
    if n > u32::MAX as usize {
        return Err(Error::invalid_input(format!(
            "storage.len() ({n}) exceeds u32::MAX; DiskANN node ids are u32"
        )));
    }
    if n == 0 {
        return Ok(finish(params, VamanaGraphBuilder::with_capacity(0), 0));
    }

    let mut graph = VamanaGraphBuilder::with_capacity(n);
    let entry_point = if params.use_medoid {
        find_medoid(storage)?
    } else {
        0
    };
    graph.entry_point = entry_point;

    if n == 1 {
        return defer_disk_pack(finish(params.clone(), graph, entry_point), &params, storage);
    }

    let mut order: Vec<NodeId> = (0..n as NodeId).collect();
    let mut rng = StdRng::seed_from_u64(VAMANA_BUILD_RNG_SEED);
    order.shuffle(&mut rng);

    match linking {
        VamanaLinking::Serial => {
            let mut prune_scratch = PruneScratch::new();
            let mut search_scratch = SearchScratch::new();
            let mut visited_gen = VisitedGenerator::new(n);
            for _ in 0..params.num_iterations {
                for &id in &order {
                    insert_node(
                        &mut graph,
                        storage,
                        id,
                        entry_point,
                        &params,
                        kind,
                        &mut prune_scratch,
                        &mut search_scratch,
                        &mut visited_gen,
                    )?;
                }
            }
        }
        VamanaLinking::Minibatch { width } => {
            let width = width.max(1);
            for _ in 0..params.num_iterations {
                for chunk in order.chunks(width) {
                    link_chunk(&mut graph, storage, chunk, entry_point, &params, kind)?;
                }
            }
        }
    }

    defer_disk_pack(finish(params.clone(), graph, entry_point), &params, storage)
}

/// Search and prune `chunk` without publishing edges, then write out-edges and
/// reverse edges.
///
/// Searches share an immutable view of `graph`. Points in the chunk cannot see
/// each other's new out-edges, so each prune pool also contains the other ids
/// in the chunk. Reverse edges are applied after every out-edge in the chunk
/// has been replaced, grouped by destination so threads do not write the same
/// adjacency list.
///
/// The rayon join runs on rayon's pool. `build_vamana` is often called from
/// `spawn_cpu`, whose worker only waits for that pool; it does not wait for
/// another `spawn_cpu` task.
fn link_chunk<S: VectorStore>(
    graph: &mut VamanaGraphBuilder,
    storage: &S,
    chunk: &[NodeId],
    entry_point: NodeId,
    params: &DiskannBuildParams,
    kind: PruneKind,
) -> Result<()> {
    if chunk.is_empty() {
        return Ok(());
    }
    let proposals = propose_chunk(graph, storage, chunk, entry_point, params, kind)?;
    let mut reverse_edges = Vec::new();
    for (&src, nbrs) in chunk.iter().zip(&proposals) {
        for &dest in nbrs.iter().take(params.max_backedges) {
            reverse_edges.push((dest, src));
        }
        graph.set_neighbors(src, nbrs.clone());
    }
    reverse_edges.sort_unstable();
    apply_grouped_backedges(
        &mut graph.neighbors,
        storage,
        &reverse_edges,
        params,
        kind,
        chunk.len(),
    )
}

fn propose_chunk<S: VectorStore>(
    graph: &VamanaGraphBuilder,
    storage: &S,
    chunk: &[NodeId],
    entry_point: NodeId,
    params: &DiskannBuildParams,
    kind: PruneKind,
) -> Result<Vec<Vec<NodeId>>> {
    let intra_batch: &[NodeId] = if chunk.len() == 1 { &[] } else { chunk };
    if chunk.len() == 1 {
        let mut prune_scratch = PruneScratch::new();
        let mut search_scratch = SearchScratch::new();
        let mut visited_gen = VisitedGenerator::new(graph.len());
        let nbrs = propose_neighbors(
            graph,
            storage,
            chunk[0],
            entry_point,
            params,
            kind,
            intra_batch,
            &mut prune_scratch,
            &mut search_scratch,
            &mut visited_gen,
        )?;
        return Ok(vec![nbrs]);
    }
    // Ordered collect: proposal i belongs to chunk[i] on every run.
    let proposals: Vec<Result<Vec<NodeId>>> = chunk
        .par_iter()
        .map(|&id| {
            let mut prune_scratch = PruneScratch::new();
            let mut search_scratch = SearchScratch::new();
            let mut visited_gen = VisitedGenerator::new(graph.len());
            propose_neighbors(
                graph,
                storage,
                id,
                entry_point,
                params,
                kind,
                intra_batch,
                &mut prune_scratch,
                &mut search_scratch,
                &mut visited_gen,
            )
        })
        .collect();
    proposals.into_iter().collect()
}

/// Capture the row-id mapping a `storage=disk` build needs for its sector pack.
///
/// The pack itself is deferred to [`IvfSubIndex::with_disk_records`]: codes
/// change the record length and therefore the page layout, so packing before
/// the codes are known would produce an image that is immediately discarded.
fn defer_disk_pack(
    built: Vamana,
    params: &DiskannBuildParams,
    storage: &impl VectorStore,
) -> Result<Vamana> {
    if params.storage != DiskannStorageType::Disk {
        return Ok(built);
    }
    let VamanaGraph::Built(builder) = built.graph() else {
        return Err(Error::internal(
            "disk packing requires a freshly built Vamana graph".to_string(),
        ));
    };
    let n = builder.len();
    let row_ids: Vec<u64> = (0..n as NodeId).map(|id| storage.row_id(id)).collect();
    Ok(with_deferred_disk_pack(built, row_ids))
}

#[allow(clippy::too_many_arguments)]
fn insert_node(
    graph: &mut VamanaGraphBuilder,
    storage: &impl VectorStore,
    id: NodeId,
    entry_point: NodeId,
    params: &DiskannBuildParams,
    kind: PruneKind,
    prune_scratch: &mut PruneScratch,
    search_scratch: &mut SearchScratch,
    visited_gen: &mut VisitedGenerator,
) -> Result<()> {
    let nbrs = propose_neighbors(
        graph,
        storage,
        id,
        entry_point,
        params,
        kind,
        &[],
        prune_scratch,
        search_scratch,
        visited_gen,
    )?;
    graph.set_neighbors(id, nbrs.clone());
    add_backedges(graph, storage, id, &nbrs, params, kind, prune_scratch)
}

#[allow(clippy::too_many_arguments)]
fn propose_neighbors<S: VectorStore>(
    graph: &VamanaGraphBuilder,
    storage: &S,
    id: NodeId,
    entry_point: NodeId,
    params: &DiskannBuildParams,
    kind: PruneKind,
    intra_batch: &[NodeId],
    prune_scratch: &mut PruneScratch,
    search_scratch: &mut SearchScratch,
    visited_gen: &mut VisitedGenerator,
) -> Result<Vec<NodeId>> {
    let dist_calc = storage.dist_calculator_from_id(id);
    let mut visited = visited_gen.generate(graph.len());
    let mut cands = vamana_search(
        graph,
        entry_point,
        &dist_calc,
        params.l_build,
        None,
        params.prefetch_distance,
        &mut visited,
        search_scratch,
    );
    // set_neighbors overwrites out-edges, so keep existing neighbors (including
    // reverse edges already recorded on this node) in the prune candidate pool.
    for &nbr in graph.neighbors(id) {
        cands.push(OrderedNode::new(nbr, dist_calc.distance(nbr).into()));
    }
    // The rest of this chunk is not in the graph yet. Distance to those ids
    // lets the prune connect points that are inserted together.
    for &other in intra_batch {
        if other != id {
            cands.push(OrderedNode::new(other, dist_calc.distance(other).into()));
        }
    }
    drop(visited);

    robust_prune(
        storage,
        id,
        &mut cands,
        params.r,
        params.alpha,
        params.max_occlusion_size,
        kind,
        prune_scratch,
    )
}

fn apply_grouped_backedges<S: VectorStore>(
    neighbors: &mut [Vec<NodeId>],
    storage: &S,
    edges: &[(NodeId, NodeId)],
    params: &DiskannBuildParams,
    kind: PruneKind,
    parallelism: usize,
) -> Result<()> {
    if edges.is_empty() || neighbors.is_empty() {
        return Ok(());
    }
    let threads = parallelism.max(1).min(neighbors.len());
    let width = neighbors.len().div_ceil(threads);
    let results: Vec<Result<()>> = neighbors
        .par_chunks_mut(width)
        .enumerate()
        .map(|(chunk_idx, slice)| {
            apply_backedges_in_id_range(slice, chunk_idx * width, storage, edges, params, kind)
        })
        .collect();
    for result in results {
        result?;
    }
    Ok(())
}

fn apply_backedges_in_id_range<S: VectorStore>(
    slice: &mut [Vec<NodeId>],
    base: usize,
    storage: &S,
    edges: &[(NodeId, NodeId)],
    params: &DiskannBuildParams,
    kind: PruneKind,
) -> Result<()> {
    let end = base + slice.len();
    let start = edges.partition_point(|(dest, _)| (*dest as usize) < base);
    let stop = edges.partition_point(|(dest, _)| (*dest as usize) < end);
    let mut scratch = PruneScratch::new();
    let mut cursor = start;
    while cursor < stop {
        let dest = edges[cursor].0;
        let local = dest as usize - base;
        while cursor < stop && edges[cursor].0 == dest {
            let src = edges[cursor].1;
            cursor += 1;
            let Some(new_nbrs) = apply_backedge(
                dest,
                &slice[local],
                src,
                storage,
                params,
                kind,
                &mut scratch,
            )?
            else {
                continue;
            };
            slice[local] = new_nbrs;
        }
    }
    Ok(())
}

/// Mean of stored floats, then the nearest existing node.
///
/// Downcasts to [`FlatFloatStorage`] via `as_any`. Other stores have no residual
/// floats to average, so this falls back to node 0 instead of panicking.
fn find_medoid(storage: &impl VectorStore) -> Result<NodeId> {
    let n = storage.len();
    if n == 0 {
        return Ok(0);
    }
    let Some(flat) = storage.as_any().downcast_ref::<FlatFloatStorage>() else {
        return Ok(0);
    };

    let first = flat.vector(0);
    let dim = first.len();
    if dim == 0 {
        return Ok(0);
    }
    let is_f16 = first.data_type() == &DataType::Float16;
    if !is_f16 && first.data_type() != &DataType::Float32 {
        return Ok(0);
    }
    let mut sum = vec![0.0f64; dim];
    for id in 0..n as NodeId {
        let vec = flat.vector(id);
        if is_f16 {
            let Some(vals) = vec.as_primitive_opt::<Float16Type>() else {
                return Ok(0);
            };
            if vals.len() != dim {
                return Ok(0);
            }
            for (s, v) in sum.iter_mut().zip(vals.values()) {
                *s += v.to_f32() as f64;
            }
        } else {
            let Some(vals) = vec.as_primitive_opt::<Float32Type>() else {
                return Ok(0);
            };
            if vals.len() != dim {
                return Ok(0);
            }
            for (s, v) in sum.iter_mut().zip(vals.values()) {
                *s += f64::from(*v);
            }
        }
    }
    let inv = 1.0 / n as f64;
    let mean: Vec<f32> = sum.iter().map(|s| (*s * inv) as f32).collect();
    let query: ArrayRef = if is_f16 {
        Arc::new(Float16Array::from_iter_values(
            mean.iter().map(|v| f16::from_f32(*v)),
        ))
    } else {
        Arc::new(Float32Array::from(mean))
    };
    let dist_calc = storage.dist_calculator(query, 0.0);
    let mut best_id = 0;
    let mut best_dist = f32::MAX;
    for id in 0..n as NodeId {
        let d = dist_calc.distance(id);
        if d < best_dist {
            best_dist = d;
            best_id = id;
        }
    }
    Ok(best_id)
}

/// Compute dest's neighbor list after adding a reverse edge from `src`.
///
/// Returns `None` if the edge is a self-loop or already present. When the
/// new degree exceeds `max_degree`, the list is robust-pruned back to `r`.
pub(crate) fn apply_backedge(
    dest: NodeId,
    dest_neighbors: &[NodeId],
    src: NodeId,
    storage: &impl VectorStore,
    params: &DiskannBuildParams,
    kind: PruneKind,
    scratch: &mut PruneScratch,
) -> Result<Option<Vec<NodeId>>> {
    if dest == src || dest_neighbors.contains(&src) {
        return Ok(None);
    }
    let mut nbrs = dest_neighbors.to_vec();
    nbrs.push(src);
    if nbrs.len() > params.max_degree() {
        let dist_calc = storage.dist_calculator_from_id(dest);
        let mut pool: Vec<OrderedNode> = nbrs
            .iter()
            .map(|&nid| OrderedNode::new(nid, dist_calc.distance(nid).into()))
            .collect();
        let pruned = robust_prune(
            storage,
            dest,
            &mut pool,
            params.r,
            params.alpha,
            params.max_occlusion_size,
            kind,
            scratch,
        )?;
        Ok(Some(pruned))
    } else {
        Ok(Some(nbrs))
    }
}

fn add_backedges(
    graph: &mut VamanaGraphBuilder,
    storage: &impl VectorStore,
    src: NodeId,
    dests: &[NodeId],
    params: &DiskannBuildParams,
    kind: PruneKind,
    scratch: &mut PruneScratch,
) -> Result<()> {
    for &dest in dests.iter().take(params.max_backedges) {
        let Some(new_nbrs) = apply_backedge(
            dest,
            graph.neighbors(dest),
            src,
            storage,
            params,
            kind,
            scratch,
        )?
        else {
            continue;
        };
        graph.set_neighbors(dest, new_nbrs);
    }
    Ok(())
}

impl Vamana {
    fn search_graph(
        &self,
        params: &DiskannQueryParams,
        bitset: Option<&Visited>,
        visited_generator: &mut VisitedGenerator,
        dist_calc: &impl DistCalculator,
        storage_len: usize,
    ) -> Result<Vec<OrderedNode>> {
        if let Some(image) = &self.inner.packed {
            return self.search_packed(image, params, bitset, dist_calc);
        }
        if self.params().storage == DiskannStorageType::Disk {
            return Err(Error::not_supported(
                "DiskANN storage=disk search needs the sector image or IVF sector buffers"
                    .to_string(),
            ));
        }
        let mut visited = visited_generator.generate(storage_len.max(1));
        let mut scratch = SearchScratch::new();
        Ok(vamana_search(
            self.graph(),
            self.entry_point(),
            dist_calc,
            params.l_search,
            bitset,
            self.params().prefetch_distance,
            &mut visited,
            &mut scratch,
        ))
    }

    fn search_packed(
        &self,
        image: &DiskSectorImage,
        params: &DiskannQueryParams,
        bitset: Option<&Visited>,
        dist_calc: &impl DistCalculator,
    ) -> Result<Vec<OrderedNode>> {
        let new_to_old = image.new_to_old.clone();
        let mut cache = self
            .inner
            .node_cache
            .lock()
            .map_err(|_| Error::internal("DiskANN node cache lock was poisoned".to_string()))?;
        let hits = disk::disk_search_memory(
            &mut cache,
            image,
            params.l_search,
            params.beam_width.max(1),
            |new_id| {
                let old = new_to_old[new_id as usize];
                dist_calc.distance(old)
            },
            |new_id| {
                let old = new_to_old[new_id as usize];
                bitset.map(|bits| bits.contains(old)).unwrap_or(true)
            },
        )?;
        Ok(hits
            .into_iter()
            .map(|hit| OrderedNode::new(new_to_old[hit.id as usize], hit.dist))
            .collect())
    }

    fn flat_search(
        &self,
        k: usize,
        prefilter_bitset: Visited,
        params: &DiskannQueryParams,
        dist_calc: &impl DistCalculator,
    ) -> Vec<OrderedNode> {
        let lower_bound: OrderedFloat = params.lower_bound.unwrap_or(f32::MIN).into();
        let upper_bound: OrderedFloat = params.upper_bound.unwrap_or(f32::MAX).into();

        let mut heap = BinaryHeap::<OrderedNode>::with_capacity(k);

        match self.params().prefetch_distance {
            Some(ahead) if ahead > 0 => {
                let mut ids_iter = prefilter_bitset.iter_ones().map(|i| i as u32);
                let mut buffer = VecDeque::with_capacity(ahead + 1);
                for _ in 0..=ahead {
                    if let Some(id) = ids_iter.next() {
                        buffer.push_back(id);
                    } else {
                        break;
                    }
                }

                while let Some(node_id) = buffer.pop_front() {
                    if let Some(&prefetch_id) = buffer.get(ahead - 1) {
                        dist_calc.prefetch(prefetch_id);
                    }
                    if let Some(next) = ids_iter.next() {
                        buffer.push_back(next);
                    }

                    let dist: OrderedFloat = dist_calc.distance(node_id).into();
                    if dist < lower_bound || dist >= upper_bound {
                        continue;
                    }
                    if heap.len() < k {
                        heap.push((dist, node_id).into());
                    } else if dist < heap.peek().expect("heap is non-empty").dist {
                        heap.pop();
                        heap.push((dist, node_id).into());
                    }
                }
            }
            _ => {
                for node_id in prefilter_bitset.iter_ones().map(|i| i as u32) {
                    let dist: OrderedFloat = dist_calc.distance(node_id).into();
                    if dist < lower_bound || dist >= upper_bound {
                        continue;
                    }
                    if heap.len() < k {
                        heap.push((dist, node_id).into());
                    } else if dist < heap.peek().expect("heap is non-empty").dist {
                        heap.pop();
                        heap.push((dist, node_id).into());
                    }
                }
            }
        };
        heap.into_sorted_vec()
    }

    fn search_with_calculator(
        &self,
        k: usize,
        params: &DiskannQueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        dist_calc: &impl DistCalculator,
    ) -> Result<RecordBatch> {
        if params.l_search < k {
            return Err(Error::index(
                "l_search must be greater than or equal to k".to_string(),
            ));
        }

        if self.is_empty() {
            return Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()));
        }

        let mut prefilter_generator = self
            .inner
            .visited_generator_queue
            .pop()
            .unwrap_or_else(|| VisitedGenerator::new(storage.len()));
        let mut search_generator = self
            .inner
            .visited_generator_queue
            .pop()
            .unwrap_or_else(|| VisitedGenerator::new(storage.len()));

        let deleted = &self.inner.deleted;
        let results = if prefilter.is_empty() && deleted.is_empty() {
            self.search_graph(
                params,
                None,
                &mut search_generator,
                dist_calc,
                storage.len(),
            )?
        } else {
            let mut keep = prefilter_generator.generate(storage.len());
            if prefilter.is_empty() {
                for id in 0..storage.len() as u32 {
                    if !deleted.contains(id) {
                        keep.insert(id);
                    }
                }
            } else {
                let indices = prefilter.filter_row_ids(Box::new(storage.row_ids()));
                for index in indices {
                    let id = index as u32;
                    if !deleted.contains(id) {
                        keep.insert(id);
                    }
                }
            }
            let remained = keep.count_ones();
            if remained == storage.len() {
                drop(keep);
                self.search_graph(
                    params,
                    None,
                    &mut search_generator,
                    dist_calc,
                    storage.len(),
                )?
            } else if remained < self.len() * 10 / 100 {
                self.flat_search(k, keep, params, dist_calc)
            } else {
                self.search_graph(
                    params,
                    Some(&keep),
                    &mut search_generator,
                    dist_calc,
                    storage.len(),
                )?
            }
        };

        let _ = self.inner.visited_generator_queue.push(prefilter_generator);
        let _ = self.inner.visited_generator_queue.push(search_generator);

        results_to_batch(results, storage, k, params)
    }
}

fn held_node<'a>(
    image: &DiskSectorImage,
    node: &'a HeldNode,
) -> Result<super::layout::NodeRef<'a>> {
    disk::node_in_sector(
        node.page.bytes(),
        node.slot,
        image.node_len as usize,
        image.max_degree as usize,
        image.code_len as usize,
    )
}

fn score_disk_node(
    node: super::layout::NodeRef<'_>,
    id: NodeId,
    code_len: usize,
    score: &CodeScoreFn,
) -> Result<(OrderedFloat, u64)> {
    if node.code().len() != code_len {
        return Err(Error::index(format!(
            "disk node {id} code len {} != {code_len}",
            node.code().len()
        )));
    }
    Ok((score(node.code()).into(), node.row_id()))
}

/// Pop up to `beam_width` frontier nodes into `beam`, which is cleared first.
fn take_beam_into(
    candidates: &mut BinaryHeap<Reverse<OrderedNode>>,
    results: &BinaryHeap<OrderedNode<u64>>,
    beam_width: usize,
    l_search: usize,
    beam: &mut Vec<NodeId>,
) {
    beam.clear();
    while beam.len() < beam_width {
        let Some(Reverse(current)) = candidates.pop() else {
            break;
        };
        let furthest = results
            .peek()
            .map(|node| node.dist)
            .unwrap_or(OrderedFloat(f32::INFINITY));
        if current.dist > furthest && results.len() == l_search {
            if beam.is_empty() {
                candidates.clear();
            }
            break;
        }
        beam.push(current.id);
    }
}

fn admit_disk_candidate(
    candidates: &mut BinaryHeap<Reverse<OrderedNode>>,
    results: &mut BinaryHeap<OrderedNode<u64>>,
    l_search: usize,
    neighbor: NodeId,
    dist: OrderedFloat,
    row_id: u64,
    keep: bool,
) {
    let furthest = results
        .peek()
        .map(|node| node.dist)
        .unwrap_or(OrderedFloat(f32::INFINITY));
    if dist <= furthest || results.len() < l_search {
        if keep {
            let hit = OrderedNode::new(row_id, dist);
            if results.len() < l_search {
                results.push(hit);
            } else if hit.dist < furthest {
                results.pop();
                results.push(hit);
            }
        }
        candidates.push(Reverse(OrderedNode::new(neighbor, dist)));
    }
}

fn disk_hits_to_batch(
    results: Vec<OrderedNode<u64>>,
    k: usize,
    params: &DiskannQueryParams,
) -> Result<RecordBatch> {
    let lower: OrderedFloat = params.lower_bound.unwrap_or(f32::MIN).into();
    let upper: OrderedFloat = params.upper_bound.unwrap_or(f32::MAX).into();
    let (row_ids, dists): (Vec<_>, Vec<_>) = results
        .into_iter()
        .filter(|hit| hit.dist >= lower && hit.dist < upper)
        .map(|hit| (hit.id, hit.dist.0))
        .unique_by(|hit| hit.0)
        .take(k)
        .unzip();
    Ok(RecordBatch::try_new(
        VECTOR_RESULT_SCHEMA.clone(),
        vec![
            Arc::new(Float32Array::from(dists)),
            Arc::new(UInt64Array::from(row_ids)),
        ],
    )?)
}

pub(crate) fn results_to_batch(
    results: Vec<OrderedNode>,
    storage: &impl VectorStore,
    k: usize,
    params: &DiskannQueryParams,
) -> Result<RecordBatch> {
    let lower: OrderedFloat = params.lower_bound.unwrap_or(f32::MIN).into();
    let upper: OrderedFloat = params.upper_bound.unwrap_or(f32::MAX).into();
    let (row_ids, dists): (Vec<_>, Vec<_>) = results
        .into_iter()
        .filter(|r| r.dist >= lower && r.dist < upper)
        .map(|r| (storage.row_id(r.id), r.dist.0))
        .unique_by(|r| r.0)
        .take(k)
        .unzip();
    let row_ids = Arc::new(UInt64Array::from(row_ids));
    let distances = Arc::new(Float32Array::from(dists));
    Ok(RecordBatch::try_new(
        VECTOR_RESULT_SCHEMA.clone(),
        vec![distances, row_ids],
    )?)
}

// The `Vamana::` paths below are deliberate: writing `Self::` would forward
// back into this trait impl instead of the inherent method of the same name.
#[allow(clippy::use_self)]
impl IvfSubIndex for Vamana {
    type BuildParams = DiskannBuildParams;
    type QueryParams = DiskannQueryParams;

    fn load(data: RecordBatch) -> Result<Self>
    where
        Self: Sized,
    {
        if data.num_rows() == 0 {
            return Ok(Self::empty());
        }

        let (loaded, metadata) = decode_graph(data)?;
        let loaded = from_parts(
            metadata.params.clone(),
            VamanaGraph::Loaded(Arc::new(loaded)),
            metadata.entry_point,
            metadata.deleted.clone(),
        );
        if metadata.params.storage != DiskannStorageType::Disk {
            return Ok(loaded);
        }
        let placement = match (
            metadata.sector_buffer_base,
            metadata.num_sectors,
            metadata.node_len,
            metadata.nodes_per_sector,
            metadata.max_degree_slots,
            metadata.code_len,
        ) {
            (
                Some(sector_buffer_base),
                Some(num_sectors),
                Some(node_len),
                Some(nodes_per_sector),
                Some(max_degree),
                Some(code_len),
            ) => Some(DiskPlacement {
                sector_buffer_base,
                num_sectors,
                entry_point: metadata.entry_point,
                node_len,
                nodes_per_sector,
                max_degree,
                code_len,
                num_nodes: metadata.num_nodes,
            }),
            _ => None,
        };
        Ok(match placement {
            Some(placement) => with_placement(loaded, placement),
            None => loaded,
        })
    }

    fn name() -> &'static str {
        DISKANN_TYPE
    }

    fn metadata_key() -> &'static str {
        DISKANN_METADATA_KEY
    }

    fn index_on_full_precision() -> bool {
        true
    }

    fn disk_sector_image(&self) -> Option<Arc<DiskSectorImage>> {
        Vamana::disk_sector_image(self)
    }

    fn disk_placement(&self) -> Option<DiskPlacement> {
        Vamana::disk_placement(self)
    }

    fn stores_quantization_in_graph(params: &DiskannBuildParams) -> bool {
        params.storage == DiskannStorageType::Disk
    }

    fn with_disk_records(self, codes: Vec<Vec<u8>>) -> Result<Self> {
        let inner = self.inner.as_ref();
        let Some(row_ids) = inner.deferred_disk_pack.as_ref() else {
            return Err(Error::internal(
                "disk RQ records require a disk build that deferred its sector pack".to_string(),
            ));
        };
        let n = row_ids.len();
        if n == 0 {
            return Ok(self);
        }
        if codes.len() != n {
            return Err(Error::invalid_input(format!(
                "disk RQ records {} != graph nodes {n}",
                codes.len()
            )));
        }
        let VamanaGraph::Built(graph) = &inner.graph else {
            return Err(Error::internal(
                "disk RQ records can only be packed onto a freshly built graph".to_string(),
            ));
        };
        // The build captured `row_ids` in old id space; `entry_point` and the
        // adjacency are in that same space, so this is the single pack.
        let packed = disk::pack_disk_graph(
            &graph.neighbors,
            inner.entry_point,
            &codes,
            row_ids,
            inner.params.max_degree(),
            inner.params.page_order,
        )?;
        Ok(with_packed(self, packed))
    }

    async fn search_from_source(
        &self,
        source: &dyn disk::SectorSource,
        k: usize,
        l_search: usize,
        beam_width: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        score: Arc<dyn Fn(&[u8]) -> f32 + Send + Sync>,
        accept_row: Arc<dyn Fn(u64) -> bool + Send + Sync>,
    ) -> Result<RecordBatch> {
        let params = DiskannQueryParams {
            l_search,
            lower_bound,
            upper_bound,
            dist_q_c: 0.0,
            approx_mode: crate::vector::ApproxMode::Normal,
            beam_width,
        };
        Vamana::search_from_source(self, source, k, &params, &score, &accept_row).await
    }

    fn schema() -> arrow_schema::SchemaRef {
        arrow_schema::Schema::new(vec![
            VECTOR_ID_FIELD.clone(),
            NEIGHBORS_FIELD.clone(),
            DISTS_FIELD.clone(),
        ])
        .into()
    }

    #[instrument(level = "debug", skip(self, query, storage, prefilter, _metrics))]
    fn search(
        &self,
        query: ArrayRef,
        k: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        _metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        let dist_calc = storage.dist_calculator(query, params.dist_q_c);
        self.search_with_calculator(k, &params, storage, prefilter, &dist_calc)
    }

    #[instrument(
        level = "debug",
        skip(self, query, storage, prefilter, _metrics, residual, scratch)
    )]
    fn search_with_scratch(
        &self,
        query: ArrayRef,
        k: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        _metrics: &dyn MetricsCollector,
        residual: Option<QueryResidual<'_>>,
        scratch: &mut QueryScratch,
    ) -> Result<RecordBatch> {
        let dist_calc = storage.dist_calculator_with_scratch(
            query,
            params.dist_q_c,
            residual,
            &mut scratch.query_f32,
            DistanceCalculatorOptions {
                approx_mode: params.approx_mode,
            },
        );
        self.search_with_calculator(k, &params, storage, prefilter, &dist_calc)
    }

    fn index_vectors(storage: &impl VectorStore, params: Self::BuildParams) -> Result<Self>
    where
        Self: Sized,
    {
        if params.build_precision == DiskannBuildPrecision::F16 {
            if !cfg!(feature = "fp16kernels") {
                tracing::warn!(
                    "diskann build_precision=f16 needs the fp16kernels feature; \
                     falling back to f32 vectors"
                );
            } else if let Some(flat) = storage.as_any().downcast_ref::<FlatFloatStorage>() {
                let half = flat.to_f16()?;
                if let Some(half) = half {
                    return build_vamana(&half, params);
                }
            }
        }
        build_vamana(storage, params)
    }

    fn remap(&self, _mapping: &RowAddrRemap, store: &impl VectorStore) -> Result<Self>
    where
        Self: Sized,
    {
        if store.len() == self.len() {
            return Ok(self.clone());
        }
        Err(Error::not_supported(
            "DiskANN remap that changes partition size needs optimize/merge rebuild \
             (full-precision vectors are not stored in the index)"
                .to_string(),
        ))
    }

    fn to_batch(&self) -> Result<RecordBatch> {
        if self.inner.packed.is_some() {
            // Neighbors and row ids live in sectors. The Arrow batch only carries
            // metadata; its row count is not the partition cardinality.
            return encode_graph(&VamanaGraphBuilder::with_capacity(0), &self.metadata());
        }
        match &self.inner.graph {
            VamanaGraph::Loaded(graph) => {
                let metadata = serde_json::to_string(&self.metadata())
                    .map_err(|e| Error::index(format!("Failed to encode DiskANN metadata: {e}")))?;
                let mut schema_metadata = graph.batch.schema_ref().metadata().clone();
                schema_metadata.insert(DISKANN_METADATA_KEY.to_string(), metadata);
                let schema = graph
                    .batch
                    .schema()
                    .as_ref()
                    .clone()
                    .with_metadata(schema_metadata);
                Ok(graph.batch.clone().with_schema(Arc::new(schema))?)
            }
            VamanaGraph::Built(graph) => encode_graph(graph, &self.metadata()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};

    use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array, RecordBatch};
    use bytes::Bytes;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_linalg::distance::DistanceType;
    use lance_testing::datagen::generate_random_array;

    use super::{Vamana, VamanaLinking, build_vamana, build_vamana_linking, find_medoid};
    use crate::metrics::NoOpMetricsCollector;
    use crate::prefilter::NoFilter;
    use crate::vector::VECTOR_RESULT_SCHEMA;
    use crate::vector::diskann::params::{
        DiskannBuildParams, DiskannBuildPrecision, DiskannQueryParams,
    };
    use crate::vector::diskann::search::{SearchScratch, vamana_search};
    use crate::vector::flat::storage::FlatFloatStorage;
    use crate::vector::graph::VisitedGenerator;
    use crate::vector::storage::{
        DistCalculator, DistanceCalculatorOptions, QueryResidual, QueryScratch, VectorStore,
    };
    use crate::vector::v3::subindex::IvfSubIndex;

    fn l2_store(n: usize, dim: usize) -> (FixedSizeListArray, FlatFloatStorage) {
        let data = generate_random_array(n * dim);
        let fsl = FixedSizeListArray::try_new_from_values(data, dim as i32).unwrap();
        let store = FlatFloatStorage::new(fsl.clone(), DistanceType::L2);
        (fsl, store)
    }

    fn search_ids(
        vamana: &Vamana,
        store: &FlatFloatStorage,
        query: ArrayRef,
        l_search: usize,
        k: usize,
    ) -> Vec<u32> {
        let dist_calc = store.dist_calculator(query, 0.0);
        let mut vis_gen = VisitedGenerator::new(store.len().max(1));
        let mut visited = vis_gen.generate(store.len().max(1));
        let mut scratch = SearchScratch::new();
        vamana_search(
            vamana.graph(),
            vamana.entry_point(),
            &dist_calc,
            l_search,
            None,
            None,
            &mut visited,
            &mut scratch,
        )
        .into_iter()
        .take(k)
        .map(|n| n.id)
        .collect()
    }

    fn brute_force_topk(store: &FlatFloatStorage, query: ArrayRef, k: usize) -> Vec<u32> {
        let dist_calc = store.dist_calculator(query, 0.0);
        let mut all: Vec<(f32, u32)> = (0..store.len() as u32)
            .map(|id| (dist_calc.distance(id), id))
            .collect();
        all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        all.into_iter().take(k).map(|(_, id)| id).collect()
    }

    #[test]
    fn empty_and_singleton() {
        const DIM: usize = 8;
        let empty_fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(0), DIM as i32).unwrap();
        let empty_store = FlatFloatStorage::new(empty_fsl, DistanceType::L2);
        let empty = build_vamana(&empty_store, DiskannBuildParams::default()).unwrap();
        assert_eq!(empty.len(), 0);

        let query: ArrayRef = Arc::new(Float32Array::from(vec![0.0; DIM]));
        let results = search_ids(&empty, &empty_store, query, 10, 10);
        assert!(results.is_empty(), "empty graph search must return empty");

        let (fsl, store) = l2_store(1, DIM);
        let one = build_vamana(&store, DiskannBuildParams::default()).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one.entry_point(), 0);
        assert!(
            one.neighbors(0).is_empty(),
            "singleton must have no out-edges"
        );

        let results = search_ids(&one, &store, fsl.value(0), 10, 10);
        assert_eq!(results.as_slice(), &[0]);
    }

    #[test]
    fn degree_never_exceeds_max_degree() {
        const N: usize = 64;
        const DIM: usize = 8;
        const R: usize = 8;
        let (_fsl, store) = l2_store(N, DIM);
        let params = DiskannBuildParams::default().with_r(R);
        let max_degree = params.max_degree();
        assert_eq!(max_degree, 11, "ceil(8 * 1.3) == 11");

        let vamana = build_vamana(&store, params).unwrap();
        assert_eq!(vamana.len(), N);
        for id in 0..N as u32 {
            let degree = vamana.neighbors(id).len();
            assert!(
                degree <= max_degree,
                "node {id} out-degree {degree} exceeds max_degree {max_degree}"
            );
        }
    }

    #[test]
    fn build_is_deterministic() {
        const N: usize = 64;
        const DIM: usize = 8;
        let (_fsl, store) = l2_store(N, DIM);
        let params = DiskannBuildParams::default();
        let a = build_vamana(&store, params.clone()).unwrap();
        let b = build_vamana(&store, params).unwrap();
        assert_eq!(a.len(), b.len());
        assert_eq!(a.entry_point(), b.entry_point());
        assert_eq!(neighbor_lists(&a), neighbor_lists(&b));
    }

    fn neighbor_lists(vamana: &Vamana) -> Vec<Vec<u32>> {
        (0..vamana.len() as u32)
            .map(|id| vamana.neighbors(id).to_vec())
            .collect()
    }

    fn small_build_params() -> DiskannBuildParams {
        DiskannBuildParams::default().with_l_build(16).with_r(8)
    }

    #[test]
    fn minibatch_of_one_matches_serial_build() {
        const N: usize = 48;
        const DIM: usize = 8;
        let (_fsl, store) = l2_store(N, DIM);
        let params = small_build_params();
        let serial = build_vamana_linking(&store, params.clone(), VamanaLinking::Serial).unwrap();
        let batch =
            build_vamana_linking(&store, params, VamanaLinking::Minibatch { width: 1 }).unwrap();
        assert_eq!(serial.entry_point(), batch.entry_point());
        assert_eq!(neighbor_lists(&serial), neighbor_lists(&batch));
    }

    #[test]
    fn parallel_minibatch_build_is_deterministic() {
        const N: usize = 48;
        const DIM: usize = 8;
        let (_fsl, store) = l2_store(N, DIM);
        let params = small_build_params();
        let linking = VamanaLinking::Minibatch { width: 4 };
        let a = build_vamana_linking(&store, params.clone(), linking).unwrap();
        let b = build_vamana_linking(&store, params, linking).unwrap();
        assert_eq!(a.entry_point(), b.entry_point());
        assert_eq!(neighbor_lists(&a), neighbor_lists(&b));
        let max_degree = a.params().max_degree();
        for id in 0..N as u32 {
            assert!(
                a.neighbors(id).len() <= max_degree,
                "node {id} degree {} exceeds {max_degree}",
                a.neighbors(id).len()
            );
        }
    }

    #[test]
    fn parallel_minibatch_recall_stays_above_half() {
        const N: usize = 128;
        const DIM: usize = 16;
        const NQ: usize = 10;
        const K: usize = 10;
        const L_SEARCH: usize = 32;
        let (fsl, store) = l2_store(N, DIM);
        let params = DiskannBuildParams::default().with_l_build(32).with_r(16);
        let vamana =
            build_vamana_linking(&store, params, VamanaLinking::Minibatch { width: 4 }).unwrap();

        let mut recall_sum = 0.0f32;
        for q in 0..NQ {
            let query = fsl.value(q);
            let truth: HashSet<u32> = brute_force_topk(&store, query.clone(), K)
                .into_iter()
                .collect();
            let hits = search_ids(&vamana, &store, query, L_SEARCH, K)
                .into_iter()
                .filter(|id| truth.contains(id))
                .count();
            recall_sum += hits as f32 / K as f32;
        }
        let mean_recall = recall_sum / NQ as f32;
        assert!(
            mean_recall >= 0.5,
            "parallel minibatch mean recall {mean_recall} below 0.5"
        );
    }

    #[test]
    fn recall_at_10_l2_small() {
        const N: usize = 256;
        const DIM: usize = 16;
        const NQ: usize = 20;
        const K: usize = 10;
        const L_SEARCH: usize = 64;
        let (fsl, store) = l2_store(N, DIM);
        let vamana = build_vamana(&store, DiskannBuildParams::default()).unwrap();

        let mut recall_sum = 0.0f32;
        for q in 0..NQ {
            let query = fsl.value(q);
            let truth: HashSet<u32> = brute_force_topk(&store, query.clone(), K)
                .into_iter()
                .collect();
            let hits = search_ids(&vamana, &store, query, L_SEARCH, K)
                .into_iter()
                .filter(|id| truth.contains(id))
                .count();
            recall_sum += hits as f32 / K as f32;
        }
        let mean_recall = recall_sum / NQ as f32;
        assert!(
            mean_recall >= 0.5,
            "mean recall {mean_recall} below 0.5 (k={K}, l_search={L_SEARCH}, nq={NQ})"
        );
    }

    #[test]
    fn medoid_is_found_on_f16_storage() {
        const DIM: usize = 4;
        // Three far-apart axis clusters; the medoid is a point near the origin.
        let mut values = Vec::new();
        for id in 0..30 {
            let mut vector = vec![0.0f32; DIM];
            vector[id % 3] = if id < 3 { 4.0 } else { 1.0 };
            values.extend(vector);
        }
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
            .unwrap();
        let store = FlatFloatStorage::new(fsl, DistanceType::L2);
        let half = store.to_f16().unwrap().expect("f32 storage converts");
        assert_eq!(find_medoid(&store).unwrap(), find_medoid(&half).unwrap());
    }

    #[test]
    fn f16_build_precision_matches_f32_recall() {
        const N: usize = 256;
        const DIM: usize = 16;
        const NQ: usize = 20;
        const K: usize = 10;
        const L_SEARCH: usize = 64;
        let (fsl, store) = l2_store(N, DIM);
        let full = build_vamana(&store, DiskannBuildParams::default()).unwrap();
        let narrow = Vamana::index_vectors(
            &store,
            DiskannBuildParams::default().with_build_precision(DiskannBuildPrecision::F16),
        )
        .unwrap();
        assert_eq!(narrow.len(), full.len());

        let mean_recall = |vamana: &Vamana| {
            let mut recall_sum = 0.0f32;
            for q in 0..NQ {
                let query = fsl.value(q);
                let truth: HashSet<u32> = brute_force_topk(&store, query.clone(), K)
                    .into_iter()
                    .collect();
                let hits = search_ids(vamana, &store, query, L_SEARCH, K)
                    .into_iter()
                    .filter(|id| truth.contains(id))
                    .count();
                recall_sum += hits as f32 / K as f32;
            }
            recall_sum / NQ as f32
        };
        let full_recall = mean_recall(&full);
        let narrow_recall = mean_recall(&narrow);
        assert!(
            narrow_recall + 0.05 >= full_recall,
            "f16 recall {narrow_recall} vs f32 {full_recall}"
        );
        assert!(
            narrow_recall >= 0.5,
            "f16 mean recall {narrow_recall} below 0.5"
        );
    }

    fn query_params(l_search: usize) -> DiskannQueryParams {
        DiskannQueryParams {
            l_search,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            approx_mode: crate::vector::ApproxMode::Normal,
            beam_width: 1,
        }
    }

    fn search_row_ids(
        vamana: &Vamana,
        store: &FlatFloatStorage,
        query: ArrayRef,
        k: usize,
        l_search: usize,
    ) -> Vec<u64> {
        use arrow::array::AsArray;
        use arrow::datatypes::UInt64Type;
        use lance_core::ROW_ID;

        let batch = vamana
            .search(
                query,
                k,
                query_params(l_search),
                store,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
            )
            .unwrap();
        batch[ROW_ID].as_primitive::<UInt64Type>().values().to_vec()
    }

    #[test]
    fn to_batch_load_preserves_neighbors_and_search() {
        const N: usize = 128;
        const DIM: usize = 16;
        const K: usize = 10;
        const L_SEARCH: usize = 64;
        let (fsl, store) = l2_store(N, DIM);
        let built = Vamana::index_vectors(&store, DiskannBuildParams::default()).unwrap();
        assert!(!matches!(
            built.graph(),
            crate::vector::diskann::graph::VamanaGraph::Loaded(_)
        ));

        let batch = built.to_batch().unwrap();
        let loaded = Vamana::load(batch).unwrap();
        assert!(matches!(
            loaded.graph(),
            crate::vector::diskann::graph::VamanaGraph::Loaded(_)
        ));
        assert_eq!(loaded.len(), built.len());
        assert_eq!(loaded.entry_point(), built.entry_point());
        for id in 0..N as u32 {
            assert_eq!(
                loaded.neighbors(id),
                built.neighbors(id),
                "neighbor list mismatch at node {id} after load"
            );
        }

        let query = fsl.value(0);
        let built_ids = search_row_ids(&built, &store, query.clone(), K, L_SEARCH);
        let loaded_ids = search_row_ids(&loaded, &store, query, K, L_SEARCH);
        assert_eq!(built_ids, loaded_ids);

        // Loaded to_batch must round-trip (IVF partition cache re-serializes).
        let reloaded = Vamana::load(loaded.to_batch().unwrap()).unwrap();
        assert_eq!(
            search_row_ids(&reloaded, &store, fsl.value(0), K, L_SEARCH),
            loaded_ids
        );
        for id in 0..N as u32 {
            assert_eq!(reloaded.neighbors(id), built.neighbors(id));
        }
    }

    #[test]
    fn load_rejects_misaligned_vector_id() {
        use arrow::array::AsArray;
        use arrow::datatypes::UInt32Type;
        use arrow_array::{RecordBatch, UInt32Array};
        use lance_core::Error;

        const N: usize = 64;
        const DIM: usize = 8;
        let (_fsl, store) = l2_store(N, DIM);
        let built = Vamana::index_vectors(&store, DiskannBuildParams::default()).unwrap();
        let batch = built.to_batch().unwrap();

        let mut ids = batch
            .column(0)
            .as_primitive::<UInt32Type>()
            .values()
            .to_vec();
        ids[0] = ids.len() as u32;
        let mut columns = batch.columns().to_vec();
        columns[0] = Arc::new(UInt32Array::from(ids));
        let corrupted = RecordBatch::try_new(batch.schema(), columns).unwrap();

        let err = Vamana::load(corrupted).unwrap_err();
        assert!(matches!(err, Error::Index { .. }));
        assert!(
            err.to_string().contains("__vector_id"),
            "error should mention __vector_id, got {err}"
        );
    }

    #[test]
    fn load_empty_batch_returns_empty_graph() {
        let empty = Vamana::load(arrow_array::RecordBatch::new_empty(Vamana::schema())).unwrap();
        assert!(empty.is_empty());
        let empty_fsl = FixedSizeListArray::try_new_from_values(
            lance_testing::datagen::generate_random_array(0),
            8,
        )
        .unwrap();
        let empty_store = FlatFloatStorage::new(empty_fsl, DistanceType::L2);
        let query: ArrayRef = Arc::new(Float32Array::from(vec![0.0; 8]));
        let batch = empty
            .search(
                query,
                10,
                query_params(10),
                &empty_store,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
            )
            .unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(batch.schema(), *VECTOR_RESULT_SCHEMA);
    }

    #[test]
    fn search_rejects_l_search_less_than_k() {
        use lance_core::Error;

        const N: usize = 32;
        const DIM: usize = 8;
        let (fsl, store) = l2_store(N, DIM);
        let vamana = Vamana::index_vectors(&store, DiskannBuildParams::default()).unwrap();
        let err = vamana
            .search(
                fsl.value(0),
                10,
                query_params(4),
                &store,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
            )
            .unwrap_err();
        assert!(matches!(err, Error::Index { .. }));
        assert!(
            err.to_string().contains("l_search"),
            "error should mention l_search, got {err}"
        );
    }

    #[test]
    fn remap_same_len_clones_size_change_unsupported() {
        use lance_core::Error;
        use lance_core::utils::row_addr_remap::RowAddrRemap;

        const N: usize = 32;
        const DIM: usize = 8;
        let (_fsl, store) = l2_store(N, DIM);
        let vamana = Vamana::index_vectors(&store, DiskannBuildParams::default()).unwrap();
        let remapped = vamana.remap(&RowAddrRemap::empty(), &store).unwrap();
        assert_eq!(remapped.len(), vamana.len());
        for id in 0..N as u32 {
            assert_eq!(remapped.neighbors(id), vamana.neighbors(id));
        }

        let (_small_fsl, small_store) = l2_store(N / 2, DIM);
        let err = vamana
            .remap(&RowAddrRemap::empty(), &small_store)
            .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
    }

    #[test]
    fn index_on_full_precision_is_true() {
        assert!(Vamana::index_on_full_precision());
    }

    #[test]
    fn disk_build_preserves_row_ids_and_searches() {
        use lance_core::Error;

        use crate::vector::diskann::DiskannStorageType;

        const N: usize = 40;
        const DIM: usize = 8;
        let (fsl, store) = l2_store(N, DIM);
        let disk_params = DiskannBuildParams::default()
            .with_r(8)
            .with_l_build(16)
            .with_storage(DiskannStorageType::Disk);
        let disk = Vamana::index_vectors(&store, disk_params.clone()).unwrap();
        assert!(
            disk.disk_sector_image().is_none(),
            "the sector pack is deferred until the RQ codes arrive"
        );
        let codes: Vec<Vec<u8>> = (0..N)
            .map(|id| (id as f32).to_le_bytes().to_vec())
            .collect();
        let disk = disk.with_disk_records(codes.clone()).unwrap();
        let image = disk
            .disk_sector_image()
            .expect("with_disk_records packs the sector image");
        assert_eq!(image.num_nodes as usize, N);
        assert_eq!(image.code_len as usize, 4);
        assert_eq!(image.bytes.len() % 4096, 0);
        for (new_id, old_id) in image.new_to_old.iter().enumerate() {
            assert_eq!(image.row_ids[new_id], store.row_id(*old_id));
        }
        // The deferred pack must equal one direct pack over the same inputs:
        // same adjacency, entry point, codes and row-id mapping.
        let super::VamanaGraph::Built(built) = disk.graph() else {
            panic!("disk build keeps its in-memory graph");
        };
        let row_ids: Vec<u64> = (0..N as u32).map(|id| store.row_id(id)).collect();
        let expected = crate::vector::diskann::disk::pack_disk_graph(
            &built.neighbors,
            disk.entry_point(),
            &codes,
            &row_ids,
            disk_params.max_degree(),
            disk_params.page_order,
        )
        .unwrap();
        assert_eq!(image.bytes, expected.bytes);
        assert_eq!(image.new_to_old, expected.new_to_old);
        assert_eq!(image.row_ids, expected.row_ids);
        assert_eq!(image.entry_point, expected.entry_point);
        // Codes only arrive once; a second pack has no deferred inputs left.
        let err = disk
            .clone()
            .with_disk_records(vec![Vec::new(); N])
            .unwrap_err();
        assert!(matches!(err, Error::Internal { .. }), "{err}");
        let memory =
            Vamana::index_vectors(&store, disk_params.with_storage(DiskannStorageType::Memory))
                .unwrap();
        let query = fsl.value(0);
        let disk_ids = search_row_ids(&disk, &store, query.clone(), 5, 20);
        let memory_ids = search_row_ids(&memory, &store, query, 5, 20);
        assert_eq!(disk_ids[0], memory_ids[0]);
    }

    fn top1_id_and_dist(batch: &RecordBatch) -> (u64, f32) {
        use crate::vector::DIST_COL;
        use arrow::array::AsArray;
        use arrow::datatypes::{Float32Type, UInt64Type};
        use lance_core::ROW_ID;

        assert!(batch.num_rows() >= 1, "expected at least one search result");
        (
            batch[ROW_ID].as_primitive::<UInt64Type>().value(0),
            batch[DIST_COL].as_primitive::<Float32Type>().value(0),
        )
    }

    /// Forwards L2 [`FlatFloatStorage`] and counts `dist_calculator_with_scratch`.
    #[derive(Clone)]
    struct ScratchRecordingStore {
        inner: FlatFloatStorage,
        scratch_hits: Arc<std::sync::atomic::AtomicU32>,
    }

    impl ScratchRecordingStore {
        fn new(inner: FlatFloatStorage) -> Self {
            Self {
                inner,
                scratch_hits: Arc::new(std::sync::atomic::AtomicU32::new(0)),
            }
        }

        fn scratch_hits(&self) -> u32 {
            self.scratch_hits.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl VectorStore for ScratchRecordingStore {
        type DistanceCalculator<'a> = <FlatFloatStorage as VectorStore>::DistanceCalculator<'a>;

        fn as_any(&self) -> &dyn std::any::Any {
            self.inner.as_any()
        }

        fn schema(&self) -> &arrow_schema::SchemaRef {
            self.inner.schema()
        }

        fn to_batches(&self) -> lance_core::Result<impl Iterator<Item = RecordBatch> + Send> {
            self.inner.to_batches()
        }

        fn len(&self) -> usize {
            self.inner.len()
        }

        fn distance_type(&self) -> DistanceType {
            self.inner.distance_type()
        }

        fn row_id(&self, id: u32) -> u64 {
            self.inner.row_id(id)
        }

        fn row_ids(&self) -> impl Iterator<Item = &u64> {
            self.inner.row_ids()
        }

        fn append_batch(
            &self,
            batch: RecordBatch,
            vector_column: &str,
        ) -> lance_core::Result<Self> {
            Ok(Self {
                inner: self.inner.append_batch(batch, vector_column)?,
                scratch_hits: Arc::clone(&self.scratch_hits),
            })
        }

        fn dist_calculator(&self, query: ArrayRef, dist_q_c: f32) -> Self::DistanceCalculator<'_> {
            self.inner.dist_calculator(query, dist_q_c)
        }

        fn dist_calculator_from_id(&self, id: u32) -> Self::DistanceCalculator<'_> {
            self.inner.dist_calculator_from_id(id)
        }

        fn dist_calculator_with_scratch<'a>(
            &'a self,
            query: ArrayRef,
            dist_q_c: f32,
            residual: Option<QueryResidual<'a>>,
            f32_scratch: &'a mut Vec<f32>,
            options: DistanceCalculatorOptions,
        ) -> Self::DistanceCalculator<'a> {
            self.scratch_hits
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner
                .dist_calculator_with_scratch(query, dist_q_c, residual, f32_scratch, options)
        }
    }

    #[test]
    fn search_with_scratch_matches_search_top1_when_dist_q_c_nonzero() {
        const N: usize = 64;
        const DIM: usize = 8;
        const K: usize = 1;
        const L_SEARCH: usize = 16;
        const DIST_Q_C: f32 = 1.5;

        let (fsl, store) = l2_store(N, DIM);
        let vamana = Vamana::index_vectors(&store, DiskannBuildParams::default()).unwrap();
        let store = ScratchRecordingStore::new(store);
        let query = fsl.value(0);
        let mut params = query_params(L_SEARCH);
        params.dist_q_c = DIST_Q_C;

        let baseline = vamana
            .search(
                query.clone(),
                K,
                params,
                &store,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
            )
            .unwrap();

        let mut scratch = QueryScratch::new();
        let with_scratch = vamana
            .search_with_scratch(
                query,
                K,
                params,
                &store,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
                Some(QueryResidual::Centroid(fsl.value(1).as_ref())),
                &mut scratch,
            )
            .unwrap();

        assert!(
            store.scratch_hits() >= 1,
            "search_with_scratch must build dist_calculator_with_scratch (hits={})",
            store.scratch_hits()
        );
        assert_eq!(top1_id_and_dist(&with_scratch), top1_id_and_dist(&baseline));
    }

    #[test]
    fn search_with_scratch_residual_none_matches_search_top1() {
        const N: usize = 64;
        const DIM: usize = 8;
        const K: usize = 1;
        const L_SEARCH: usize = 16;

        let (fsl, store) = l2_store(N, DIM);
        let vamana = Vamana::index_vectors(&store, DiskannBuildParams::default()).unwrap();
        let query = fsl.value(0);
        let mut params = query_params(L_SEARCH);
        params.dist_q_c = 2.25;

        let baseline = vamana
            .search(
                query.clone(),
                K,
                params,
                &store,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
            )
            .unwrap();

        let mut scratch = QueryScratch::new();
        let with_scratch = vamana
            .search_with_scratch(
                query,
                K,
                params,
                &store,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
                None,
                &mut scratch,
            )
            .unwrap();

        assert_eq!(top1_id_and_dist(&with_scratch), top1_id_and_dist(&baseline));
    }

    // Regression test: on partitions whose sector count exceeds the page
    // cache budget, a preload batch evicts pages it just inserted, and the
    // old `with_cached_node` lookup failed with "was not cached after its
    // sector was read". Node access must instead re-read the sector.
    #[tokio::test]
    async fn disk_search_survives_page_cache_eviction() {
        use std::sync::Mutex;

        use super::{CodeScoreFn, from_parts, with_packed, with_placement};
        use crate::vector::diskann::disk::{DiskPlacement, MemorySectorSource};
        use crate::vector::diskann::params::DiskannPageOrder;
        use arrow_array::cast::AsArray;

        let n = 1024;
        let mut neighbors = Vec::with_capacity(n);
        for id in 0..n {
            let mut nbrs = Vec::new();
            if id > 0 {
                nbrs.push((id - 1) as super::super::NodeId);
            }
            if id + 1 < n {
                nbrs.push((id + 1) as super::super::NodeId);
            }
            neighbors.push(nbrs);
        }
        let row_ids: Vec<u64> = (0..n as u64).map(|id| 1000 + id).collect();
        // Distance = node id, so the top-k closest nodes to the entry are 0..k.
        let codes: Vec<Vec<u8>> = (0..n)
            .map(|id| (id as f32).to_le_bytes().to_vec())
            .collect();
        let image = crate::vector::diskann::disk::pack_disk_graph(
            &neighbors,
            0,
            &codes,
            &row_ids,
            2,
            DiskannPageOrder::Identity,
        )
        .unwrap();
        assert!(
            image.bytes.len() / disk_sector_len() > 2,
            "fixture should span more pages than the tiny cache below holds"
        );

        let vamana = from_parts(
            DiskannBuildParams::default(),
            super::VamanaGraph::Built(super::VamanaGraphBuilder::with_capacity(0)),
            image.entry_point,
            Default::default(),
        );
        let vamana = with_packed(
            vamana,
            crate::vector::diskann::disk::DiskSectorImage {
                bytes: Bytes::new(),
                row_ids: image.row_ids.clone(),
                new_to_old: Vec::new(),
                entry_point: image.entry_point,
                node_len: image.node_len,
                nodes_per_sector: image.nodes_per_sector,
                max_degree: image.max_degree,
                code_len: image.code_len,
                num_nodes: image.num_nodes,
            },
        );
        let mut vamana = with_placement(
            vamana,
            DiskPlacement {
                sector_buffer_base: 0,
                num_sectors: (image.bytes.len() / disk_sector_len()) as u32,
                entry_point: image.entry_point,
                node_len: image.node_len,
                nodes_per_sector: image.nodes_per_sector,
                max_degree: image.max_degree,
                code_len: image.code_len,
                num_nodes: image.num_nodes,
            },
        );
        {
            let core = Arc::get_mut(&mut vamana.inner).expect("sole owner after construction");
            core.node_cache = Mutex::new(
                crate::vector::diskann::disk::PageCache::with_page_capacity(2),
            );
        }

        let source = MemorySectorSource::new(image.bytes.clone());
        let params = DiskannQueryParams {
            l_search: 64,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            approx_mode: crate::vector::ApproxMode::Normal,
            beam_width: 4,
        };
        let score: CodeScoreFn = Arc::new(|code| f32::from_le_bytes(code[..4].try_into().unwrap()));
        let accept: Arc<dyn Fn(u64) -> bool + Send + Sync> = Arc::new(|_| true);
        let batch = vamana
            .search_from_source(&source, 10, &params, &score, &accept)
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), 10);
        let distances = batch
            .column_by_name("_distance")
            .and_then(|col| col.as_primitive_opt::<arrow_array::types::Float32Type>())
            .expect("_distance column");
        let sorted: Vec<f32> = distances.values().iter().copied().collect();
        assert_eq!(sorted.len(), 10);
        for (i, dist) in sorted.iter().enumerate() {
            assert!(
                (dist - i as f32).abs() < 1e-6,
                "dist[{i}]={dist}, expected {i}"
            );
        }
    }

    fn disk_sector_len() -> usize {
        crate::vector::diskann::layout::SECTOR_LEN
    }

    /// Counts reads of each sector. The cache sits in front of a real source,
    /// so this one is the source itself.
    struct SectorReadCounts {
        bytes: Bytes,
        counts: Mutex<Vec<u32>>,
    }

    impl SectorReadCounts {
        fn new(bytes: Bytes) -> Self {
            let n = bytes.len() / disk_sector_len();
            Self {
                bytes,
                counts: Mutex::new(vec![0; n]),
            }
        }

        fn counts(&self) -> Vec<u32> {
            self.counts.lock().expect("sector read counts").clone()
        }
    }

    #[async_trait::async_trait]
    impl crate::vector::diskann::disk::SectorSource for SectorReadCounts {
        async fn read_sector(&self, sector_id: u32) -> lance_core::Result<Bytes> {
            let start = sector_id as usize * disk_sector_len();
            let end = start + disk_sector_len();
            let sector = self.bytes.get(start..end).ok_or_else(|| {
                lance_core::Error::invalid_input(format!(
                    "sector {sector_id} is outside an image of {} bytes",
                    self.bytes.len()
                ))
            })?;
            let mut counts = self.counts.lock().map_err(|_| {
                lance_core::Error::internal("sector read counts were poisoned".to_string())
            })?;
            counts[sector_id as usize] += 1;
            Ok(Bytes::copy_from_slice(sector))
        }
    }

    fn shell_over_image_with_params(
        image: crate::vector::diskann::disk::DiskSectorImage,
        page_capacity: Option<usize>,
        params: DiskannBuildParams,
    ) -> (super::Vamana, Bytes) {
        use super::{from_parts, with_packed, with_placement};
        use crate::vector::diskann::disk::DiskPlacement;

        let bytes = image.bytes.clone();
        let num_sectors = (bytes.len() / disk_sector_len()) as u32;
        let vamana = from_parts(
            params,
            super::VamanaGraph::Built(super::VamanaGraphBuilder::with_capacity(0)),
            image.entry_point,
            Default::default(),
        );
        let vamana = with_packed(
            vamana,
            crate::vector::diskann::disk::DiskSectorImage {
                bytes: Bytes::new(),
                row_ids: image.row_ids.clone(),
                new_to_old: Vec::new(),
                entry_point: image.entry_point,
                node_len: image.node_len,
                nodes_per_sector: image.nodes_per_sector,
                max_degree: image.max_degree,
                code_len: image.code_len,
                num_nodes: image.num_nodes,
            },
        );
        let mut vamana = with_placement(
            vamana,
            DiskPlacement {
                sector_buffer_base: 0,
                num_sectors,
                entry_point: image.entry_point,
                node_len: image.node_len,
                nodes_per_sector: image.nodes_per_sector,
                max_degree: image.max_degree,
                code_len: image.code_len,
                num_nodes: image.num_nodes,
            },
        );
        if let Some(pages) = page_capacity {
            let core = Arc::get_mut(&mut vamana.inner).expect("sole owner after construction");
            core.node_cache = Mutex::new(
                crate::vector::diskann::disk::PageCache::with_page_capacity(pages),
            );
        }
        (vamana, bytes)
    }

    fn id_score() -> super::CodeScoreFn {
        Arc::new(|code| f32::from_le_bytes(code[..4].try_into().unwrap()))
    }

    /// Scoring a round must use the pages just read. A cache smaller than the
    /// round used to evict those pages and read them again inside `cached_score`.
    #[tokio::test]
    async fn disk_round_does_not_reread_pages_it_just_loaded() {
        use crate::vector::diskann::params::DiskannPageOrder;

        // Two nodes per sector, one more sector than the 8 MiB budget, so this
        // graph stays on the page-cache path.
        let nodes_per_sector = 2;
        let budget_pages =
            crate::vector::diskann::disk::PAGE_CACHE_BUDGET_BYTES / disk_sector_len();
        let n = (budget_pages + 1) * nodes_per_sector;
        let mut neighbors = vec![Vec::new(); n];
        neighbors[0] = vec![2, 4, 6, 8];
        let row_ids: Vec<u64> = (0..n as u64).map(|id| 1000 + id).collect();
        let codes: Vec<Vec<u8>> = (0..n)
            .map(|id| (id as f32).to_le_bytes().to_vec())
            .collect();
        let image = crate::vector::diskann::disk::pack_disk_graph(
            &neighbors,
            0,
            &codes,
            &row_ids,
            400,
            DiskannPageOrder::Identity,
        )
        .unwrap();
        assert_eq!(image.nodes_per_sector, 2);
        assert!(image.bytes.len() > crate::vector::diskann::disk::PAGE_CACHE_BUDGET_BYTES);

        let (vamana, bytes) =
            shell_over_image_with_params(image, Some(2), DiskannBuildParams::default());
        let source = SectorReadCounts::new(bytes);
        let params = DiskannQueryParams {
            l_search: 1,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            approx_mode: crate::vector::ApproxMode::Normal,
            beam_width: 4,
        };
        let accept: Arc<dyn Fn(u64) -> bool + Send + Sync> = Arc::new(|_| true);
        let batch = vamana
            .search_from_source(&source, 1, &params, &id_score(), &accept)
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), 1);
        // Node 2 lives on sector 1. The round reads it to score, and must not
        // read it again after a later page in the same round evicts it.
        assert_eq!(source.counts()[1], 1, "counts={:?}", &source.counts()[..6]);
    }

    /// One load call must merge cached pages with freshly read ones: only the
    /// missing sectors hit the source, cached sectors are not re-read, and
    /// every requested node resolves to its own record.
    #[tokio::test]
    async fn load_nodes_merges_cache_hits_with_fresh_reads() {
        use crate::vector::diskann::params::DiskannPageOrder;

        // Two nodes per sector, so 12 nodes span sectors 0..=5.
        let n = 12;
        let mut neighbors = vec![Vec::new(); n];
        neighbors[0] = (1..n).map(|id| id as super::super::NodeId).collect();
        let row_ids: Vec<u64> = (0..n as u64).map(|id| 1000 + id).collect();
        let codes: Vec<Vec<u8>> = (0..n)
            .map(|id| (id as f32).to_le_bytes().to_vec())
            .collect();
        let image = crate::vector::diskann::disk::pack_disk_graph(
            &neighbors,
            0,
            &codes,
            &row_ids,
            400,
            DiskannPageOrder::Identity,
        )
        .unwrap();
        assert_eq!(image.nodes_per_sector, 2);

        let (vamana, bytes) =
            shell_over_image_with_params(image.clone(), None, DiskannBuildParams::default());
        let source = SectorReadCounts::new(bytes);
        let mut scratch = super::LoadScratch::default();
        let mut held = Vec::new();

        // Prime the cache with sectors 1 and 3 (nodes 2, 3 and 6, 7).
        vamana
            .load_nodes(&source, &image, &[2, 3, 6, 7], &mut scratch, &mut held)
            .await
            .unwrap();
        assert_eq!(&source.counts()[..6], &[0, 1, 0, 1, 0, 0]);

        // Load every node: sectors 1 and 3 must come from the cache (still one
        // read each), the rest from one batched source read.
        let ids: Vec<u32> = (0..n as u32).collect();
        vamana
            .load_nodes(&source, &image, &ids, &mut scratch, &mut held)
            .await
            .unwrap();
        assert_eq!(
            &source.counts()[..6],
            &[1, 1, 1, 1, 1, 1],
            "cached sectors must not be re-read"
        );
        assert_eq!(held.len(), n);
        for (index, node) in held.iter().enumerate() {
            assert_eq!(node.id as usize, index);
            let record = super::held_node(&image, node).unwrap();
            assert_eq!(record.row_id(), 1000 + index as u64);
        }
    }
}
