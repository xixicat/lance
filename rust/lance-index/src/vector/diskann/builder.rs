// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Static in-memory Vamana graph construction.

use std::collections::{BinaryHeap, VecDeque};
use std::fmt::Debug;
use std::sync::Arc;

use arrow::array::AsArray;
use arrow_array::{ArrayRef, Float32Array, RecordBatch, UInt64Array, types::Float32Type};
use crossbeam_queue::ArrayQueue;
use itertools::Itertools;
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, Result};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use roaring::RoaringBitmap;
use tracing::instrument;

use super::graph::{VamanaGraph, VamanaGraphBuilder};
use super::params::{DiskannBuildParams, DiskannQueryParams, DiskannStorageType};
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

    /// Metadata persisted in the Arrow batch schema under [`DISKANN_METADATA_KEY`].
    pub fn metadata(&self) -> VamanaMetadata {
        VamanaMetadata {
            entry_point: self.inner.entry_point,
            params: self.inner.params.clone(),
            node_len: None,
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
        // Skipping the visited_generator_queue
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

/// Build an in-memory Vamana graph over `storage`.
///
/// Insert order is a seeded shuffle of `0..n`. Each node is connected by
/// [`vamana_search`] from [`DiskannBuildParams::l_build`], RobustPrune to `r`,
/// and reverse edges (capped by `max_backedges`). Extra `num_iterations`
/// overwrite out-edges.
pub fn build_vamana(storage: &impl VectorStore, params: DiskannBuildParams) -> Result<Vamana> {
    params.validate()?;
    let kind = prune_kind(storage.distance_type())?;
    if params.storage == DiskannStorageType::Disk {
        return Err(Error::not_supported(
            "DiskANN storage=Disk is not supported in this phase".to_string(),
        ));
    }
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
        return Ok(finish(params, graph, entry_point));
    }

    let mut order: Vec<NodeId> = (0..n as NodeId).collect();
    let mut rng = StdRng::seed_from_u64(VAMANA_BUILD_RNG_SEED);
    order.shuffle(&mut rng);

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

    Ok(finish(params, graph, entry_point))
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
    drop(visited);

    let nbrs = robust_prune(
        storage,
        id,
        &mut cands,
        params.r,
        params.alpha,
        params.max_occlusion_size,
        kind,
        prune_scratch,
    )?;
    graph.set_neighbors(id, nbrs.clone());
    add_backedges(graph, storage, id, &nbrs, params, kind, prune_scratch)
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
    let Some(first_vals) = first.as_primitive_opt::<Float32Type>() else {
        return Ok(0);
    };
    let dim = first_vals.len();
    let mut sum = vec![0.0f64; dim];
    for id in 0..n as NodeId {
        let vec = flat.vector(id);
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
    let inv = 1.0 / n as f64;
    let mean: Vec<f32> = sum.iter().map(|s| (*s * inv) as f32).collect();
    let query: ArrayRef = Arc::new(Float32Array::from(mean));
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
    ) -> Vec<OrderedNode> {
        let mut visited = visited_generator.generate(storage_len.max(1));
        let mut scratch = SearchScratch::new();
        vamana_search(
            self.graph(),
            self.entry_point(),
            dist_calc,
            params.l_search,
            bitset,
            self.params().prefetch_distance,
            &mut visited,
            &mut scratch,
        )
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
            )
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
                )
            } else if remained < self.len() * 10 / 100 {
                self.flat_search(k, keep, params, dist_calc)
            } else {
                self.search_graph(
                    params,
                    Some(&keep),
                    &mut search_generator,
                    dist_calc,
                    storage.len(),
                )
            }
        };

        let _ = self.inner.visited_generator_queue.push(prefilter_generator);
        let _ = self.inner.visited_generator_queue.push(search_generator);

        results_to_batch(results, storage, k, params)
    }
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
        Ok(from_parts(
            metadata.params,
            VamanaGraph::Loaded(Arc::new(loaded)),
            metadata.entry_point,
            metadata.deleted,
        ))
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
    use std::sync::Arc;

    use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array, RecordBatch};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_linalg::distance::DistanceType;
    use lance_testing::datagen::generate_random_array;

    use super::{Vamana, build_vamana};
    use crate::metrics::NoOpMetricsCollector;
    use crate::prefilter::NoFilter;
    use crate::vector::VECTOR_RESULT_SCHEMA;
    use crate::vector::diskann::params::{DiskannBuildParams, DiskannQueryParams};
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
        for id in 0..N as u32 {
            assert_eq!(
                a.neighbors(id),
                b.neighbors(id),
                "neighbor list mismatch at node {id}"
            );
        }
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

    fn query_params(l_search: usize) -> DiskannQueryParams {
        DiskannQueryParams {
            l_search,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            approx_mode: crate::vector::ApproxMode::Normal,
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
}
