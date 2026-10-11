// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Online (incremental) Vamana builder.
//!
//! Supports concurrent search while a single writer is appending nodes.
//! Neighbor lists are published via [`ArcSwap`] so search reads are lock-free.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use arc_swap::ArcSwap;
use arrow_array::{ArrayRef, RecordBatch};
use crossbeam_queue::ArrayQueue;
use lance_core::{Error, Result};
use roaring::RoaringBitmap;

use super::NodeId;
use super::builder::{Vamana, apply_backedge, from_parts, new_visited_queue, results_to_batch};
use super::graph::{VamanaGraph, VamanaGraphBuilder};
use super::params::{DiskannBuildParams, DiskannQueryParams, DiskannStorageType};
use super::prune::{PruneScratch, prune_kind, robust_prune};
use super::search::{SearchScratch, vamana_search};
use crate::metrics::MetricsCollector;
use crate::prefilter::PreFilter;
use crate::vector::VECTOR_RESULT_SCHEMA;
use crate::vector::graph::{BorrowingGraph, OrderedNode, Visited, VisitedGenerator};
use crate::vector::storage::{DistCalculator, VectorStore};

/// A node in the online Vamana graph.
///
/// Read-visible neighbor lists use [`ArcSwap`] for lock-free reads. The
/// writer-only ranked heap used during prune is wrapped in a [`Mutex`].
pub struct OnlineVamanaNode {
    neighbors: ArcSwap<Vec<NodeId>>,
    neighbors_ranked: Mutex<Vec<OrderedNode>>,
}

impl OnlineVamanaNode {
    fn empty() -> Self {
        Self {
            neighbors: ArcSwap::from_pointee(Vec::new()),
            neighbors_ranked: Mutex::new(Vec::new()),
        }
    }

    fn publish(&self, nbrs: Vec<NodeId>, ranked: Vec<OrderedNode>) {
        *self
            .neighbors_ranked
            .lock()
            .expect("neighbors_ranked mutex poisoned") = ranked;
        self.neighbors.store(Arc::new(nbrs));
    }
}

/// Online Vamana builder with pre-allocated capacity.
///
/// # Concurrency
///
/// Single writer, many concurrent readers. `insert` takes `&self`.
/// Search sees only nodes whose `insert` has returned.
pub struct OnlineVamanaBuilder {
    params: DiskannBuildParams,
    nodes: Vec<OnlineVamanaNode>,
    entry_point: AtomicU32,
    num_inserted: AtomicUsize,
    deleted: Mutex<RoaringBitmap>,
    inserted: Vec<AtomicBool>,
    visited_generator_queue: Arc<ArrayQueue<VisitedGenerator>>,
}

impl OnlineVamanaBuilder {
    /// Pre-allocate `capacity` empty nodes. Does not insert any vectors.
    pub fn with_capacity(capacity: usize, params: DiskannBuildParams) -> Result<Self> {
        params.validate()?;
        if params.storage == DiskannStorageType::Disk {
            return Err(Error::not_supported(
                "DiskANN storage=Disk is not supported in this phase".to_string(),
            ));
        }

        let nodes: Vec<_> = (0..capacity).map(|_| OnlineVamanaNode::empty()).collect();
        let inserted: Vec<_> = (0..capacity).map(|_| AtomicBool::new(false)).collect();
        let visited_generator_queue = new_visited_queue(capacity.max(1));

        Ok(Self {
            params,
            nodes,
            entry_point: AtomicU32::new(0),
            num_inserted: AtomicUsize::new(0),
            deleted: Mutex::new(RoaringBitmap::new()),
            inserted,
            visited_generator_queue,
        })
    }

    pub fn capacity(&self) -> usize {
        self.nodes.len()
    }

    pub fn len(&self) -> usize {
        self.num_inserted.load(Ordering::Acquire)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn params(&self) -> &DiskannBuildParams {
        &self.params
    }

    /// Insert the node at `id` into the graph.
    ///
    /// Requires `id < capacity`, the slot is not already inserted, and the
    /// vector at `id` is already visible in `storage`.
    pub fn insert(&self, id: NodeId, storage: &impl VectorStore) -> Result<()> {
        let idx = id as usize;
        if idx >= self.nodes.len() {
            return Err(Error::invalid_input(format!(
                "id ({id}) must be less than capacity ({})",
                self.nodes.len()
            )));
        }
        if self.inserted[idx].load(Ordering::Acquire) {
            return Err(Error::invalid_input(format!(
                "id ({id}) is already inserted"
            )));
        }
        if idx >= storage.len() {
            return Err(Error::invalid_input(format!(
                "id ({id}) is not in storage (len={})",
                storage.len()
            )));
        }

        let kind = prune_kind(storage.distance_type())?;

        // First successful insert anchors the graph with no edges.
        if self.num_inserted.load(Ordering::Acquire) == 0 {
            self.entry_point.store(id, Ordering::Release);
            self.inserted[idx].store(true, Ordering::Release);
            self.num_inserted.store(1, Ordering::Release);
            return Ok(());
        }

        let dist_calc = storage.dist_calculator_from_id(id);
        let graph = OnlineVamanaGraphView::snapshot(&self.nodes);
        let entry = self.entry_point.load(Ordering::Acquire);

        let mut visited_generator = self
            .visited_generator_queue
            .pop()
            .unwrap_or_else(|| VisitedGenerator::new(self.nodes.len().max(1)));
        let mut visited = visited_generator.generate(self.nodes.len().max(1));
        let mut search_scratch = SearchScratch::new();
        let mut prune_scratch = PruneScratch::new();

        let mut cands = vamana_search(
            &graph,
            entry,
            &dist_calc,
            self.params.l_build,
            None,
            self.params.prefetch_distance,
            &mut visited,
            &mut search_scratch,
        );
        drop(visited);
        let _ = self.visited_generator_queue.push(visited_generator);

        let existing = self.nodes[idx].neighbors.load_full();
        for &nbr in existing.iter() {
            cands.push(OrderedNode::new(nbr, dist_calc.distance(nbr).into()));
        }

        let nbrs = robust_prune(
            storage,
            id,
            &mut cands,
            self.params.r,
            self.params.alpha,
            self.params.max_occlusion_size,
            kind,
            &mut prune_scratch,
        )?;
        self.nodes[idx].publish(nbrs.clone(), ranked_neighbors(storage, id, &nbrs));

        for &dest in nbrs.iter().take(self.params.max_backedges) {
            debug_assert!(
                (dest as usize) < self.nodes.len(),
                "backedge dest {dest} out of range (len={})",
                self.nodes.len()
            );
            let dest_node = &self.nodes[dest as usize];
            let current = dest_node.neighbors.load_full();
            if let Some(new_nbrs) = apply_backedge(
                dest,
                current.as_slice(),
                id,
                storage,
                &self.params,
                kind,
                &mut prune_scratch,
            )? {
                let ranked = ranked_neighbors(storage, dest, &new_nbrs);
                dest_node.publish(new_nbrs, ranked);
            }
        }

        self.inserted[idx].store(true, Ordering::Release);
        self.num_inserted.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Search the graph for the k nearest neighbors of `query`.
    ///
    /// Visible nodes are those whose insert has fully returned. Uninserted
    /// slots are excluded from results (result-only bitset, same as `Vamana`).
    pub fn search(
        &self,
        query: ArrayRef,
        k: usize,
        params: DiskannQueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        _metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        if params.l_search < k {
            return Err(Error::index(
                "l_search must be greater than or equal to k".to_string(),
            ));
        }

        if self.is_empty() {
            return Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()));
        }

        let n = self.nodes.len().max(1);
        let mut prefilter_generator = self
            .visited_generator_queue
            .pop()
            .unwrap_or_else(|| VisitedGenerator::new(n));
        let mut search_generator = self
            .visited_generator_queue
            .pop()
            .unwrap_or_else(|| VisitedGenerator::new(n));

        let graph = OnlineVamanaGraphView::snapshot(&self.nodes);
        let entry = self.entry_point.load(Ordering::Acquire);
        let deleted = self.deleted.lock().expect("deleted mutex poisoned").clone();
        let all_slots_inserted = self.num_inserted.load(Ordering::Acquire) == self.nodes.len();

        let results = if prefilter.is_empty() && deleted.is_empty() && all_slots_inserted {
            self.search_graph(
                query,
                &params,
                storage,
                None,
                &graph,
                entry,
                &mut search_generator,
            )
        } else {
            let mut keep = prefilter_generator.generate(n);
            fill_keep_bitset(
                &mut keep,
                &self.inserted,
                storage,
                prefilter.as_ref(),
                &deleted,
            );
            self.search_graph(
                query,
                &params,
                storage,
                Some(&keep),
                &graph,
                entry,
                &mut search_generator,
            )
        };

        let _ = self.visited_generator_queue.push(prefilter_generator);
        let _ = self.visited_generator_queue.push(search_generator);

        results_to_batch(results, storage, k, &params)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_graph(
        &self,
        query: ArrayRef,
        params: &DiskannQueryParams,
        storage: &impl VectorStore,
        bitset: Option<&Visited>,
        graph: &OnlineVamanaGraphView,
        entry: NodeId,
        visited_generator: &mut VisitedGenerator,
    ) -> Vec<OrderedNode> {
        let dist_calc = storage.dist_calculator(query, params.dist_q_c);
        let mut visited = visited_generator.generate(self.nodes.len().max(1));
        let mut scratch = SearchScratch::new();
        vamana_search(
            graph,
            entry,
            &dist_calc,
            params.l_search,
            bitset,
            self.params.prefetch_distance,
            &mut visited,
            &mut scratch,
        )
    }

    /// Soft-delete an inserted node. Search excludes it from results but still
    /// expands it for navigation until [`Self::consolidate`].
    ///
    /// Errors if `id` has not been inserted. Re-deleting an already-deleted
    /// inserted id is a no-op.
    pub fn mark_deleted(&self, id: NodeId) -> Result<()> {
        let idx = id as usize;
        if idx >= self.inserted.len() || !self.inserted[idx].load(Ordering::Acquire) {
            return Err(Error::invalid_input(format!("id ({id}) is not inserted")));
        }
        self.deleted
            .lock()
            .expect("deleted mutex poisoned")
            .insert(id);
        Ok(())
    }

    /// Repair live adjacency after soft-deletes (DiskANN 2-hop absorb).
    ///
    /// For each live node, the candidate pool is its live neighbors union the
    /// live neighbors of any deleted neighbor. Self-loops and deleted ids are
    /// dropped; if the pool exceeds `r` it is robust-pruned. Deleted nodes keep
    /// their existing lists and stay navigable. Does not re-choose the medoid.
    pub fn consolidate(&self, storage: &impl VectorStore) -> Result<()> {
        let kind = prune_kind(storage.distance_type())?;
        let deleted = self.deleted.lock().expect("deleted mutex poisoned").clone();

        let snapshots: Vec<Arc<Vec<NodeId>>> =
            self.nodes.iter().map(|n| n.neighbors.load_full()).collect();
        let mut prune_scratch = PruneScratch::new();

        for (idx, node) in self.nodes.iter().enumerate() {
            let id = idx as u32;
            if !self.inserted[idx].load(Ordering::Acquire) || deleted.contains(id) {
                continue;
            }

            let mut pool = Vec::with_capacity(snapshots[idx].len());
            let mut seen = RoaringBitmap::new();
            for &nbr in snapshots[idx].iter() {
                if deleted.contains(nbr) {
                    let hop = snapshots
                        .get(nbr as usize)
                        .map(|a| a.as_slice())
                        .unwrap_or(&[]);
                    for &two_hop in hop {
                        if two_hop != id
                            && !deleted.contains(two_hop)
                            && self.is_inserted(two_hop)
                            && seen.insert(two_hop)
                        {
                            pool.push(two_hop);
                        }
                    }
                } else if nbr != id && self.is_inserted(nbr) && seen.insert(nbr) {
                    pool.push(nbr);
                }
            }

            let new_nbrs = if pool.len() > self.params.r {
                let dist_calc = storage.dist_calculator_from_id(id);
                let mut cands: Vec<OrderedNode> = pool
                    .iter()
                    .map(|&nid| OrderedNode::new(nid, dist_calc.distance(nid).into()))
                    .collect();
                robust_prune(
                    storage,
                    id,
                    &mut cands,
                    self.params.r,
                    self.params.alpha,
                    self.params.max_occlusion_size,
                    kind,
                    &mut prune_scratch,
                )?
            } else {
                pool
            };
            let ranked = ranked_neighbors(storage, id, &new_nbrs);
            node.publish(new_nbrs, ranked);
        }
        Ok(())
    }

    fn is_inserted(&self, id: NodeId) -> bool {
        let idx = id as usize;
        idx < self.inserted.len() && self.inserted[idx].load(Ordering::Acquire)
    }

    /// Freeze published adjacency and the deleted bitmap into an immutable [`Vamana`].
    pub fn finalize(self) -> Vamana {
        let n = self.nodes.len();
        let mut graph = VamanaGraphBuilder::with_capacity(n);
        let entry_point = self.entry_point.load(Ordering::Acquire);
        graph.entry_point = entry_point;
        for (idx, node) in self.nodes.iter().enumerate() {
            let nbrs = (*node.neighbors.load_full()).clone();
            graph.set_neighbors(idx as NodeId, nbrs);
        }
        let deleted = self.deleted.lock().expect("deleted mutex poisoned").clone();
        from_parts(self.params, VamanaGraph::Built(graph), entry_point, deleted)
    }
}

fn ranked_neighbors(storage: &impl VectorStore, src: NodeId, nbrs: &[NodeId]) -> Vec<OrderedNode> {
    let dist_calc = storage.dist_calculator_from_id(src);
    nbrs.iter()
        .map(|&nid| OrderedNode::new(nid, dist_calc.distance(nid).into()))
        .collect()
}

fn fill_keep_bitset(
    keep: &mut Visited,
    inserted: &[AtomicBool],
    storage: &impl VectorStore,
    prefilter: &dyn PreFilter,
    deleted: &RoaringBitmap,
) {
    if prefilter.is_empty() {
        for (id, flag) in inserted.iter().enumerate() {
            let id = id as u32;
            if flag.load(Ordering::Acquire) && !deleted.contains(id) {
                keep.insert(id);
            }
        }
    } else {
        let indices = prefilter.filter_row_ids(Box::new(storage.row_ids()));
        for index in indices {
            let id = index as u32;
            let idx = id as usize;
            if idx < inserted.len()
                && inserted[idx].load(Ordering::Acquire)
                && !deleted.contains(id)
            {
                keep.insert(id);
            }
        }
    }
}

/// Snapshot of published neighbor `Arc`s so [`BorrowingGraph::neighbors`]
/// can return `&[u32]` that stay valid for the search/insert call.
struct OnlineVamanaGraphView {
    snapshots: Vec<Arc<Vec<NodeId>>>,
}

impl OnlineVamanaGraphView {
    fn snapshot(nodes: &[OnlineVamanaNode]) -> Self {
        Self {
            snapshots: nodes.iter().map(|n| n.neighbors.load_full()).collect(),
        }
    }
}

impl BorrowingGraph for OnlineVamanaGraphView {
    fn len(&self) -> usize {
        self.snapshots.len()
    }

    fn neighbors(&self, key: u32) -> &[u32] {
        let idx = key as usize;
        debug_assert!(
            idx < self.snapshots.len(),
            "node id {key} out of range (len={})",
            self.snapshots.len()
        );
        &self.snapshots[idx]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;

    use arrow::array::AsArray;
    use arrow::datatypes::UInt64Type;
    use arrow_array::{ArrayRef, FixedSizeListArray};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::{Error, ROW_ID};
    use lance_linalg::distance::DistanceType;
    use lance_testing::datagen::generate_random_array;

    use super::OnlineVamanaBuilder;
    use crate::metrics::NoOpMetricsCollector;
    use crate::prefilter::NoFilter;
    use crate::vector::diskann::params::{DiskannBuildParams, DiskannQueryParams};
    use crate::vector::flat::storage::FlatFloatStorage;
    use crate::vector::storage::{DistCalculator, VectorStore};

    fn l2_store(n: usize, dim: usize) -> (FixedSizeListArray, FlatFloatStorage) {
        let data = generate_random_array(n * dim);
        let fsl = FixedSizeListArray::try_new_from_values(data, dim as i32).unwrap();
        let store = FlatFloatStorage::new(fsl.clone(), DistanceType::L2);
        (fsl, store)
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
        builder: &OnlineVamanaBuilder,
        store: &FlatFloatStorage,
        query: ArrayRef,
        k: usize,
        l_search: usize,
    ) -> Vec<u64> {
        let batch = builder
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

    fn brute_force_topk(store: &FlatFloatStorage, query: ArrayRef, k: usize) -> Vec<u64> {
        let dist_calc = store.dist_calculator(query, 0.0);
        let mut all: Vec<(f32, u32)> = (0..store.len() as u32)
            .map(|id| (dist_calc.distance(id), id))
            .collect();
        all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        all.into_iter()
            .take(k)
            .map(|(_, id)| store.row_id(id))
            .collect()
    }

    #[test]
    fn insert_duplicate_id_is_invalid_input() {
        const N: usize = 8;
        const DIM: usize = 8;
        let (_fsl, store) = l2_store(N, DIM);
        let builder = OnlineVamanaBuilder::with_capacity(N, DiskannBuildParams::default()).unwrap();
        builder.insert(0, &store).unwrap();
        let err = builder.insert(0, &store).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("id") || err.to_string().contains("already"),
            "error should mention duplicate id, got {err}"
        );
    }

    #[test]
    fn insert_id_at_or_past_capacity_is_invalid_input() {
        const CAP: usize = 4;
        const DIM: usize = 8;
        let (_fsl, store) = l2_store(8, DIM);
        let builder =
            OnlineVamanaBuilder::with_capacity(CAP, DiskannBuildParams::default()).unwrap();
        let err = builder.insert(CAP as u32, &store).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("capacity") || err.to_string().contains("id"),
            "error should mention capacity, got {err}"
        );
    }

    #[test]
    fn search_after_partial_insert_does_not_panic() {
        const CAP: usize = 32;
        const INSERTED: usize = 10;
        const DIM: usize = 8;
        const K: usize = 10;
        const L_SEARCH: usize = 64;
        // Storage only has INSERTED vectors: walking an uninserted slot
        // (id >= INSERTED) would panic inside dist_calculator.
        let (fsl, store) = l2_store(INSERTED, DIM);
        let builder =
            OnlineVamanaBuilder::with_capacity(CAP, DiskannBuildParams::default()).unwrap();
        for i in 0..INSERTED {
            builder.insert(i as u32, &store).unwrap();
        }
        assert_eq!(builder.len(), INSERTED);
        let ids = search_row_ids(&builder, &store, fsl.value(0), K, L_SEARCH);
        assert!(
            !ids.is_empty(),
            "search after inserting {INSERTED} of {CAP} should return at least one hit"
        );
        assert!(
            ids.iter().all(|&id| id < INSERTED as u64),
            "uninserted slots must not appear in results, got {ids:?}"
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
        let builder = OnlineVamanaBuilder::with_capacity(N, DiskannBuildParams::default()).unwrap();
        for i in 0..N {
            builder.insert(i as u32, &store).unwrap();
        }
        assert_eq!(builder.len(), N);

        let mut recall_sum = 0.0f32;
        for q in 0..NQ {
            let query = fsl.value(q);
            let truth: HashSet<u64> = brute_force_topk(&store, query.clone(), K)
                .into_iter()
                .collect();
            let hits = search_row_ids(&builder, &store, query, K, L_SEARCH)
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

    fn brute_force_topk_excluding(
        store: &FlatFloatStorage,
        query: ArrayRef,
        k: usize,
        deleted: &HashSet<u32>,
    ) -> Vec<u64> {
        let dist_calc = store.dist_calculator(query, 0.0);
        let mut all: Vec<(f32, u32)> = (0..store.len() as u32)
            .filter(|id| !deleted.contains(id))
            .map(|id| (dist_calc.distance(id), id))
            .collect();
        all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        all.into_iter()
            .take(k)
            .map(|(_, id)| store.row_id(id))
            .collect()
    }

    fn insert_all(builder: &OnlineVamanaBuilder, store: &FlatFloatStorage) {
        for i in 0..store.len() {
            builder.insert(i as u32, store).unwrap();
        }
    }

    #[test]
    fn mark_deleted_uninserted_is_invalid_input() {
        const N: usize = 8;
        const DIM: usize = 8;
        let (_fsl, store) = l2_store(N, DIM);
        let builder = OnlineVamanaBuilder::with_capacity(N, DiskannBuildParams::default()).unwrap();
        builder.insert(0, &store).unwrap();

        let err = builder.mark_deleted(1).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("id") || err.to_string().contains("inserted"),
            "error should mention uninserted id, got {err}"
        );

        builder.mark_deleted(0).unwrap();
        builder.mark_deleted(0).unwrap(); // idempotent re-delete
    }

    #[test]
    fn search_excludes_deleted_gt_point_and_keeps_recall() {
        const N: usize = 256;
        const DIM: usize = 16;
        const NQ: usize = 20;
        const K: usize = 10;
        const L_SEARCH: usize = 64;
        let (fsl, store) = l2_store(N, DIM);
        let builder = OnlineVamanaBuilder::with_capacity(N, DiskannBuildParams::default()).unwrap();
        insert_all(&builder, &store);

        let query0 = fsl.value(0);
        let gt0 = brute_force_topk(&store, query0.clone(), K);
        let deleted_row = gt0[0];
        let deleted_id = deleted_row as u32;
        builder.mark_deleted(deleted_id).unwrap();
        let deleted: HashSet<u32> = HashSet::from([deleted_id]);

        let hits0 = search_row_ids(&builder, &store, query0, K, L_SEARCH);
        assert!(
            !hits0.contains(&deleted_row),
            "search must not return deleted row id {deleted_row}, got {hits0:?}"
        );

        let mut recall_sum = 0.0f32;
        for q in 0..NQ {
            let query = fsl.value(q);
            let truth: HashSet<u64> =
                brute_force_topk_excluding(&store, query.clone(), K, &deleted)
                    .into_iter()
                    .collect();
            let hits = search_row_ids(&builder, &store, query, K, L_SEARCH)
                .into_iter()
                .filter(|id| truth.contains(id))
                .count();
            recall_sum += hits as f32 / K as f32;
        }
        let mean_recall = recall_sum / NQ as f32;
        assert!(
            mean_recall >= 0.5,
            "mean recall among live ids {mean_recall} below 0.5 (k={K}, l_search={L_SEARCH}, nq={NQ})"
        );
    }

    #[test]
    fn consolidate_drops_deleted_from_live_adjacency() {
        const N: usize = 64;
        const DIM: usize = 8;
        const R: usize = 8;
        let (_fsl, store) = l2_store(N, DIM);
        let params = DiskannBuildParams::default().with_r(R);
        let max_degree = params.max_degree();
        let builder = OnlineVamanaBuilder::with_capacity(N, params).unwrap();
        insert_all(&builder, &store);

        let mut to_delete: HashSet<u32> = HashSet::new();
        for id in 0..N as u32 {
            for &nbr in builder.nodes[id as usize].neighbors.load_full().iter() {
                if nbr
                    != builder
                        .entry_point
                        .load(std::sync::atomic::Ordering::Acquire)
                    && to_delete.len() < 8
                {
                    to_delete.insert(nbr);
                }
            }
        }
        assert!(
            !to_delete.is_empty(),
            "expected at least one neighbor to delete"
        );
        for &id in &to_delete {
            builder.mark_deleted(id).unwrap();
        }
        builder.consolidate(&store).unwrap();

        for id in 0..N as u32 {
            if to_delete.contains(&id) {
                continue;
            }
            let nbrs = builder.nodes[id as usize].neighbors.load_full();
            for &nbr in nbrs.iter() {
                assert!(
                    !to_delete.contains(&nbr),
                    "live node {id} still has deleted neighbor {nbr} after consolidate"
                );
            }
            assert!(
                nbrs.len() <= max_degree,
                "node {id} out-degree {} exceeds max_degree {max_degree}",
                nbrs.len()
            );
        }
    }

    #[test]
    fn finalize_to_batch_load_search_honors_deleted() {
        use crate::vector::v3::subindex::IvfSubIndex;

        const N: usize = 64;
        const DIM: usize = 16;
        const K: usize = 10;
        const L_SEARCH: usize = 64;
        let (fsl, store) = l2_store(N, DIM);
        let builder = OnlineVamanaBuilder::with_capacity(N, DiskannBuildParams::default()).unwrap();
        insert_all(&builder, &store);

        let query = fsl.value(0);
        let gt = brute_force_topk(&store, query.clone(), K);
        let deleted_row = gt[0];
        builder.mark_deleted(deleted_row as u32).unwrap();

        let vamana = builder.finalize();
        assert!(vamana.deleted().contains(deleted_row as u32));

        let loaded =
            crate::vector::diskann::builder::Vamana::load(vamana.to_batch().unwrap()).unwrap();
        assert!(loaded.deleted().contains(deleted_row as u32));

        let hits = search_row_ids_vamana(&loaded, &store, query, K, L_SEARCH);
        assert!(
            !hits.contains(&deleted_row),
            "loaded search must not return deleted row id {deleted_row}, got {hits:?}"
        );
        assert!(!hits.is_empty(), "loaded search should return other ids");
    }

    fn search_row_ids_vamana(
        vamana: &crate::vector::diskann::builder::Vamana,
        store: &FlatFloatStorage,
        query: ArrayRef,
        k: usize,
        l_search: usize,
    ) -> Vec<u64> {
        use crate::vector::v3::subindex::IvfSubIndex;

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
    fn deleted_entry_point_search_returns_other_ids() {
        const N: usize = 64;
        const DIM: usize = 8;
        const K: usize = 10;
        const L_SEARCH: usize = 64;
        let (fsl, store) = l2_store(N, DIM);
        let builder = OnlineVamanaBuilder::with_capacity(N, DiskannBuildParams::default()).unwrap();
        insert_all(&builder, &store);

        let entry = builder
            .entry_point
            .load(std::sync::atomic::Ordering::Acquire);
        builder.mark_deleted(entry).unwrap();

        let hits = search_row_ids(&builder, &store, fsl.value(1), K, L_SEARCH);
        assert!(
            !hits.contains(&u64::from(entry)),
            "deleted entry_point {entry} must not appear in results, got {hits:?}"
        );
        assert!(
            !hits.is_empty(),
            "search starting at deleted entry_point {entry} must still return other ids"
        );
        assert!(
            hits.iter().all(|&id| id != u64::from(entry)),
            "results must be other (live) ids, got {hits:?}"
        );
    }
}
