// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Static in-memory Vamana graph construction.

use std::sync::Arc;

use arrow::array::AsArray;
use arrow_array::{ArrayRef, Float32Array, types::Float32Type};
use crossbeam_queue::ArrayQueue;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, Result};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use roaring::RoaringBitmap;

use super::graph::{VamanaGraph, VamanaGraphBuilder};
use super::params::{DiskannBuildParams, DiskannStorageType};
use super::prune::{PruneKind, PruneScratch, prune_kind, robust_prune};
use super::search::{SearchScratch, vamana_search};
use super::{NodeId, VAMANA_BUILD_RNG_SEED};
use crate::vector::flat::storage::FlatFloatStorage;
use crate::vector::graph::{BorrowingGraph, OrderedNode, VisitedGenerator};
use crate::vector::storage::{DistCalculator, VectorStore};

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
}

fn new_visited_queue(n: usize) -> Arc<ArrayQueue<VisitedGenerator>> {
    let queue_size = get_num_compute_intensive_cpus().max(1) * 2;
    let queue = Arc::new(ArrayQueue::new(queue_size));
    for _ in 0..queue_size {
        let _ = queue.push(VisitedGenerator::new(n));
    }
    queue
}

fn finish(params: DiskannBuildParams, graph: VamanaGraphBuilder, entry_point: NodeId) -> Vamana {
    let n = graph.len();
    Vamana {
        inner: Arc::new(VamanaCore {
            params,
            graph: VamanaGraph::Built(graph),
            entry_point,
            deleted: RoaringBitmap::new(),
            visited_generator_queue: new_visited_queue(n),
        }),
    }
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

fn add_backedges(
    graph: &mut VamanaGraphBuilder,
    storage: &impl VectorStore,
    src: NodeId,
    dests: &[NodeId],
    params: &DiskannBuildParams,
    kind: PruneKind,
    scratch: &mut PruneScratch,
) -> Result<()> {
    let max_degree = params.max_degree();
    for &dest in dests.iter().take(params.max_backedges) {
        if dest == src {
            continue;
        }
        if graph.neighbors(dest).contains(&src) {
            continue;
        }
        let mut nbrs = graph.neighbors(dest).to_vec();
        nbrs.push(src);
        if nbrs.len() > max_degree {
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
            graph.set_neighbors(dest, pruned);
        } else {
            graph.set_neighbors(dest, nbrs);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;

    use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_linalg::distance::DistanceType;
    use lance_testing::datagen::generate_random_array;

    use super::{Vamana, build_vamana};
    use crate::vector::diskann::params::DiskannBuildParams;
    use crate::vector::diskann::search::{SearchScratch, vamana_search};
    use crate::vector::flat::storage::FlatFloatStorage;
    use crate::vector::graph::VisitedGenerator;
    use crate::vector::storage::{DistCalculator, VectorStore};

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
}
