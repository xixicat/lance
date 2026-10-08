// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Best-first Vamana / DiskANN graph search (`search_internal` with beam_width=1).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::NodeId;
use crate::vector::graph::{BorrowingGraph, OrderedFloat, OrderedNode, Visited};
use crate::vector::storage::DistCalculator;

/// Reusable working storage for [`vamana_search`].
///
/// Heaps are cleared and reused across calls; capacity is retained.
#[derive(Debug)]
pub struct SearchScratch {
    candidates: BinaryHeap<Reverse<OrderedNode>>,
    results: BinaryHeap<OrderedNode>,
}

impl SearchScratch {
    /// Empty scratch that does not allocate.
    pub fn new() -> Self {
        Self {
            candidates: BinaryHeap::new(),
            results: BinaryHeap::new(),
        }
    }

    /// Drop heap contents while keeping allocated capacity.
    pub fn clear(&mut self) {
        self.candidates.clear();
        self.results.clear();
    }
}

impl Default for SearchScratch {
    fn default() -> Self {
        Self::new()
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

fn accepts_result(bitset: Option<&Visited>, id: NodeId) -> bool {
    bitset.map(|bitset| bitset.contains(id)).unwrap_or(true)
}

/// Prefetch `look_ahead` vectors ahead of the neighbor currently being scored.
fn process_neighbors_with_look_ahead(
    neighbors: &[u32],
    mut process_neighbor: impl FnMut(u32),
    look_ahead: Option<usize>,
    dist_calc: &impl DistCalculator,
) {
    match look_ahead {
        Some(look_ahead) => {
            for i in 0..neighbors.len().saturating_sub(look_ahead) {
                dist_calc.prefetch(neighbors[i + look_ahead]);
                process_neighbor(neighbors[i]);
            }
            for neighbor in &neighbors[neighbors.len().saturating_sub(look_ahead)..] {
                process_neighbor(*neighbor);
            }
        }
        None => {
            for neighbor in neighbors {
                process_neighbor(*neighbor);
            }
        }
    }
}

/// Best-first search over a Vamana graph with candidate window `l_search`.
///
/// Expands the closest unexpanded node until the window is exhausted. When
/// `bitset` is `Some`, `bitset.contains(id) == true` keeps `id` in the result
/// list; filtered-out nodes are still expanded for navigation.
///
/// Returns at most `l_search` nodes sorted by ascending distance. An empty
/// graph or out-of-range `entry` yields an empty vector.
#[allow(clippy::too_many_arguments)]
pub fn vamana_search(
    graph: &impl BorrowingGraph,
    entry: NodeId,
    dist_calc: &impl DistCalculator,
    l_search: usize,
    bitset: Option<&Visited>,
    prefetch_distance: Option<usize>,
    visited: &mut Visited,
    scratch: &mut SearchScratch,
) -> Vec<OrderedNode> {
    scratch.clear();

    if l_search == 0 || graph.is_empty() || (entry as usize) >= graph.len() {
        return Vec::new();
    }

    scratch.candidates.reserve(l_search);
    scratch.results.reserve(l_search);

    let entry_dist: OrderedFloat = dist_calc.distance(entry).into();
    let entry_node = OrderedNode::new(entry, entry_dist);
    visited.insert(entry);
    scratch.candidates.push(Reverse(entry_node.clone()));
    if accepts_result(bitset, entry) {
        scratch.results.push(entry_node);
    }

    while let Some(Reverse(current)) = scratch.candidates.pop() {
        let furthest = furthest_distance(&scratch.results);
        if current.dist > furthest && scratch.results.len() == l_search {
            break;
        }

        let neighbors = graph.neighbors(current.id);
        process_neighbors_with_look_ahead(
            neighbors,
            |neighbor| {
                if visited.contains(neighbor) {
                    return;
                }
                visited.insert(neighbor);
                let dist: OrderedFloat = dist_calc.distance(neighbor).into();
                if dist <= furthest || scratch.results.len() < l_search {
                    if accepts_result(bitset, neighbor) {
                        push_result(
                            &mut scratch.results,
                            OrderedNode::new(neighbor, dist),
                            l_search,
                        );
                    }
                    scratch
                        .candidates
                        .push(Reverse(OrderedNode::new(neighbor, dist)));
                }
            },
            prefetch_distance,
            dist_calc,
        );
    }

    let mut out: Vec<OrderedNode> = scratch.results.drain().collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_linalg::distance::DistanceType;

    use super::{SearchScratch, vamana_search};
    use crate::vector::diskann::NodeId;
    use crate::vector::flat::storage::FlatFloatStorage;
    use crate::vector::graph::{BorrowingGraph, VisitedGenerator};
    use crate::vector::storage::VectorStore;

    struct TestGraph(Vec<Vec<u32>>);
    impl BorrowingGraph for TestGraph {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn neighbors(&self, key: u32) -> &[u32] {
            &self.0[key as usize]
        }
    }

    /// 4-node line: 0 — 1 — 2 — 3, with 2D L2 vectors along the x-axis.
    fn line_graph() -> TestGraph {
        TestGraph(vec![vec![1], vec![0, 2], vec![1, 3], vec![2]])
    }

    fn line_storage() -> FlatFloatStorage {
        let values = Float32Array::from(vec![
            0.0, 0.0, // 0
            1.0, 0.0, // 1
            2.0, 0.0, // 2
            3.0, 0.0, // 3
        ]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        FlatFloatStorage::new(fsl, DistanceType::L2)
    }

    /// Query slightly past node 2 so L2 rank-0 is unique.
    fn query_near_node_2() -> ArrayRef {
        Arc::new(Float32Array::from(vec![2.1, 0.0]))
    }

    fn run_search(
        graph: &TestGraph,
        storage: &FlatFloatStorage,
        entry: NodeId,
        l_search: usize,
        bitset: Option<&crate::vector::graph::Visited>,
        visited: &mut crate::vector::graph::Visited,
        scratch: &mut SearchScratch,
    ) -> Vec<crate::vector::graph::OrderedNode> {
        let dist_calc = storage.dist_calculator(query_near_node_2(), 0.0);
        vamana_search(
            graph,
            entry,
            &dist_calc,
            l_search,
            bitset,
            Some(2),
            visited,
            scratch,
        )
    }

    #[test]
    fn vamana_search_ranks_nearest_node_first() {
        let graph = line_graph();
        let storage = line_storage();
        let mut vis_gen = VisitedGenerator::new(graph.len());
        let mut visited = vis_gen.generate(graph.len());
        let mut scratch = SearchScratch::new();

        let results = run_search(&graph, &storage, 0, 4, None, &mut visited, &mut scratch);

        assert!(!results.is_empty());
        assert_eq!(results[0].id, 2);
        assert!(results.len() <= 4);
        for window in results.windows(2) {
            assert!(window[0].dist <= window[1].dist);
        }
    }

    #[test]
    fn vamana_search_filters_results_but_still_expands() {
        let graph = line_graph();
        let storage = line_storage();
        let mut vis_gen = VisitedGenerator::new(graph.len());
        let mut filter_gen = VisitedGenerator::new(graph.len());
        let mut bitset = filter_gen.generate(graph.len());
        // Keep 0, 1, 3; drop 2 from results. Search must still walk through 2
        // to reach 3 on the line graph.
        bitset.insert(0);
        bitset.insert(1);
        bitset.insert(3);
        let mut visited = vis_gen.generate(graph.len());
        let mut scratch = SearchScratch::new();

        let results = run_search(
            &graph,
            &storage,
            0,
            4,
            Some(&bitset),
            &mut visited,
            &mut scratch,
        );

        assert!(!results.iter().any(|n| n.id == 2));
        assert!(
            results.iter().any(|n| n.id == 3),
            "must expand filtered node 2 to reach neighbor 3, got ids {:?}",
            results.iter().map(|n| n.id).collect::<Vec<_>>()
        );
        assert_eq!(results[0].id, 3);
    }

    #[test]
    fn vamana_search_empty_or_missing_entry_returns_empty() {
        let storage = line_storage();
        let dist_calc = storage.dist_calculator(query_near_node_2(), 0.0);
        let mut scratch = SearchScratch::new();

        let empty = TestGraph(vec![]);
        let mut vis_gen = VisitedGenerator::new(1);
        let mut visited = vis_gen.generate(1);
        let results = vamana_search(
            &empty,
            0,
            &dist_calc,
            4,
            None,
            None,
            &mut visited,
            &mut scratch,
        );
        assert!(results.is_empty());

        let graph = line_graph();
        let mut vis_gen = VisitedGenerator::new(graph.len());
        let mut visited = vis_gen.generate(graph.len());
        let results = vamana_search(
            &graph,
            99,
            &dist_calc,
            4,
            None,
            None,
            &mut visited,
            &mut scratch,
        );
        assert!(results.is_empty());
    }
}
