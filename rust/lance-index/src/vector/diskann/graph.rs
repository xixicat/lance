// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow::array::AsArray;
use arrow::datatypes::UInt32Type;
use arrow_array::{Array, ListArray, RecordBatch};

use super::NodeId;
use crate::vector::graph::BorrowingGraph;
use lance_core::deepsize::DeepSizeOf;

/// In-memory Vamana graph under construction.
#[derive(Clone)]
pub struct VamanaGraphBuilder {
    pub neighbors: Vec<Vec<NodeId>>,
    pub entry_point: NodeId,
}

impl VamanaGraphBuilder {
    /// Pre-allocate `n` empty neighbor lists and set `entry_point` to 0.
    pub fn with_capacity(n: usize) -> Self {
        Self {
            neighbors: (0..n).map(|_| Vec::new()).collect(),
            entry_point: 0,
        }
    }

    /// Replace the neighbor list for `id`.
    pub fn set_neighbors(&mut self, id: NodeId, nbrs: Vec<NodeId>) {
        debug_assert!(
            (id as usize) < self.neighbors.len(),
            "node id {id} out of range (len={})",
            self.neighbors.len()
        );
        self.neighbors[id as usize] = nbrs;
    }

    /// Borrow the neighbor list for `id`.
    pub fn neighbors(&self, id: NodeId) -> &[NodeId] {
        debug_assert!(
            (id as usize) < self.neighbors.len(),
            "node id {id} out of range (len={})",
            self.neighbors.len()
        );
        &self.neighbors[id as usize]
    }
}

impl BorrowingGraph for VamanaGraphBuilder {
    fn len(&self) -> usize {
        self.neighbors.len()
    }

    fn neighbors(&self, key: u32) -> &[u32] {
        self.neighbors(key)
    }
}

/// Arrow-backed adjacency produced by [`super::storage::decode_graph`].
///
/// Neighbor lists are zero-copy slices of `__neighbors`. The original
/// `batch` is retained so [`super::builder::Vamana::to_batch`] can
/// round-trip a loaded graph without rebuilding.
#[derive(Debug)]
pub struct LoadedVamanaGraph {
    pub(crate) batch: RecordBatch,
    neighbors: ListArray,
    num_nodes: usize,
}

impl LoadedVamanaGraph {
    pub(crate) fn new(batch: RecordBatch, neighbors: ListArray) -> Self {
        let num_nodes = neighbors.len();
        Self {
            batch,
            neighbors,
            num_nodes,
        }
    }

    /// Borrow neighbor ids of `key` from the Arrow list value buffer.
    #[inline]
    fn neighbors_at(&self, key: u32) -> &[u32] {
        let row = key as usize;
        debug_assert!(
            row < self.num_nodes,
            "node id {key} out of range (len={})",
            self.num_nodes
        );
        let offsets = self.neighbors.value_offsets();
        let start = offsets[row] as usize;
        let end = offsets[row + 1] as usize;
        // Validity is ignored: `encode_graph` never writes null neighbor lists.
        let values = self.neighbors.values().as_primitive::<UInt32Type>();
        &values.values()[start..end]
    }
}

impl BorrowingGraph for LoadedVamanaGraph {
    fn len(&self) -> usize {
        self.num_nodes
    }

    fn neighbors(&self, key: u32) -> &[u32] {
        self.neighbors_at(key)
    }
}

impl DeepSizeOf for LoadedVamanaGraph {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        // `neighbors` is a zero-copy view into `batch`.
        self.batch.get_array_memory_size()
    }
}

/// Vamana adjacency held by [`super::builder::Vamana`].
#[derive(Clone)]
pub enum VamanaGraph {
    /// In-memory graph produced by [`super::builder::build_vamana`].
    Built(VamanaGraphBuilder),
    /// Deserialized from an Arrow batch; search-only, zero-copy neighbor lists.
    Loaded(Arc<LoadedVamanaGraph>),
}

impl BorrowingGraph for VamanaGraph {
    fn len(&self) -> usize {
        match self {
            Self::Built(graph) => graph.len(),
            Self::Loaded(graph) => graph.len(),
        }
    }

    fn neighbors(&self, key: u32) -> &[u32] {
        match self {
            Self::Built(graph) => graph.neighbors(key),
            Self::Loaded(graph) => graph.neighbors(key),
        }
    }
}

impl DeepSizeOf for VamanaGraph {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Built(graph) => graph.neighbors.deep_size_of_children(context),
            Self::Loaded(graph) => graph.deep_size_of_children(context),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::graph::BorrowingGraph;

    #[test]
    fn test_vamana_graph_builder() {
        let mut graph = VamanaGraphBuilder::with_capacity(3);
        assert_eq!(graph.len(), 3);
        assert_eq!(graph.entry_point, 0);
        assert!(graph.neighbors(0).is_empty());
        assert!(graph.neighbors(1).is_empty());
        assert!(graph.neighbors(2).is_empty());

        graph.set_neighbors(0, vec![1, 2]);
        assert_eq!(BorrowingGraph::neighbors(&graph, 0), &[1, 2]);
        assert!(graph.neighbors(1).is_empty());
    }

    #[test]
    fn test_with_capacity_one_empty() {
        let graph = VamanaGraphBuilder::with_capacity(1);
        assert_eq!(graph.len(), 1);
        assert!(graph.neighbors(0).is_empty());
    }

    #[test]
    fn test_with_capacity_zero() {
        let graph = VamanaGraphBuilder::with_capacity(0);
        assert_eq!(graph.len(), 0);
        assert!(graph.is_empty());
    }
}
