// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::NodeId;
use crate::vector::graph::BorrowingGraph;

/// In-memory Vamana graph under construction.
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

/// Vamana adjacency held by [`super::builder::Vamana`].
///
/// `Loaded` is added when the graph is deserialized (Task 6).
pub enum VamanaGraph {
    /// In-memory graph produced by [`super::builder::build_vamana`].
    Built(VamanaGraphBuilder),
}

impl BorrowingGraph for VamanaGraph {
    fn len(&self) -> usize {
        match self {
            Self::Built(graph) => graph.len(),
        }
    }

    fn neighbors(&self, key: u32) -> &[u32] {
        match self {
            Self::Built(graph) => graph.neighbors(key),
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
