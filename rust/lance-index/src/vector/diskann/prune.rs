// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vamana RobustPrune with alpha annealing (DiskANN3).

use lance_core::{Error, Result};
use lance_linalg::distance::DistanceType;
use roaring::RoaringBitmap;

use super::NodeId;
use crate::vector::graph::OrderedNode;
use crate::vector::storage::VectorStore;

/// Added to `current_alpha` when Occluding marks a candidate as occluded, so
/// `occlude_factor > current_alpha` holds for the rest of this annealing pass.
const OCCLUDING_MASK: f32 = 0.01;

/// Which occlusion rule RobustPrune should apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneKind {
    /// L2 / cosine: candidate `j` is occluded by selected `i` when
    /// `dist(src, j) > alpha * dist(i, j)`.
    TriangleInequality,
    /// Dot / inner product: a selected neighbor occludes a candidate when the
    /// pairwise distance is strictly less than `alpha` times the source distance
    /// (higher similarity occludes).
    Occluding,
}

impl PruneKind {
    pub(crate) fn update_occlude_factor(
        self,
        distance_ik: f32,
        distance_jk: f32,
        current_factor: f32,
        current_alpha: f32,
    ) -> f32 {
        match self {
            Self::TriangleInequality => {
                if distance_jk == 0.0 {
                    f32::MAX
                } else {
                    current_factor.max(distance_ik / distance_jk)
                }
            }
            Self::Occluding => {
                // Lance Dot is 1-dot; DiskANN Occluding expects signed IP (-dot).
                let ip_ik = distance_ik - 1.0;
                let ip_jk = distance_jk - 1.0;
                if ip_jk < current_alpha * ip_ik {
                    current_alpha + OCCLUDING_MASK
                } else {
                    current_factor
                }
            }
        }
    }
}

/// Map a vector distance type onto a prune rule.
///
/// Hamming (and any type other than L2, cosine, or dot) is rejected.
pub fn prune_kind(dt: DistanceType) -> Result<PruneKind> {
    match dt {
        DistanceType::L2 | DistanceType::Cosine => Ok(PruneKind::TriangleInequality),
        DistanceType::Dot => Ok(PruneKind::Occluding),
        DistanceType::Hamming => Err(Error::invalid_input(
            "Hamming distance type is not supported for Vamana robust prune".to_string(),
        )),
    }
}

/// Per-candidate occlusion factor and resume cursor into the selected list.
#[derive(Debug, Clone, Copy, Default)]
struct PruneState {
    occlude_factor: f32,
    last_checked: usize,
}

/// Reusable working storage for [`robust_prune`].
///
/// Vectors are cleared and reused across calls; capacity is retained.
#[derive(Debug)]
pub struct PruneScratch {
    pool: Vec<OrderedNode>,
    states: Vec<PruneState>,
    selected: Vec<usize>,
    neighbors: Vec<NodeId>,
    seen: RoaringBitmap,
}

impl PruneScratch {
    /// Empty scratch that does not allocate.
    pub fn new() -> Self {
        Self {
            pool: Vec::new(),
            states: Vec::new(),
            selected: Vec::new(),
            neighbors: Vec::new(),
            seen: RoaringBitmap::new(),
        }
    }
}

impl Default for PruneScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Select a degree-bounded neighbor set with Vamana RobustPrune and alpha annealing.
///
/// Candidates are sorted by distance, `src` and duplicate ids are dropped, and
/// the pool is truncated to `max_occlusion_size` before occlusion.
#[allow(clippy::too_many_arguments)]
pub fn robust_prune(
    storage: &impl VectorStore,
    src: NodeId,
    candidates: &mut [OrderedNode],
    r: usize,
    alpha: f32,
    max_occlusion_size: usize,
    kind: PruneKind,
    scratch: &mut PruneScratch,
) -> Result<Vec<NodeId>> {
    candidates.sort_unstable();

    scratch.pool.clear();
    scratch.seen.clear();
    let pool_cap = candidates.len().min(max_occlusion_size);
    scratch.pool.reserve(pool_cap);

    for candidate in candidates.iter() {
        if candidate.id == src {
            continue;
        }
        if !scratch.seen.insert(candidate.id) {
            continue;
        }
        scratch.pool.push(candidate.clone());
        if scratch.pool.len() >= max_occlusion_size {
            break;
        }
    }

    occlude_list(storage, r, alpha, kind, scratch);
    Ok(scratch.neighbors.clone())
}

/// Run alpha-annealed occlusion over `scratch.pool`, writing selected ids into
/// `scratch.neighbors`.
fn occlude_list(
    storage: &impl VectorStore,
    r: usize,
    alpha: f32,
    kind: PruneKind,
    scratch: &mut PruneScratch,
) {
    let pool_len = scratch.pool.len();
    scratch.states.clear();
    scratch.states.resize(pool_len, PruneState::default());
    scratch.selected.clear();
    scratch.selected.reserve(r);
    scratch.neighbors.clear();
    scratch.neighbors.reserve(r);

    let increment_factor = alpha.min(1.2);
    let mut current_alpha = 1.0f32;

    while scratch.selected.len() < r {
        for i in 0..pool_len {
            if scratch.selected.len() >= r {
                break;
            }

            let mut occlude_factor = scratch.states[i].occlude_factor;
            let mut last_checked = scratch.states[i].last_checked;

            if occlude_factor > current_alpha {
                continue;
            }

            let found = scratch.selected.len();
            let distance_ik: f32 = scratch.pool[i].dist.into();
            while last_checked != found {
                let result_position = scratch.selected[last_checked];
                last_checked += 1;

                if result_position >= i {
                    scratch.states[i].last_checked = last_checked;
                    continue;
                }

                let distance_jk =
                    storage.dist_between(scratch.pool[result_position].id, scratch.pool[i].id);
                occlude_factor = kind.update_occlude_factor(
                    distance_ik,
                    distance_jk,
                    occlude_factor,
                    current_alpha,
                );
                if occlude_factor > current_alpha {
                    break;
                }
            }

            scratch.states[i].last_checked = last_checked;
            if occlude_factor > current_alpha {
                scratch.states[i].occlude_factor = occlude_factor;
                continue;
            }

            scratch.states[i].occlude_factor = f32::MAX;
            scratch.selected.push(i);
        }

        if current_alpha >= alpha {
            break;
        }
        current_alpha = (current_alpha * increment_factor).min(alpha);
    }

    scratch
        .neighbors
        .extend(scratch.selected.iter().map(|&idx| scratch.pool[idx].id));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::diskann::{DEFAULT_MAX_OCCLUSION_SIZE, NodeId};
    use crate::vector::flat::storage::FlatFloatStorage;
    use crate::vector::graph::{OrderedFloat, OrderedNode};
    use crate::vector::storage::VectorStore;
    use arrow_array::{FixedSizeListArray, Float32Array};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::Error;
    use lance_linalg::distance::DistanceType;

    fn l2_line_storage() -> FlatFloatStorage {
        // 2D L2: src at the origin, candidates along axes.
        // id 0: (0, 0) src
        // id 1: (1, 0) nearest
        // id 2: (2, 0) collinear with 1
        // id 3: (3, 0) collinear with 1
        // id 4: (0, 4) orthogonal, farther
        let values = Float32Array::from(vec![
            0.0, 0.0, // 0
            1.0, 0.0, // 1
            2.0, 0.0, // 2
            3.0, 0.0, // 3
            0.0, 4.0, // 4
        ]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        FlatFloatStorage::new(fsl, DistanceType::L2)
    }

    fn candidates_for(storage: &impl VectorStore, src: NodeId, ids: &[NodeId]) -> Vec<OrderedNode> {
        ids.iter()
            .map(|&id| OrderedNode::new(id, OrderedFloat(storage.dist_between(src, id))))
            .collect()
    }

    #[test]
    fn prune_kind_rejects_hamming() {
        let err = prune_kind(DistanceType::Hamming).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("Hamming") || err.to_string().contains("distance type"));
    }

    #[test]
    fn prune_kind_maps_l2_cosine_dot() {
        assert!(matches!(
            prune_kind(DistanceType::L2).unwrap(),
            PruneKind::TriangleInequality
        ));
        assert!(matches!(
            prune_kind(DistanceType::Cosine).unwrap(),
            PruneKind::TriangleInequality
        ));
        assert!(matches!(
            prune_kind(DistanceType::Dot).unwrap(),
            PruneKind::Occluding
        ));
    }

    #[test]
    fn robust_prune_drops_self_and_caps_degree() {
        let storage = l2_line_storage();
        let src = 0;
        // Include src and a duplicate of the nearest neighbor.
        let mut candidates = candidates_for(&storage, src, &[0, 1, 1, 2, 3, 4]);
        let mut scratch = PruneScratch::new();
        let selected = robust_prune(
            &storage,
            src,
            &mut candidates,
            2,
            1.0,
            DEFAULT_MAX_OCCLUSION_SIZE,
            PruneKind::TriangleInequality,
            &mut scratch,
        )
        .unwrap();

        assert_eq!(selected.len(), 2, "selected set size must equal r");
        assert!(
            !selected.contains(&src),
            "selected set must never include src"
        );
        assert!(selected.contains(&1), "nearest neighbor must be kept");
        assert!(
            selected.contains(&4),
            "orthogonal candidate should fill remaining degree; collinear points are occluded"
        );
    }

    #[test]
    fn robust_prune_alpha_one_keeps_nearest() {
        let storage = l2_line_storage();
        let src = 0;
        let mut candidates = candidates_for(&storage, src, &[1, 2, 3, 4]);
        let mut scratch = PruneScratch::new();
        let selected = robust_prune(
            &storage,
            src,
            &mut candidates,
            1,
            1.0,
            DEFAULT_MAX_OCCLUSION_SIZE,
            PruneKind::TriangleInequality,
            &mut scratch,
        )
        .unwrap();

        assert_eq!(selected.as_slice(), &[1]);
    }

    #[test]
    fn update_occlude_factor_occluding_converts_lance_dot_to_ip() {
        // DiskANN3 signed-IP cases; inputs are Lance 1-dot distances (ip = dist - 1).
        let occluded = PruneKind::Occluding.update_occlude_factor(-2.0, -3.0, 0.0, 1.0);
        assert!(
            occluded > 1.0,
            "ik=-3, jk=-4, alpha=1: jk < alpha*ik in IP space → occluded"
        );

        let not_occluded = PruneKind::Occluding.update_occlude_factor(-1.0, 0.0, 0.0, 3.0);
        assert!(
            not_occluded <= 3.0,
            "ik=-2, jk=-1, alpha=3: jk >= alpha*ik in IP space → not occluded"
        );

        // At alpha=2, unconverted 1-dot (0.9 < 1.0) would occlude; signed IP must not.
        let not_occluded_alpha2 = PruneKind::Occluding.update_occlude_factor(0.5, 0.9, 0.0, 2.0);
        assert!(
            not_occluded_alpha2 <= 2.0,
            "alpha=2 unit-range Lance distances must not invert annealing"
        );
    }

    #[test]
    fn robust_prune_dot_occludes_near_duplicate() {
        // Moderately scaled dot geometry: near-duplicate of the nearest neighbor
        // must be occluded; diverse vector must survive (unit-ish v3 would be
        // wrongly occluded because ip(1,3) < ip(src,3) for [1,0] vs [0,1]).
        let values = Float32Array::from(vec![
            1.0, 0.0, // 0 src
            3.0, 0.0, // 1 nearest
            2.9, 0.1, // 2 near-duplicate of 1
            0.0, 5.0, // 3 diverse
        ]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        let storage = FlatFloatStorage::new(fsl, DistanceType::Dot);
        let src = 0;
        let mut candidates = candidates_for(&storage, src, &[1, 2, 3]);
        let mut scratch = PruneScratch::new();
        let selected = robust_prune(
            &storage,
            src,
            &mut candidates,
            2,
            1.0,
            DEFAULT_MAX_OCCLUSION_SIZE,
            PruneKind::Occluding,
            &mut scratch,
        )
        .unwrap();

        assert_eq!(selected.len(), 2);
        assert!(selected.contains(&1));
        assert!(
            selected.contains(&3),
            "diverse candidate should be kept after occluding the near-duplicate"
        );
        assert!(
            !selected.contains(&2),
            "near-duplicate of the selected neighbor must be occluded"
        );
    }
}
