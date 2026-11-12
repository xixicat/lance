// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Parameters for building and searching DiskANN / Vamana indices.

use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use serde::{Deserialize, Serialize};

use super::{DEFAULT_MAX_OCCLUSION_SIZE, GRAPH_SLACK_FACTOR};
use crate::vector::{ApproxMode, Query};

/// How disk sectors are filled when `storage` is [`DiskannStorageType::Disk`].
///
/// Memory layout ignores this. Default is [`DiskannPageOrder::Identity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf, Default)]
#[serde(rename_all = "snake_case")]
pub enum DiskannPageOrder {
    /// Keep build-time node ids and pack them in that order.
    #[default]
    Identity,
    /// Greedy page fill from the entry point, then renumber so neighbors share sectors.
    NeighborFirst,
}

impl DiskannPageOrder {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::NeighborFirst => "neighbor_first",
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "" | "identity" => Ok(Self::Identity),
            "neighbor_first" => Ok(Self::NeighborFirst),
            other => Err(Error::invalid_input(format!(
                "unknown diskann page_order {other:?}, expected \"identity\" or \"neighbor_first\""
            ))),
        }
    }
}

/// Precision of the in-memory vectors used while linking nodes.
///
/// This only affects graph construction. The persisted graph, its codes, and
/// the search path are unchanged, so a build may use a cheaper precision than
/// the one queries are evaluated in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf, Default)]
#[serde(rename_all = "snake_case")]
pub enum DiskannBuildPrecision {
    /// Full-precision f32 vectors. Exact build distances (default).
    #[default]
    F32,
    /// f16 vectors. Distances carry ~1e-3 relative error, but every distance
    /// evaluation reads half the bytes, which is the build's bottleneck.
    /// Requires the `fp16kernels` feature; without it the build logs a warning
    /// and falls back to f32, because the scalar f16 path is much slower.
    F16,
}

impl DiskannBuildPrecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "" | "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            other => Err(Error::invalid_input(format!(
                "unknown diskann build_precision {other:?}, expected \"f32\" or \"f16\""
            ))),
        }
    }
}

/// Where the Vamana graph adjacency is stored during build and search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub enum DiskannStorageType {
    /// In-memory adjacency lists (Phase 0–1 default).
    Memory,
    /// On-disk packed adjacency (future phase).
    Disk,
}

/// Parameters for building a Vamana graph (DiskANN-style index).
#[derive(Debug, Clone, Serialize, Deserialize, DeepSizeOf)]
pub struct DiskannBuildParams {
    /// Target out-degree after pruning (max neighbors per node).
    pub r: usize,
    /// Candidate list size during greedy search at build time.
    pub l_build: usize,
    /// Robust prune alpha (>= 1.0).
    pub alpha: f32,
    /// Maximum reverse edges to add per insertion before pruning the destination.
    pub max_backedges: usize,
    /// Number of full-graph build passes (each pass rewrites out-edges).
    pub num_iterations: usize,
    /// If true, pick the medoid (mean vector, nearest existing node) as entry point.
    pub use_medoid: bool,
    /// Cap on candidates considered during occlusion pruning.
    pub max_occlusion_size: usize,
    /// Number of vectors ahead to prefetch while building the graph.
    pub prefetch_distance: Option<usize>,
    /// Physical storage layout for the graph.
    pub storage: DiskannStorageType,
    /// Sector fill order. Only used when `storage` is disk.
    /// Missing values deserialize as [`DiskannPageOrder::Identity`].
    #[serde(default)]
    pub page_order: DiskannPageOrder,
    /// Precision of the in-memory vectors used while linking nodes.
    /// Missing values deserialize as [`DiskannBuildPrecision::F32`].
    #[serde(default)]
    pub build_precision: DiskannBuildPrecision,
}

impl Default for DiskannBuildParams {
    fn default() -> Self {
        Self {
            r: 32,
            l_build: 100,
            alpha: 1.2,
            max_backedges: 32,
            num_iterations: 1,
            use_medoid: true,
            max_occlusion_size: DEFAULT_MAX_OCCLUSION_SIZE,
            prefetch_distance: Some(2),
            storage: DiskannStorageType::Memory,
            page_order: DiskannPageOrder::Identity,
            build_precision: DiskannBuildPrecision::F32,
        }
    }
}

impl From<&DiskannBuildParams> for crate::pb::DiskannParameters {
    fn from(params: &DiskannBuildParams) -> Self {
        Self {
            r: params.r as u32,
            l_build: params.l_build as u32,
            alpha: params.alpha,
            max_backedges: params.max_backedges as u32,
            num_iterations: params.num_iterations as u32,
            use_medoid: params.use_medoid,
            max_occlusion_size: params.max_occlusion_size as u32,
            prefetch_distance: params.prefetch_distance.map(|d| d as u32),
            storage: match params.storage {
                DiskannStorageType::Memory => "memory".to_string(),
                DiskannStorageType::Disk => "disk".to_string(),
            },
            page_order: params.page_order.as_str().to_string(),
            build_precision: params.build_precision.as_str().to_string(),
        }
    }
}

impl TryFrom<crate::pb::DiskannParameters> for DiskannBuildParams {
    type Error = Error;

    fn try_from(proto: crate::pb::DiskannParameters) -> Result<Self> {
        let storage = match proto.storage.as_str() {
            "memory" => DiskannStorageType::Memory,
            "disk" => DiskannStorageType::Disk,
            other => {
                return Err(Error::invalid_input(format!(
                    "unknown diskann storage {other:?}, expected \"memory\" or \"disk\""
                )));
            }
        };
        Ok(Self {
            r: proto.r as usize,
            l_build: proto.l_build as usize,
            alpha: proto.alpha,
            max_backedges: proto.max_backedges as usize,
            num_iterations: proto.num_iterations as usize,
            use_medoid: proto.use_medoid,
            max_occlusion_size: proto.max_occlusion_size as usize,
            prefetch_distance: proto.prefetch_distance.map(|d| d as usize),
            storage,
            page_order: DiskannPageOrder::parse(&proto.page_order)?,
            build_precision: DiskannBuildPrecision::parse(&proto.build_precision)?,
        })
    }
}

impl DiskannBuildParams {
    /// Set the target out-degree `r`. If `max_backedges` still equals the previous
    /// `r`, it is updated to match the new value.
    pub fn with_r(mut self, r: usize) -> Self {
        if self.max_backedges == self.r {
            self.max_backedges = r;
        }
        self.r = r;
        self
    }

    /// Set the build-time candidate list size.
    pub fn with_l_build(mut self, l_build: usize) -> Self {
        self.l_build = l_build;
        self
    }

    /// Set the robust-prune alpha factor (must be >= 1.0; validated at build time).
    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the maximum reverse edges per insertion. Must be in `1..=r`.
    pub fn with_max_backedges(self, n: usize) -> Result<Self> {
        if n == 0 {
            return Err(Error::invalid_input(format!(
                "max_backedges must be at least 1, got {n}"
            )));
        }
        if n > self.r {
            return Err(Error::invalid_input(format!(
                "max_backedges ({n}) must not exceed r ({})",
                self.r
            )));
        }
        Ok(Self {
            max_backedges: n,
            ..self
        })
    }

    /// Set the number of full-graph build iterations.
    pub fn with_num_iterations(mut self, num_iterations: usize) -> Self {
        self.num_iterations = num_iterations;
        self
    }

    /// Enable or disable medoid-based entry point selection.
    pub fn with_use_medoid(mut self, use_medoid: bool) -> Self {
        self.use_medoid = use_medoid;
        self
    }

    /// Set the occlusion candidate pool cap for robust prune.
    pub fn with_max_occlusion_size(mut self, max_occlusion_size: usize) -> Self {
        self.max_occlusion_size = max_occlusion_size;
        self
    }

    /// Set the prefetch distance during graph construction.
    pub fn with_prefetch_distance(mut self, prefetch_distance: Option<usize>) -> Self {
        self.prefetch_distance = prefetch_distance;
        self
    }

    /// Select the physical graph storage layout.
    pub fn with_storage(mut self, storage: DiskannStorageType) -> Self {
        self.storage = storage;
        self
    }

    /// Select how disk sectors are filled. Ignored for memory layout.
    pub fn with_page_order(mut self, page_order: DiskannPageOrder) -> Self {
        self.page_order = page_order;
        self
    }

    /// Select the precision of the in-memory vectors used while linking.
    pub fn with_build_precision(mut self, build_precision: DiskannBuildPrecision) -> Self {
        self.build_precision = build_precision;
        self
    }

    /// Maximum allowed degree before reverse-edge pruning (`ceil(r * 1.3)`).
    pub fn max_degree(&self) -> usize {
        (self.r as f32 * GRAPH_SLACK_FACTOR).ceil() as usize
    }

    /// Validate build parameters. Called at build boundaries; does not clamp values.
    pub fn validate(&self) -> Result<()> {
        if self.r < 1 {
            return Err(Error::invalid_input(format!(
                "r must be at least 1, got {}",
                self.r
            )));
        }
        if self.l_build < self.r {
            return Err(Error::invalid_input(format!(
                "l_build ({}) must be at least r ({})",
                self.l_build, self.r
            )));
        }
        if self.alpha < 1.0 {
            return Err(Error::invalid_input(format!(
                "alpha must be at least 1.0, got {}",
                self.alpha
            )));
        }
        if self.max_backedges == 0 || self.max_backedges > self.r {
            return Err(Error::invalid_input(format!(
                "max_backedges ({}) must be in 1..=r ({})",
                self.max_backedges, self.r
            )));
        }
        if self.max_occlusion_size < self.r {
            return Err(Error::invalid_input(format!(
                "max_occlusion_size ({}) must be at least r ({})",
                self.max_occlusion_size, self.r
            )));
        }
        if self.num_iterations < 1 {
            return Err(Error::invalid_input(format!(
                "num_iterations must be at least 1, got {}",
                self.num_iterations
            )));
        }
        Ok(())
    }
}

/// Query parameters for Vamana / DiskANN search.
#[derive(Debug, Clone, Copy)]
pub struct DiskannQueryParams {
    /// Candidate list size during greedy search at query time.
    pub l_search: usize,
    /// Optional lower bound (inclusive) on distance.
    pub lower_bound: Option<f32>,
    /// Optional upper bound (exclusive) on distance.
    pub upper_bound: Option<f32>,
    /// Distance from the query vector to the partition centroid (IVF context).
    pub dist_q_c: f32,
    /// Speed / accuracy tradeoff forwarded to the distance calculator (RQ).
    pub approx_mode: ApproxMode,
    /// Frontier width for disk sector search. Memory search ignores this.
    pub beam_width: usize,
}

impl From<&Query> for DiskannQueryParams {
    fn from(query: &Query) -> Self {
        let k = query.k * query.refine_factor.unwrap_or(1) as usize;
        Self {
            l_search: query.ef.unwrap_or(k + k / 2),
            lower_bound: query.lower_bound,
            upper_bound: query.upper_bound,
            dist_q_c: query.dist_q_c,
            approx_mode: query.approx_mode,
            beam_width: super::disk::DEFAULT_BEAM_WIDTH,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_core::Error;

    #[test]
    fn default_params_match_spec() {
        let p = DiskannBuildParams::default();
        assert_eq!(p.r, 32);
        assert_eq!(p.l_build, 100);
        assert_eq!(p.alpha, 1.2);
        assert_eq!(p.max_backedges, 32);
        assert_eq!(p.num_iterations, 1);
        assert!(p.use_medoid);
        assert_eq!(p.max_occlusion_size, 750);
        assert_eq!(p.prefetch_distance, Some(2));
        assert_eq!(p.storage, DiskannStorageType::Memory);
        assert_eq!(p.page_order, DiskannPageOrder::Identity);
        assert_eq!(p.build_precision, DiskannBuildPrecision::F32);
        assert_eq!(p.max_degree(), 42); // ceil(32 * 1.3) = 42
    }

    #[test]
    fn build_precision_proto_roundtrip() {
        let params = DiskannBuildParams::default().with_build_precision(DiskannBuildPrecision::F16);
        let proto = crate::pb::DiskannParameters::from(&params);
        assert_eq!(proto.build_precision, "f16");
        let restored = DiskannBuildParams::try_from(proto).unwrap();
        assert_eq!(restored.build_precision, DiskannBuildPrecision::F16);
    }

    #[test]
    fn build_precision_rejects_unknown_value() {
        let err = DiskannBuildPrecision::parse("fp16").unwrap_err();
        assert!(err.to_string().contains("build_precision"), "{err}");
    }

    #[test]
    fn with_r_updates_matching_max_backedges() {
        let p = DiskannBuildParams::default().with_r(16);
        assert_eq!(p.r, 16);
        assert_eq!(p.max_backedges, 16);
    }

    #[test]
    fn reject_max_backedges_greater_than_r() {
        let err = DiskannBuildParams::default()
            .with_max_backedges(33)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("max_backedges"));
    }

    #[test]
    fn reject_l_build_less_than_r() {
        let err = DiskannBuildParams::default()
            .with_l_build(8)
            .validate()
            .unwrap_err();
        assert!(err.to_string().contains("l_build"));
    }

    #[test]
    fn missing_page_order_defaults_to_identity() {
        let mut value = serde_json::to_value(DiskannBuildParams::default()).unwrap();
        value.as_object_mut().unwrap().remove("page_order");
        let restored: DiskannBuildParams = serde_json::from_value(value).unwrap();
        assert_eq!(restored.page_order, DiskannPageOrder::Identity);
    }

    #[test]
    fn page_order_proto_roundtrip() {
        let params = DiskannBuildParams::default().with_page_order(DiskannPageOrder::NeighborFirst);
        let proto = crate::pb::DiskannParameters::from(&params);
        assert_eq!(proto.page_order, "neighbor_first");
        let restored = DiskannBuildParams::try_from(proto).unwrap();
        assert_eq!(restored.page_order, DiskannPageOrder::NeighborFirst);

        let mut absent = crate::pb::DiskannParameters::from(&DiskannBuildParams::default());
        absent.page_order.clear();
        let restored = DiskannBuildParams::try_from(absent).unwrap();
        assert_eq!(restored.page_order, DiskannPageOrder::Identity);
    }

    #[test]
    fn page_order_rejects_neighbor_alias() {
        let err = DiskannPageOrder::parse("neighbor").unwrap_err();
        assert!(err.to_string().contains("neighbor_first"), "{err}");
    }

    #[test]
    fn reject_alpha_below_one() {
        let err = DiskannBuildParams::default()
            .with_alpha(0.9)
            .validate()
            .unwrap_err();
        assert!(err.to_string().contains("alpha"));
    }
}
