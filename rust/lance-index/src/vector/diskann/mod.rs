// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

pub mod builder;
pub mod disk;
pub mod graph;
pub mod layout;
pub mod online;
pub mod params;
pub mod prune;
pub mod reorder;
pub mod search;
pub mod storage;

pub use disk::{DiskPlacement, DiskSectorImage, SharedDiskImage};

pub use builder::Vamana;
pub use params::{
    DiskannBuildParams, DiskannBuildPrecision, DiskannPageOrder, DiskannQueryParams,
    DiskannStorageType,
};

use arrow_schema::{DataType, Field};
use std::sync::LazyLock;

pub const DISKANN_TYPE: &str = "DISKANN";
pub const DISKANN_METADATA_KEY: &str = "lance:diskann";
pub const VECTOR_ID_COL: &str = "__vector_id";
pub const GRAPH_SLACK_FACTOR: f32 = 1.3;
pub const DEFAULT_MAX_OCCLUSION_SIZE: usize = 750;
pub const SENTINEL_NEIGHBOR: u32 = u32::MAX;
pub const VAMANA_BUILD_RNG_SEED: u64 = 42;

pub type NodeId = u32;

pub static VECTOR_ID_FIELD: LazyLock<Field> =
    LazyLock::new(|| Field::new(VECTOR_ID_COL, DataType::UInt32, true));
