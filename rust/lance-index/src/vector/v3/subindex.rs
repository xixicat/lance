// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::utils::row_addr_remap::RowAddrRemap;
use std::collections::BinaryHeap;
use std::fmt::Debug;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

use crate::metrics::MetricsCollector;
use crate::vector::graph::OrderedNode;
use crate::vector::storage::{QueryResidual, QueryScratch, VectorStore};
use crate::vector::{diskann, flat, hnsw};
use crate::{prefilter::PreFilter, vector::Query};
/// A sub index for IVF index
pub trait IvfSubIndex: Send + Sync + Debug + DeepSizeOf {
    type QueryParams: Send + Sync + for<'a> From<&'a Query>;
    type BuildParams: Clone + Send + Sync;

    /// Load the sub index from a record batch with a single row
    fn load(data: RecordBatch) -> Result<Self>
    where
        Self: Sized;

    fn name() -> &'static str;

    fn metadata_key() -> &'static str;

    /// Return the schema of the sub index
    fn schema() -> arrow_schema::SchemaRef;

    /// The subset of [`Self::schema`] that [`Self::load`] actually reads.
    ///
    /// Index files always carry the full `schema()`, so narrowing the read is
    /// purely a storage optimization: it keeps write-only columns from being
    /// fetched, without changing what is written. `None` reads every column.
    fn read_columns() -> Option<&'static [&'static str]> {
        None
    }

    /// When true, IVF builds the graph on full-precision partition vectors
    /// even if quantized storage is written for search (scheme B).
    fn index_on_full_precision() -> bool {
        false
    }

    /// When true, quantized payloads are stored in the graph sectors and the
    /// auxiliary file keeps only row ids.
    fn stores_quantization_in_graph(_params: &Self::BuildParams) -> bool {
        false
    }

    /// Pack the deferred disk image with the quantization `codes`.
    ///
    /// `codes` are in build order, one record per node. A disk build defers
    /// its sector pack until this call, because the codes determine the record
    /// length and therefore the page layout. The default leaves the sub-index
    /// unchanged.
    fn with_disk_records(self, codes: Vec<Vec<u8>>) -> Result<Self>
    where
        Self: Sized,
    {
        let _ = codes;
        Ok(self)
    }

    /// Search the sub index for nearest neighbors.
    /// # Arguments:
    /// * `query` - The query vector
    /// * `k` - The number of nearest neighbors to return
    /// * `params` - The query parameters
    /// * `prefilter` - The prefilter object indicating which vectors to skip
    fn search(
        &self,
        query: ArrayRef,
        k: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch>;

    /// Search the sub-index, reusing scratch buffers owned by the caller.
    #[allow(clippy::too_many_arguments)]
    fn search_with_scratch(
        &self,
        query: ArrayRef,
        k: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
        _residual: Option<QueryResidual<'_>>,
        _scratch: &mut QueryScratch,
    ) -> Result<RecordBatch> {
        self.search(query, k, params, storage, prefilter, metrics)
    }

    /// Return true if this sub-index can accumulate candidates into a caller-owned heap.
    fn supports_global_topk_heap() -> bool {
        false
    }

    /// Search this partition and accumulate candidates into a caller-owned top-k heap.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_topk(
        &self,
        _query: ArrayRef,
        _k: usize,
        _params: Self::QueryParams,
        _storage: &impl VectorStore,
        _prefilter: Arc<dyn PreFilter>,
        _heap: &mut BinaryHeap<OrderedNode<u64>>,
        _metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        unimplemented!("global top-k heap search is not supported for this sub-index")
    }

    /// Search this partition and accumulate candidates into a caller-owned top-k heap,
    /// reusing scratch buffers owned by the caller.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_topk_with_scratch(
        &self,
        query: ArrayRef,
        k: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        heap: &mut BinaryHeap<OrderedNode<u64>>,
        _residual: Option<QueryResidual<'_>>,
        _scratch: &mut QueryScratch,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        self.accumulate_topk(query, k, params, storage, prefilter, heap, metrics)
    }

    /// Given a vector storage, containing all the data for the IVF partition, build the sub index.
    fn index_vectors(storage: &impl VectorStore, params: Self::BuildParams) -> Result<Self>
    where
        Self: Sized;

    fn remap(&self, mapping: &RowAddrRemap, store: &impl VectorStore) -> Result<Self>
    where
        Self: Sized;

    /// Encode the sub index into a record batch
    fn to_batch(&self) -> Result<RecordBatch>;

    /// Packed sector image when this sub-index was built with disk layout.
    fn disk_sector_image(&self) -> Option<Arc<diskann::DiskSectorImage>> {
        None
    }

    /// Global-buffer coordinates of a disk graph loaded from an index file.
    fn disk_placement(&self) -> Option<diskann::DiskPlacement> {
        None
    }

    /// Search packed sectors. `score` reads the code bytes stored on each node.
    /// `storage` supplies row ids in that same packed order.
    fn search_from_source(
        &self,
        _source: &dyn diskann::disk::SectorSource,
        _k: usize,
        _l_search: usize,
        _beam_width: usize,
        _lower_bound: Option<f32>,
        _upper_bound: Option<f32>,
        _score: Arc<dyn Fn(&[u8]) -> f32 + Send + Sync>,
        _accept_row: Arc<dyn Fn(u64) -> bool + Send + Sync>,
    ) -> impl std::future::Future<Output = Result<RecordBatch>> + Send {
        async {
            Err(Error::not_supported(
                "this sub-index has no disk sector layout".to_string(),
            ))
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum SubIndexType {
    Flat,
    Hnsw,
    Diskann,
}

impl std::fmt::Display for SubIndexType {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::Flat => write!(f, "{}", flat::index::FlatIndex::name()),
            Self::Hnsw => write!(f, "{}", hnsw::builder::HNSW::name()),
            Self::Diskann => write!(f, "{}", diskann::Vamana::name()),
        }
    }
}

impl TryFrom<&str> for SubIndexType {
    type Error = Error;

    fn try_from(value: &str) -> Result<Self> {
        match value {
            "FLAT" => Ok(Self::Flat),
            "HNSW" => Ok(Self::Hnsw),
            diskann::DISKANN_TYPE => Ok(Self::Diskann),
            _ => Err(Error::index(format!("unknown sub index type {}", value))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diskann_display_and_try_from() {
        assert_eq!(SubIndexType::Diskann.to_string(), "DISKANN");
        assert!(matches!(
            SubIndexType::try_from("DISKANN").unwrap(),
            SubIndexType::Diskann
        ));
    }
}
