// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! IVF - Inverted File Index

use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{Array, FixedSizeListArray, Float32Array, RecordBatch, UInt32Array};
use arrow_schema::DataType;

pub use builder::IvfBuildParams;
use lance_arrow::RecordBatchExt;
use lance_core::{Error, ROW_ID, Result};
use lance_linalg::distance::{DistanceType, MetricType, dot_distance, l2_distance};
use tracing::instrument;

use crate::vector::bq::builder::RabitQuantizer;
use crate::vector::bq::transform::RQTransformer;
use crate::vector::ivf::transform::PartitionTransformer;
use crate::vector::kmeans::{compute_partitions_arrow_array, kmeans_find_partitions_arrow_array};
use crate::vector::{pq::ProductQuantizer, transform::Transformer};

use super::flat::transform::FlatTransformer;
use super::pq::transform::PQTransformer;
use super::quantizer::Quantization;
use super::residual::ResidualTransform;
use super::sq::ScalarQuantizer;
use super::sq::transform::SQTransformer;
use super::transform::KeepFiniteVectors;
use super::{CENTROID_DIST_FIELD, PART_ID_COLUMN, PART_ID_FIELD, PQ_CODE_COLUMN, SQ_CODE_COLUMN};
use super::{quantizer::Quantizer, residual::compute_residual};

pub mod builder;
pub mod shuffler;
pub mod storage;
mod transform;

/// Create an IVF from the flatten centroids.
///
/// Parameters
/// ----------
/// - *centroids*: a flatten floating number array of centroids.
/// - *dimension*: dimension of the vector.
/// - *metric_type*: metric type to compute pair-wise vector distance.
/// - *transforms*: a list of transforms to apply to the vector column.
/// - *range*: only covers a range of partitions. Default is None
pub fn new_ivf_transformer(
    centroids: FixedSizeListArray,
    metric_type: DistanceType,
    transforms: Vec<Arc<dyn Transformer>>,
) -> IvfTransformer {
    IvfTransformer::new(centroids, metric_type, transforms)
}

pub fn new_ivf_transformer_with_quantizer(
    centroids: FixedSizeListArray,
    metric_type: MetricType,
    vector_column: &str,
    quantizer: Quantizer,
    range: Option<Range<u32>>,
) -> Result<IvfTransformer> {
    new_ivf_transformer_with_quantizer_keep_residual(
        centroids,
        metric_type,
        vector_column,
        quantizer,
        range,
        false,
    )
}

/// Like [`new_ivf_transformer_with_quantizer`], but when `keep_residual_vector`
/// is true the RQ transform keeps residual floats for full-precision graph
/// build (IVF_DISKANN_RQ). IVF_RQ must pass `false` so shuffle stays codes-only.
pub fn new_ivf_transformer_with_quantizer_keep_residual(
    centroids: FixedSizeListArray,
    metric_type: MetricType,
    vector_column: &str,
    quantizer: Quantizer,
    range: Option<Range<u32>>,
    keep_residual_vector: bool,
) -> Result<IvfTransformer> {
    match quantizer {
        Quantizer::Flat(_) | Quantizer::FlatBin(_) => Ok(IvfTransformer::new_flat(
            centroids,
            metric_type,
            vector_column,
            range,
        )),
        Quantizer::Product(pq) => Ok(IvfTransformer::with_pq(
            centroids,
            metric_type,
            vector_column,
            pq,
            range,
        )),
        Quantizer::Scalar(sq) => Ok(IvfTransformer::with_sq(
            centroids,
            metric_type,
            vector_column,
            sq,
            range,
        )),
        Quantizer::Rabit(rq) => IvfTransformer::with_rq(
            centroids,
            metric_type,
            vector_column,
            rq,
            range,
            keep_residual_vector,
        ),
    }
}

/// Quantize vectors that already belong to `partition_id`.
///
/// Disk merge rebuilds each old partition against the centroid it was stored
/// with. Nearest-centroid assignment would leave residuals for a different
/// partition than search subtracts.
pub fn transform_assigned_rq_partition(
    centroids: &FixedSizeListArray,
    metric_type: MetricType,
    vector_column: &str,
    rq: RabitQuantizer,
    partition_id: u32,
    batch: &RecordBatch,
) -> Result<RecordBatch> {
    if batch.num_rows() == 0 {
        return Ok(batch.clone());
    }
    let mut batch = super::transform::Flatten::new(vector_column).transform(batch)?;
    let distance_type = if metric_type == MetricType::Cosine {
        batch = super::transform::NormalizeTransformer::new(vector_column).transform(&batch)?;
        MetricType::L2
    } else {
        metric_type
    };
    batch = KeepFiniteVectors::new(vector_column).transform(&batch)?;
    if batch.num_rows() == 0 {
        return Ok(batch);
    }
    if partition_id as usize >= centroids.len() {
        return Err(Error::invalid_input(format!(
            "partition {partition_id} is outside {} centroids",
            centroids.len()
        )));
    }
    if centroids.value_type() != DataType::Float32 {
        return Err(Error::invalid_input(format!(
            "rebuilding IVF_DISKANN_RQ expects float32 centroids, got {}",
            centroids.value_type()
        )));
    }
    let dists = {
        let vectors = batch
            .column_by_name(vector_column)
            .ok_or_else(|| {
                Error::index(format!(
                    "column {vector_column} not found while rebuilding partition {partition_id}"
                ))
            })?
            .as_fixed_size_list();
        let centroid_values = centroids.value(partition_id as usize);
        let centroid = centroid_values.as_primitive::<Float32Type>().values();
        distances_to_centroid(vectors, centroid, distance_type)?
    };
    let part_ids = UInt32Array::from(vec![partition_id; batch.num_rows()]);
    batch = batch
        .try_with_column(PART_ID_FIELD.clone(), Arc::new(part_ids))?
        .try_with_column(CENTROID_DIST_FIELD.clone(), Arc::new(dists))?;
    batch = ResidualTransform::new(centroids.clone(), PART_ID_COLUMN, vector_column)
        .transform(&batch)?;
    batch = RQTransformer::new(rq, distance_type, centroids.clone(), vector_column)?
        .with_keep_residual_vector(true)
        .transform(&batch)?;
    if batch.column_by_name(PART_ID_COLUMN).is_some() {
        batch = batch.drop_column(PART_ID_COLUMN)?;
    }
    // Shuffle output is `_rowid`, residual vector, then RQ columns. Rebuild
    // batches are concatenated with those, so the field order has to match.
    let row_id_idx = batch.schema().index_of(ROW_ID)?;
    let vector_idx = batch.schema().index_of(vector_column)?;
    let mut projection = Vec::with_capacity(batch.num_columns());
    projection.push(row_id_idx);
    projection.push(vector_idx);
    for idx in 0..batch.num_columns() {
        if idx != row_id_idx && idx != vector_idx {
            projection.push(idx);
        }
    }
    Ok(batch.project(&projection)?)
}

fn distances_to_centroid(
    vectors: &FixedSizeListArray,
    centroid: &[f32],
    distance_type: DistanceType,
) -> Result<Float32Array> {
    if vectors.value_type() != DataType::Float32 {
        return Err(Error::invalid_input(format!(
            "rebuilding IVF_DISKANN_RQ expects float32 vectors, got {}",
            vectors.value_type()
        )));
    }
    if vectors.value_length() as usize != centroid.len() {
        return Err(Error::invalid_input(format!(
            "vector dimension {} does not match centroid dimension {}",
            vectors.value_length(),
            centroid.len()
        )));
    }
    let mut dists = Vec::with_capacity(vectors.len());
    for row in 0..vectors.len() {
        let values = vectors.value(row);
        let values = values.as_primitive::<Float32Type>();
        let distance = match distance_type {
            DistanceType::L2 => l2_distance(values.values(), centroid),
            DistanceType::Dot => dot_distance(values.values(), centroid),
            other => {
                return Err(Error::invalid_input(format!(
                    "rebuilding IVF_DISKANN_RQ does not support distance type {other}"
                )));
            }
        };
        dists.push(distance);
    }
    Ok(Float32Array::from(dists))
}

/// IVF - IVF file partition
///
#[derive(Debug)]
pub struct IvfTransformer {
    /// Centroids of a cluster algorithm, to run IVF.
    ///
    /// It is a 2-D `(num_partitions * dimension)` of floating array.
    centroids: FixedSizeListArray,

    /// Transform applied to each partition.
    transforms: Vec<Arc<dyn Transformer>>,

    /// Metric type to compute pair-wise vector distance.
    distance_type: DistanceType,
}

impl IvfTransformer {
    /// Create a new Ivf model.
    pub fn new(
        centroids: FixedSizeListArray,
        metric_type: MetricType,
        transforms: Vec<Arc<dyn Transformer>>,
    ) -> Self {
        Self {
            centroids,
            distance_type: metric_type,
            transforms,
        }
    }

    pub fn new_partition_transformer(
        centroids: FixedSizeListArray,
        distance_type: DistanceType,
        vector_column: &str,
    ) -> Self {
        let mut transforms: Vec<Arc<dyn Transformer>> =
            vec![Arc::new(super::transform::Flatten::new(vector_column))];

        let distance_type = if distance_type == MetricType::Cosine {
            transforms.push(Arc::new(super::transform::NormalizeTransformer::new(
                vector_column,
            )));
            MetricType::L2
        } else {
            distance_type
        };
        transforms.push(Arc::new(KeepFiniteVectors::new(vector_column)));

        let partition_transform = Arc::new(PartitionTransformer::new(
            centroids.clone(),
            distance_type,
            vector_column,
        ));
        transforms.push(partition_transform);
        Self::new(centroids, distance_type, transforms)
    }

    pub fn new_flat(
        centroids: FixedSizeListArray,
        distance_type: DistanceType,
        vector_column: &str,
        range: Option<Range<u32>>,
    ) -> Self {
        let mut transforms: Vec<Arc<dyn Transformer>> =
            vec![Arc::new(super::transform::Flatten::new(vector_column))];

        let dt = if distance_type == DistanceType::Cosine {
            transforms.push(Arc::new(super::transform::NormalizeTransformer::new(
                vector_column,
            )));
            MetricType::L2
        } else {
            distance_type
        };
        transforms.push(Arc::new(KeepFiniteVectors::new(vector_column)));

        let ivf_transform = Arc::new(PartitionTransformer::new(
            centroids.clone(),
            dt,
            vector_column,
        ));
        transforms.push(ivf_transform);

        if let Some(range) = range {
            transforms.push(Arc::new(transform::PartitionFilter::new(
                PART_ID_COLUMN,
                range,
            )));
        }

        transforms.push(Arc::new(FlatTransformer::new(vector_column)));

        Self::new(centroids, distance_type, transforms)
    }

    /// Create a IVF_PQ struct.
    pub fn with_pq(
        centroids: FixedSizeListArray,
        distance_type: DistanceType,
        vector_column: &str,
        pq: ProductQuantizer,
        range: Option<Range<u32>>,
    ) -> Self {
        let mut transforms: Vec<Arc<dyn Transformer>> =
            vec![Arc::new(super::transform::Flatten::new(vector_column))];

        let distance_type = if distance_type == MetricType::Cosine {
            transforms.push(Arc::new(super::transform::NormalizeTransformer::new(
                vector_column,
            )));
            MetricType::L2
        } else {
            distance_type
        };
        transforms.push(Arc::new(KeepFiniteVectors::new(vector_column)));

        let partition_transform = Arc::new(PartitionTransformer::new(
            centroids.clone(),
            distance_type,
            vector_column,
        ));
        transforms.push(partition_transform);

        if let Some(range) = range {
            transforms.push(Arc::new(transform::PartitionFilter::new(
                PART_ID_COLUMN,
                range,
            )));
        }

        if ProductQuantizer::use_residual(distance_type) {
            transforms.push(Arc::new(ResidualTransform::new(
                centroids.clone(),
                PART_ID_COLUMN,
                vector_column,
            )));
        }
        transforms.push(Arc::new(PQTransformer::new(
            pq,
            vector_column,
            PQ_CODE_COLUMN,
        )));

        Self::new(centroids, distance_type, transforms)
    }

    fn with_sq(
        centroids: FixedSizeListArray,
        metric_type: MetricType,
        vector_column: &str,
        sq: ScalarQuantizer,
        range: Option<Range<u32>>,
    ) -> Self {
        let mut transforms: Vec<Arc<dyn Transformer>> =
            vec![Arc::new(super::transform::Flatten::new(vector_column))];

        let distance_type = if metric_type == MetricType::Cosine {
            transforms.push(Arc::new(super::transform::NormalizeTransformer::new(
                vector_column,
            )));
            MetricType::L2
        } else {
            metric_type
        };
        transforms.push(Arc::new(KeepFiniteVectors::new(vector_column)));

        let partition_transformer = Arc::new(PartitionTransformer::new(
            centroids.clone(),
            distance_type,
            vector_column,
        ));
        transforms.push(partition_transformer);

        if let Some(range) = range {
            transforms.push(Arc::new(transform::PartitionFilter::new(
                PART_ID_COLUMN,
                range,
            )));
        }

        transforms.push(Arc::new(SQTransformer::new(
            sq,
            vector_column.to_owned(),
            SQ_CODE_COLUMN.to_owned(),
        )));

        Self::new(centroids, distance_type, transforms)
    }

    fn with_rq(
        centroids: FixedSizeListArray,
        distance_type: DistanceType,
        vector_column: &str,
        rq: RabitQuantizer,
        range: Option<Range<u32>>,
        keep_residual_vector: bool,
    ) -> Result<Self> {
        let mut transforms: Vec<Arc<dyn Transformer>> =
            vec![Arc::new(super::transform::Flatten::new(vector_column))];

        let distance_type = if distance_type == MetricType::Cosine {
            transforms.push(Arc::new(super::transform::NormalizeTransformer::new(
                vector_column,
            )));
            MetricType::L2
        } else {
            distance_type
        };
        transforms.push(Arc::new(KeepFiniteVectors::new(vector_column)));

        let partition_transform = Arc::new(
            PartitionTransformer::new(centroids.clone(), distance_type, vector_column)
                .with_distance(true),
        );
        transforms.push(partition_transform);

        if let Some(range) = range {
            transforms.push(Arc::new(transform::PartitionFilter::new(
                PART_ID_COLUMN,
                range,
            )));
        }

        transforms.push(Arc::new(ResidualTransform::new(
            centroids.clone(),
            PART_ID_COLUMN,
            vector_column,
        )));

        transforms.push(Arc::new(
            RQTransformer::new(rq, distance_type, centroids.clone(), vector_column)?
                .with_keep_residual_vector(keep_residual_vector),
        ));

        Ok(Self::new(centroids, distance_type, transforms))
    }

    #[inline]
    pub fn compute_residual(&self, data: &FixedSizeListArray) -> Result<FixedSizeListArray> {
        compute_residual(&self.centroids, data, Some(self.distance_type), None)
    }

    #[inline]
    pub fn compute_partitions(&self, data: &FixedSizeListArray) -> Result<UInt32Array> {
        Ok(
            compute_partitions_arrow_array(&self.centroids, data, self.distance_type)
                .map(|(part_ids, _)| part_ids.into())?,
        )
    }

    pub fn find_partitions(
        &self,
        query: &dyn Array,
        nprobes: usize,
    ) -> Result<(UInt32Array, Float32Array)> {
        Ok(kmeans_find_partitions_arrow_array(
            &self.centroids,
            query,
            nprobes,
            self.distance_type,
        )?)
    }
}

impl Transformer for IvfTransformer {
    #[instrument(name = "IvfTransformer::transform", level = "debug", skip_all)]
    fn transform(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let mut batch = batch.clone();
        for transform in self.transforms.as_slice() {
            batch = transform.transform(&batch)?;
        }
        Ok(batch)
    }
}
