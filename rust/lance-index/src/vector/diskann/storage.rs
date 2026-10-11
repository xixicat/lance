// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Arrow encode/decode for in-memory Vamana graphs.

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

use arrow::array::{AsArray, ListBuilder, UInt32Builder};
use arrow::datatypes::UInt32Type;
use arrow_array::RecordBatch;
use arrow_array::builder::Float32Builder;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use super::graph::LoadedVamanaGraph;
use super::params::DiskannBuildParams;
use super::{DISKANN_METADATA_KEY, NodeId, VECTOR_ID_COL, VECTOR_ID_FIELD};
use crate::vector::graph::{BorrowingGraph, DISTS_FIELD, NEIGHBORS_COL, NEIGHBORS_FIELD};

/// Persist [`RoaringBitmap`] as a base64 string. Empty bitmaps serialize as
/// `""`; `""` and `"[]"` both deserialize to empty (RoaringBitmap has no serde feature).
pub(crate) mod deleted_bitmap_serde {
    use super::*;
    use serde::de::Error as DeError;
    use serde::{Deserializer, Serializer};

    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    fn encode_base64(input: &[u8]) -> String {
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        for chunk in input.chunks(3) {
            let b0 = u32::from(chunk[0]);
            let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
            let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(ALPHABET[((n >> 18) & 63) as usize] as char);
            out.push(ALPHABET[((n >> 12) & 63) as usize] as char);
            if chunk.len() > 1 {
                out.push(ALPHABET[((n >> 6) & 63) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(ALPHABET[(n & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    fn decode_base64(input: &str) -> std::result::Result<Vec<u8>, &'static str> {
        fn val(c: u8) -> std::result::Result<u32, &'static str> {
            match c {
                b'A'..=b'Z' => Ok(u32::from(c - b'A')),
                b'a'..=b'z' => Ok(u32::from(c - b'a' + 26)),
                b'0'..=b'9' => Ok(u32::from(c - b'0' + 52)),
                b'+' => Ok(62),
                b'/' => Ok(63),
                _ => Err("invalid base64 character"),
            }
        }

        if !input.len().is_multiple_of(4) {
            return Err("base64 length must be a multiple of 4");
        }
        let bytes = input.as_bytes();
        let mut out = Vec::with_capacity(input.len() / 4 * 3);
        for chunk in bytes.chunks(4) {
            let pad = usize::from(chunk[2] == b'=') + usize::from(chunk[3] == b'=');
            let n = (val(chunk[0])? << 18)
                | (val(chunk[1])? << 12)
                | (if chunk[2] == b'=' {
                    0
                } else {
                    val(chunk[2])? << 6
                })
                | if chunk[3] == b'=' { 0 } else { val(chunk[3])? };
            out.push((n >> 16) as u8);
            if pad < 2 {
                out.push((n >> 8) as u8);
            }
            if pad < 1 {
                out.push(n as u8);
            }
        }
        Ok(out)
    }

    pub fn serialize<S: Serializer>(
        bitmap: &RoaringBitmap,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        if bitmap.is_empty() {
            return serializer.serialize_str("");
        }
        let mut buf = Vec::with_capacity(bitmap.serialized_size());
        bitmap
            .serialize_into(&mut buf)
            .map_err(serde::ser::Error::custom)?;
        serializer.serialize_str(&encode_base64(&buf))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<RoaringBitmap, D::Error> {
        let s = String::deserialize(deserializer)?;
        if s.is_empty() || s == "[]" {
            return Ok(RoaringBitmap::new());
        }
        let bytes = decode_base64(&s).map_err(DeError::custom)?;
        RoaringBitmap::deserialize_from(Cursor::new(bytes)).map_err(DeError::custom)
    }
}

/// Schema metadata stored under [`DISKANN_METADATA_KEY`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VamanaMetadata {
    pub entry_point: NodeId,
    pub params: DiskannBuildParams,
    /// Packed on-disk slot width. Memory layout leaves this `None`.
    pub node_len: Option<u32>,
    /// Nodes stored in one 4KB sector. Set only for `storage=disk`.
    #[serde(default)]
    pub nodes_per_sector: Option<u32>,
    /// Inline code bytes per node. `Some(0)` is adjacency-only.
    #[serde(default)]
    pub code_len: Option<u32>,
    /// Neighbor slots reserved in each disk record (`max_degree`, not `r`).
    #[serde(default)]
    pub max_degree_slots: Option<u32>,
    /// First global-buffer index of sector 0. One sector per buffer after that.
    #[serde(default)]
    pub sector_buffer_base: Option<u32>,
    #[serde(default)]
    pub num_sectors: Option<u32>,
    pub num_nodes: u32,
    /// Soft-deleted partition-local node ids. Empty after a static build.
    #[serde(with = "deleted_bitmap_serde")]
    pub deleted: RoaringBitmap,
}

impl DeepSizeOf for VamanaMetadata {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.params.deep_size_of_children(context) + self.deleted.serialized_size()
    }
}

fn graph_schema(metadata: HashMap<String, String>) -> arrow_schema::SchemaRef {
    arrow_schema::Schema::new(vec![
        VECTOR_ID_FIELD.clone(),
        NEIGHBORS_FIELD.clone(),
        DISTS_FIELD.clone(),
    ])
    .with_metadata(metadata)
    .into()
}

/// Encode adjacency lists plus [`VamanaMetadata`] into a single Arrow batch.
pub fn encode_graph(graph: &impl BorrowingGraph, meta: &VamanaMetadata) -> Result<RecordBatch> {
    let n = graph.len();
    let mut vector_id_builder = UInt32Builder::with_capacity(n);
    let mut neighbors_builder = ListBuilder::with_capacity(UInt32Builder::new(), n);
    let mut distances_builder = ListBuilder::with_capacity(Float32Builder::new(), n);

    for id in 0..n as NodeId {
        vector_id_builder.append_value(id);
        neighbors_builder.append_value(graph.neighbors(id).iter().copied().map(Some));
        // Distances are recomputed from VectorStore at search time.
        distances_builder.append(true);
    }

    let metadata = serde_json::to_string(meta)
        .map_err(|e| Error::index(format!("Failed to encode DiskANN metadata: {e}")))?;
    let schema = graph_schema(HashMap::from([(
        DISKANN_METADATA_KEY.to_string(),
        metadata,
    )]));

    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(vector_id_builder.finish()),
            Arc::new(neighbors_builder.finish()),
            Arc::new(distances_builder.finish()),
        ],
    )?)
}

/// Fill the global-buffer coordinates on a disk metadata JSON string.
pub fn assign_disk_buffers(
    metadata_json: &str,
    sector_buffer_base: u32,
    num_sectors: u32,
) -> Result<String> {
    let mut metadata: VamanaMetadata = serde_json::from_str(metadata_json).map_err(|e| {
        Error::index(format!(
            "Failed to decode DiskANN metadata before buffer assign: {e}"
        ))
    })?;
    metadata.sector_buffer_base = Some(sector_buffer_base);
    metadata.num_sectors = Some(num_sectors);
    serde_json::to_string(&metadata)
        .map_err(|e| Error::index(format!("Failed to encode DiskANN metadata: {e}")))
}

/// Decode a batch written by [`encode_graph`] into an Arrow-backed graph.
pub fn decode_graph(batch: RecordBatch) -> Result<(LoadedVamanaGraph, VamanaMetadata)> {
    let metadata_json = batch
        .schema_ref()
        .metadata()
        .get(DISKANN_METADATA_KEY)
        .ok_or_else(|| Error::index(format!("{DISKANN_METADATA_KEY} not found")))?;
    let metadata: VamanaMetadata = serde_json::from_str(metadata_json).map_err(|e| {
        Error::index(format!(
            "Failed to decode DiskANN metadata: {e}, json: {metadata_json}"
        ))
    })?;

    let n = batch.num_rows();
    let ids = batch
        .column_by_name(VECTOR_ID_COL)
        .ok_or_else(|| Error::index(format!("{VECTOR_ID_COL} not found")))?
        .as_primitive_opt::<UInt32Type>()
        .ok_or_else(|| Error::index(format!("{VECTOR_ID_COL} must be UInt32")))?;
    if let Some((row, id)) = ids
        .values()
        .iter()
        .enumerate()
        .find(|&(row, id)| *id != row as u32)
    {
        return Err(Error::index(format!(
            "DiskANN __vector_id must equal the row index, but \
             row {row} has __vector_id {id}; the on-disk batch is \
             malformed or was written by an incompatible version"
        )));
    }

    if metadata.entry_point as usize >= n && n > 0 {
        return Err(Error::index(format!(
            "DiskANN entry_point {} is out of range for a graph with {n} \
             nodes; the on-disk batch is malformed or was written by an \
             incompatible version",
            metadata.entry_point
        )));
    }

    let neighbors = batch
        .column_by_name(NEIGHBORS_COL)
        .ok_or_else(|| Error::index(format!("{NEIGHBORS_COL} not found")))?
        .as_list_opt::<i32>()
        .ok_or_else(|| Error::index(format!("{NEIGHBORS_COL} must be List<UInt32>")))?
        .clone();

    Ok((LoadedVamanaGraph::new(batch, neighbors), metadata))
}

#[cfg(test)]
mod tests {
    use roaring::RoaringBitmap;

    use super::{VamanaMetadata, decode_graph, encode_graph};
    use crate::vector::diskann::builder::Vamana;
    use crate::vector::diskann::graph::VamanaGraphBuilder;
    use crate::vector::diskann::params::{DiskannBuildParams, DiskannStorageType};
    use crate::vector::graph::BorrowingGraph;
    use crate::vector::v3::subindex::IvfSubIndex;

    fn sample_graph() -> (VamanaGraphBuilder, VamanaMetadata) {
        let mut graph = VamanaGraphBuilder::with_capacity(4);
        graph.set_neighbors(0, vec![1, 2]);
        graph.set_neighbors(1, vec![0, 3]);
        graph.set_neighbors(2, vec![0]);
        graph.set_neighbors(3, vec![1, 2]);
        graph.entry_point = 1;
        let meta = VamanaMetadata {
            entry_point: 1,
            params: DiskannBuildParams::default(),
            node_len: None,
            nodes_per_sector: None,
            code_len: None,
            max_degree_slots: None,
            sector_buffer_base: None,
            num_sectors: None,
            num_nodes: 4,
            deleted: RoaringBitmap::new(),
        };
        (graph, meta)
    }

    #[test]
    fn encode_decode_preserves_neighbors_and_metadata() {
        let (graph, meta) = sample_graph();
        let batch = encode_graph(&graph, &meta).unwrap();
        assert_eq!(batch.num_rows(), 4);
        assert_eq!(batch.schema().fields(), Vamana::schema().fields());
        assert!(
            batch
                .schema_ref()
                .metadata()
                .contains_key(crate::vector::diskann::DISKANN_METADATA_KEY)
        );

        let (loaded, loaded_meta) = decode_graph(batch).unwrap();
        assert_eq!(loaded_meta.entry_point, 1);
        assert_eq!(loaded_meta.num_nodes, 4);
        assert!(loaded_meta.node_len.is_none());
        assert!(loaded_meta.deleted.is_empty());
        assert_eq!(loaded_meta.params.r, meta.params.r);
        assert_eq!(BorrowingGraph::len(&loaded), 4);
        assert_eq!(BorrowingGraph::neighbors(&loaded, 0), &[1, 2]);
        assert_eq!(BorrowingGraph::neighbors(&loaded, 1), &[0, 3]);
        assert_eq!(BorrowingGraph::neighbors(&loaded, 2), &[0]);
        assert_eq!(BorrowingGraph::neighbors(&loaded, 3), &[1, 2]);
    }

    #[test]
    fn encode_decode_round_trips_deleted_bitmap() {
        let (graph, mut meta) = sample_graph();
        meta.deleted.insert(1);
        meta.deleted.insert(3);
        let batch = encode_graph(&graph, &meta).unwrap();
        let json = batch
            .schema_ref()
            .metadata()
            .get(crate::vector::diskann::DISKANN_METADATA_KEY)
            .unwrap();
        assert!(
            !json.contains("\"deleted\":\"\""),
            "non-empty deleted bitmap must not serialize as empty string: {json}"
        );

        let (_loaded, loaded_meta) = decode_graph(batch).unwrap();
        assert!(loaded_meta.deleted.contains(1));
        assert!(loaded_meta.deleted.contains(3));
        assert!(!loaded_meta.deleted.contains(0));
        assert_eq!(loaded_meta.deleted.len(), 2);
    }

    #[test]
    fn deleted_serde_empty_is_empty_string_or_array() {
        let meta = VamanaMetadata {
            entry_point: 0,
            params: DiskannBuildParams::default(),
            node_len: None,
            nodes_per_sector: None,
            code_len: None,
            max_degree_slots: None,
            sector_buffer_base: None,
            num_sectors: None,
            num_nodes: 0,
            deleted: RoaringBitmap::new(),
        };
        let json = serde_json::to_string(&meta).unwrap();
        assert!(
            json.contains("\"deleted\":\"\""),
            "empty deleted should serialize as empty string, got {json}"
        );

        let from_empty: VamanaMetadata = serde_json::from_str(&json).unwrap();
        assert!(from_empty.deleted.is_empty());

        let from_brackets: VamanaMetadata =
            serde_json::from_str(&json.replace("\"deleted\":\"\"", "\"deleted\":\"[]\"")).unwrap();
        assert!(from_brackets.deleted.is_empty());
    }

    #[test]
    fn decode_disk_storage_keeps_metadata() {
        let (graph, mut meta) = sample_graph();
        meta.params = meta.params.with_storage(DiskannStorageType::Disk);
        meta.node_len = Some(156);
        meta.nodes_per_sector = Some(26);
        meta.sector_buffer_base = Some(3);
        meta.num_sectors = Some(1);
        let batch = encode_graph(&graph, &meta).unwrap();
        let (_, loaded) = decode_graph(batch).unwrap();
        assert_eq!(loaded.params.storage, DiskannStorageType::Disk);
        assert_eq!(loaded.sector_buffer_base, Some(3));
        assert_eq!(loaded.num_sectors, Some(1));
    }

    #[test]
    fn decode_requires_metadata() {
        use lance_core::Error;

        let (graph, meta) = sample_graph();
        let batch = encode_graph(&graph, &meta).unwrap();
        let schema = batch
            .schema()
            .as_ref()
            .clone()
            .with_metadata(Default::default());
        let stripped = arrow_array::RecordBatch::try_new(
            std::sync::Arc::new(schema),
            batch.columns().to_vec(),
        )
        .unwrap();
        let err = decode_graph(stripped).unwrap_err();
        assert!(matches!(err, Error::Index { .. }));
        assert!(
            err.to_string().contains("lance:diskann"),
            "error should mention metadata key, got {err}"
        );
    }
}
