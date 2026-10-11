// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Fixed-size DiskANN node records packed into 4KB sectors.
//!
//! A record is `[row_id: u64][code, padded to 8 bytes][degree: u32]
//! [neighbors: u32 × max_degree]`, with a tail pad so `node_len` is a multiple
//! of 8. Unused neighbor slots are zero. Nodes never cross a sector boundary;
//! the tail of a sector that cannot hold another node is zero.
//!
//! Search reads these bytes in place. The page allocation is 8-byte aligned,
//! and every record starts on an 8-byte boundary, so `row_id` and `degree`
//! are naturally aligned.

use std::mem::align_of;

use lance_core::{Error, Result};

use super::NodeId;

/// SSD page size used as the sector length.
pub const SECTOR_LEN: usize = 4096;

/// Round `n` up to a multiple of 8.
pub fn align8(n: usize) -> Result<usize> {
    let padded = n
        .checked_add(7)
        .ok_or_else(|| Error::invalid_input(format!("align8 overflow for length {n}")))?;
    Ok(padded & !7)
}

/// Byte offset of `degree` within a record.
pub fn degree_offset(code_len: usize) -> Result<usize> {
    Ok(std::mem::size_of::<u64>() + align8(code_len)?)
}

/// Byte length of one node record.
///
/// `code_len` is the opaque payload stored after `row_id` (RQ code and its
/// factors, or 0 when the caller scores nodes another way). The RQ region and
/// the whole record are padded so every field used by search is aligned.
pub fn node_len(max_degree: usize, code_len: usize) -> Result<usize> {
    if max_degree == 0 {
        return Err(Error::invalid_input(
            "max_degree must be at least 1".to_string(),
        ));
    }
    let graph = std::mem::size_of::<u32>()
        .checked_add(
            max_degree
                .checked_mul(std::mem::size_of::<u32>())
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "neighbor slot bytes overflow for max_degree {max_degree}"
                    ))
                })?,
        )
        .ok_or_else(|| {
            Error::invalid_input(format!("graph bytes overflow for max_degree {max_degree}"))
        })?;
    let len = degree_offset(code_len)?.checked_add(graph).ok_or_else(|| {
        Error::invalid_input(format!(
            "node_len overflow for max_degree {max_degree} code_len {code_len}"
        ))
    })?;
    let len = align8(len)?;
    if len > SECTOR_LEN {
        return Err(Error::invalid_input(format!(
            "node_len {len} exceeds sector length {SECTOR_LEN} \
             (max_degree {max_degree}, code_len {code_len})"
        )));
    }
    Ok(len)
}

/// How many whole nodes fit in one sector. At least 2, so a page always holds
/// more than one node.
pub fn nodes_per_sector(node_len: usize) -> Result<usize> {
    if node_len == 0 || node_len > SECTOR_LEN {
        return Err(Error::invalid_input(format!(
            "node_len {node_len} is outside 1..={SECTOR_LEN}"
        )));
    }
    let count = SECTOR_LEN / node_len;
    if count < 2 {
        return Err(Error::invalid_input(format!(
            "node_len {node_len} fits only {count} node per {SECTOR_LEN}-byte sector; \
             a sector must hold multiple nodes"
        )));
    }
    Ok(count)
}

/// Compact RQ payload size: sign bits, correction factors, and extra bits.
///
/// 1-bit stores `ceil(dim/8)` plus add/scale. Wider codes also store the
/// blocked ex-code row plus ex_add/ex_scale. The byte order matches
/// [`crate::vector::bq::storage::rq_disk_record_len`].
pub fn rq_record_len(dim: usize, num_bits: u8) -> Result<usize> {
    crate::vector::bq::storage::rq_disk_record_len(dim, num_bits)
}

/// Encode one node into `record`, which must be exactly [`node_len`] bytes.
pub fn encode_node(
    max_degree: usize,
    neighbors: &[NodeId],
    row_id: u64,
    code: &[u8],
    record: &mut [u8],
) -> Result<()> {
    let expected = node_len(max_degree, code.len())?;
    if record.len() != expected {
        return Err(Error::invalid_input(format!(
            "record len {} != node_len {expected}",
            record.len()
        )));
    }
    if neighbors.len() > max_degree {
        return Err(Error::invalid_input(format!(
            "neighbor count {} exceeds max_degree {max_degree}",
            neighbors.len()
        )));
    }
    record.fill(0);
    record[..8].copy_from_slice(&row_id.to_le_bytes());
    let code_at = std::mem::size_of::<u64>();
    record[code_at..code_at + code.len()].copy_from_slice(code);
    let degree_at = degree_offset(code.len())?;
    record[degree_at..degree_at + 4].copy_from_slice(&(neighbors.len() as u32).to_le_bytes());
    for (slot, id) in neighbors.iter().enumerate() {
        let start = degree_at + 4 + slot * 4;
        record[start..start + 4].copy_from_slice(&id.to_le_bytes());
    }
    Ok(())
}

/// A node record borrowed from an aligned page.
///
/// `neighbors` and `code` point into `record`. The page must outlive the view.
#[derive(Debug, Clone, Copy)]
pub struct NodeRef<'a> {
    record: &'a [u8],
    degree: usize,
    code_len: usize,
    degree_offset: usize,
}

impl<'a> NodeRef<'a> {
    /// View one encoded record.
    pub fn parse(record: &'a [u8], max_degree: usize, code_len: usize) -> Result<Self> {
        let expected = node_len(max_degree, code_len)?;
        if record.len() != expected {
            return Err(Error::invalid_input(format!(
                "record len {} != node_len {expected}",
                record.len()
            )));
        }
        let degree_offset = degree_offset(code_len)?;
        let degree = u32::from_le_bytes(
            record[degree_offset..degree_offset + 4]
                .try_into()
                .expect("degree u32"),
        ) as usize;
        if degree > max_degree {
            return Err(Error::index(format!(
                "encoded degree {degree} exceeds max_degree {max_degree}"
            )));
        }
        Ok(Self {
            record,
            degree,
            code_len,
            degree_offset,
        })
    }

    /// View the node in `slot` of an 8-byte-aligned sector.
    pub fn in_sector(
        sector: &'a [u8],
        slot: usize,
        node_len: usize,
        max_degree: usize,
        code_len: usize,
    ) -> Result<Self> {
        let start = slot
            .checked_mul(node_len)
            .ok_or_else(|| Error::index(format!("slot {slot} node_len {node_len} overflows")))?;
        let end = start
            .checked_add(node_len)
            .ok_or_else(|| Error::index(format!("slot {slot} node_len {node_len} overflows")))?;
        if end > sector.len() {
            return Err(Error::index(format!(
                "slot {slot} node_len {node_len} exceeds sector len {}",
                sector.len()
            )));
        }
        Self::parse(&sector[start..end], max_degree, code_len)
    }

    /// Dataset row id stored at the start of the record.
    pub fn row_id(&self) -> u64 {
        u64::from_le_bytes(self.record[..8].try_into().expect("row id u64"))
    }

    /// RQ payload. Padding that rounds the code region up to 8 bytes is excluded.
    pub fn code(&self) -> &'a [u8] {
        &self.record[8..8 + self.code_len]
    }

    /// Live neighbor ids. Unused `max_degree` slots are not included.
    pub fn neighbors(&self) -> &'a [u32] {
        let start = self.degree_offset + 4;
        let end = start + self.degree * 4;
        u32_slice(&self.record[start..end])
    }
}

fn u32_slice(bytes: &[u8]) -> &[u32] {
    if bytes.is_empty() {
        return &[];
    }
    assert_eq!(
        bytes.len() % 4,
        0,
        "neighbor bytes are not a whole number of u32s"
    );
    assert_eq!(
        bytes.as_ptr().align_offset(align_of::<u32>()),
        0,
        "neighbor slots are not 4-byte aligned"
    );
    // The bytes are a packed `u32` array inside an 8-byte-aligned record.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u32>(), bytes.len() / 4) }
}

/// Decoded neighbor list (sentinels removed) and the opaque code bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedNode {
    pub neighbors: Vec<NodeId>,
    pub row_id: u64,
    pub code: Vec<u8>,
}

/// Copy a record written by [`encode_node`] into owned parts.
///
/// Search uses [`NodeRef`] instead. This exists so tests can compare values
/// without holding the page.
pub fn decode_node(max_degree: usize, code_len: usize, record: &[u8]) -> Result<DecodedNode> {
    let node = NodeRef::parse(record, max_degree, code_len)?;
    Ok(DecodedNode {
        neighbors: node.neighbors().to_vec(),
        row_id: node.row_id(),
        code: node.code().to_vec(),
    })
}

/// Sector index and in-sector slot of `node_id`.
pub fn sector_slot(node_id: NodeId, nodes_per_sector: usize) -> Result<(u32, usize)> {
    if nodes_per_sector == 0 {
        return Err(Error::invalid_input(
            "nodes_per_sector must be at least 1".to_string(),
        ));
    }
    let id = node_id as usize;
    Ok(((id / nodes_per_sector) as u32, id % nodes_per_sector))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sift_one_bit_slot32_record_is_8_aligned_and_fits_24_nodes() {
        let code = rq_record_len(128, 1).unwrap();
        assert_eq!(code, 24);
        let len = node_len(32, code).unwrap();
        assert_eq!(len % 8, 0);
        assert_eq!(len, 168);
        assert_eq!(nodes_per_sector(len).unwrap(), 24);
        assert_eq!(SECTOR_LEN - 24 * len, 64);
    }

    #[test]
    fn encode_view_reads_row_id_code_and_live_neighbors_without_copying_the_page() {
        let code = [7u8, 8, 9];
        let neighbors = [1u32, 4, 9];
        let len = node_len(4, code.len()).unwrap();
        assert_eq!(len % 8, 0);
        let mut record = vec![0u8; len];
        encode_node(4, &neighbors, 99, &code, &mut record).unwrap();
        let node = NodeRef::parse(&record, 4, code.len()).unwrap();
        assert_eq!(node.row_id(), 99);
        assert_eq!(node.code(), code);
        assert_eq!(node.neighbors(), neighbors);
        let unused_at = degree_offset(code.len()).unwrap() + 4 + 3 * 4;
        let unused = u32::from_le_bytes(record[unused_at..unused_at + 4].try_into().unwrap());
        assert_eq!(unused, 0);
    }

    #[test]
    fn reject_degree_above_max_and_node_that_fills_a_sector_alone() {
        let len = node_len(2, 0).unwrap();
        let mut record = vec![0u8; len];
        let err = encode_node(2, &[1, 2, 3], 0, &[], &mut record).unwrap_err();
        assert!(err.to_string().contains("max_degree"), "{err}");

        let huge = node_len(1000, 100).unwrap_err();
        assert!(huge.to_string().contains("exceeds sector"), "{huge}");

        let almost = node_len(512, 0).unwrap();
        let alone = nodes_per_sector(almost).unwrap_err();
        assert!(alone.to_string().contains("multiple nodes"), "{alone}");
    }
}
