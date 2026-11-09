// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Place graph nodes into sector-sized pages, then renumber ids in that order.
//!
//! Node `new_id` occupies sector `new_id / G`, slot `new_id % G`. The mapping
//! `new_to_old` is what the caller uses to permute codes and row ids so index
//! `new_id` still refers to the original record.

use std::collections::{HashSet, VecDeque};

use lance_core::{Error, Result};

use super::NodeId;

/// Permutation produced by [`page_fill`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageFill {
    /// `new_to_old[new_id] = old_id`.
    pub new_to_old: Vec<NodeId>,
    /// `old_to_new[old_id] = new_id`.
    pub old_to_new: Vec<NodeId>,
    /// Entry point expressed in the new id space.
    pub entry_point: NodeId,
}

/// Keep node ids unchanged. Sector `i` holds ids `i * page_len ..`.
pub fn identity_order(n: usize, entry: NodeId) -> Result<PageFill> {
    if n == 0 {
        return Ok(PageFill {
            new_to_old: Vec::new(),
            old_to_new: Vec::new(),
            entry_point: 0,
        });
    }
    if entry as usize >= n {
        return Err(Error::invalid_input(format!(
            "entry_point {entry} is out of range for {n} nodes"
        )));
    }
    let ids: Vec<NodeId> = (0..n as NodeId).collect();
    Ok(PageFill {
        new_to_old: ids.clone(),
        old_to_new: ids,
        entry_point: entry,
    })
}

/// Fill pages of `page_len` nodes starting at `entry`.
///
/// Each page grows by the unassigned out-neighbor with the most edges into
/// the page (ties break toward the smaller old id). When that frontier is
/// empty, the next page starts at the next unassigned node in a BFS from
/// `entry`.
pub fn page_fill(neighbors: &[Vec<NodeId>], entry: NodeId, page_len: usize) -> Result<PageFill> {
    let n = neighbors.len();
    if page_len == 0 {
        return Err(Error::invalid_input(
            "page_len must be at least 1".to_string(),
        ));
    }
    if n == 0 {
        return Ok(PageFill {
            new_to_old: Vec::new(),
            old_to_new: Vec::new(),
            entry_point: 0,
        });
    }
    if entry as usize >= n {
        return Err(Error::invalid_input(format!(
            "entry_point {entry} is out of range for {n} nodes"
        )));
    }

    let bfs = bfs_order(neighbors, entry);
    let mut assigned = vec![false; n];
    let mut new_to_old = Vec::with_capacity(n);
    let mut bfs_cursor = 0usize;

    while new_to_old.len() < n {
        let seed = next_seed(&bfs, &mut bfs_cursor, &assigned).ok_or_else(|| {
            Error::internal(format!(
                "page fill ran out of seeds with {} nodes left",
                n - new_to_old.len()
            ))
        })?;
        assigned[seed as usize] = true;
        let page_start = new_to_old.len();
        new_to_old.push(seed);

        while new_to_old.len() < n && new_to_old.len() - page_start < page_len {
            let Some(next) = best_frontier(neighbors, &new_to_old[page_start..], &assigned) else {
                break;
            };
            assigned[next as usize] = true;
            new_to_old.push(next);
        }
    }

    let mut old_to_new = vec![0u32; n];
    for (new_id, &old_id) in new_to_old.iter().enumerate() {
        old_to_new[old_id as usize] = new_id as NodeId;
    }
    let entry_point = old_to_new[entry as usize];
    Ok(PageFill {
        new_to_old,
        old_to_new,
        entry_point,
    })
}

/// Rewrite neighbor lists from old ids to new ids, in new-id order.
pub fn remap_neighbors(neighbors: &[Vec<NodeId>], fill: &PageFill) -> Result<Vec<Vec<NodeId>>> {
    if neighbors.len() != fill.old_to_new.len() {
        return Err(Error::invalid_input(format!(
            "neighbor lists {} != permutation {}",
            neighbors.len(),
            fill.old_to_new.len()
        )));
    }
    let mut out = Vec::with_capacity(neighbors.len());
    for &old_id in &fill.new_to_old {
        let mut mapped = Vec::with_capacity(neighbors[old_id as usize].len());
        for &nbr in &neighbors[old_id as usize] {
            let new_nbr = fill.old_to_new.get(nbr as usize).copied().ok_or_else(|| {
                Error::invalid_input(format!(
                    "neighbor {nbr} of node {old_id} is outside 0..{}",
                    fill.old_to_new.len()
                ))
            })?;
            mapped.push(new_nbr);
        }
        out.push(mapped);
    }
    Ok(out)
}

/// Reorder `items` so index `new_id` holds the old record `new_to_old[new_id]`.
pub fn permute_by_new_id<T: Clone>(items: &[T], new_to_old: &[NodeId]) -> Result<Vec<T>> {
    if items.len() != new_to_old.len() {
        return Err(Error::invalid_input(format!(
            "permute len {} != new_to_old {}",
            items.len(),
            new_to_old.len()
        )));
    }
    let mut out = Vec::with_capacity(items.len());
    for &old_id in new_to_old {
        let item = items.get(old_id as usize).ok_or_else(|| {
            Error::invalid_input(format!("old id {old_id} is outside 0..{}", items.len()))
        })?;
        out.push(item.clone());
    }
    Ok(out)
}

fn bfs_order(neighbors: &[Vec<NodeId>], entry: NodeId) -> Vec<NodeId> {
    let n = neighbors.len();
    let mut seen = vec![false; n];
    let mut queue = VecDeque::new();
    let mut order = Vec::with_capacity(n);
    queue.push_back(entry);
    seen[entry as usize] = true;
    while let Some(id) = queue.pop_front() {
        order.push(id);
        let mut nbrs = neighbors[id as usize].clone();
        nbrs.sort_unstable();
        for nbr in nbrs {
            if nbr as usize >= n || seen[nbr as usize] {
                continue;
            }
            seen[nbr as usize] = true;
            queue.push_back(nbr);
        }
    }
    for (id, &is_seen) in seen.iter().enumerate() {
        if !is_seen {
            order.push(id as NodeId);
        }
    }
    order
}

fn next_seed(bfs: &[NodeId], cursor: &mut usize, assigned: &[bool]) -> Option<NodeId> {
    while *cursor < bfs.len() {
        let id = bfs[*cursor];
        *cursor += 1;
        if !assigned[id as usize] {
            return Some(id);
        }
    }
    None
}

fn best_frontier(neighbors: &[Vec<NodeId>], page: &[NodeId], assigned: &[bool]) -> Option<NodeId> {
    let on_page: HashSet<NodeId> = page.iter().copied().collect();
    let mut best: Option<(usize, NodeId)> = None;
    let mut seen = HashSet::new();
    for &node in page {
        for &nbr in &neighbors[node as usize] {
            if nbr as usize >= assigned.len() || assigned[nbr as usize] || !seen.insert(nbr) {
                continue;
            }
            let links = link_count(neighbors, nbr, &on_page);
            let replace = match best {
                None => true,
                Some((best_links, best_id)) => {
                    links > best_links || (links == best_links && nbr < best_id)
                }
            };
            if replace {
                best = Some((links, nbr));
            }
        }
    }
    best.map(|(_, id)| id)
}

fn link_count(neighbors: &[Vec<NodeId>], candidate: NodeId, on_page: &HashSet<NodeId>) -> usize {
    let inbound = on_page
        .iter()
        .filter(|node| neighbors[**node as usize].contains(&candidate))
        .count();
    let outbound = neighbors[candidate as usize]
        .iter()
        .filter(|nbr| on_page.contains(nbr))
        .count();
    inbound + outbound
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_order_keeps_row_identity() {
        let neighbors = vec![vec![1], vec![0, 2], vec![1]];
        let row_ids = [100u64, 101, 102];
        let mut old_to_new = vec![0u32; 3];
        let new_to_old = vec![1u32, 2, 0];
        for (new_id, &old_id) in new_to_old.iter().enumerate() {
            old_to_new[old_id as usize] = new_id as u32;
        }
        let fill = PageFill {
            new_to_old,
            old_to_new,
            entry_point: 0,
        };
        let mapped = remap_neighbors(&neighbors, &fill).unwrap();
        assert_eq!(mapped, vec![vec![2, 1], vec![0], vec![0]]);
        let rows = permute_by_new_id(&row_ids, &fill.new_to_old).unwrap();
        assert_eq!(rows, vec![101, 102, 100]);
        assert_eq!(fill.old_to_new[1], 0);
    }

    #[test]
    fn identity_order_keeps_ids() {
        let fill = identity_order(4, 2).unwrap();
        assert_eq!(fill.new_to_old, vec![0, 1, 2, 3]);
        assert_eq!(fill.old_to_new, vec![0, 1, 2, 3]);
        assert_eq!(fill.entry_point, 2);
    }

    #[test]
    fn page_fill_visits_each_node_once_and_remaps_entry() {
        let neighbors = vec![vec![1], vec![0, 2], vec![1]];
        let fill = page_fill(&neighbors, 1, 2).unwrap();
        let mut seen = fill.new_to_old.clone();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2]);
        assert_eq!(fill.new_to_old[fill.entry_point as usize], 1);
        let mapped = remap_neighbors(&neighbors, &fill).unwrap();
        for list in &mapped {
            for &id in list {
                assert!((id as usize) < mapped.len());
            }
        }
    }

    #[test]
    fn connected_neighbors_share_the_first_page() {
        let neighbors = vec![vec![1, 2], vec![0], vec![0], vec![]];
        let fill = page_fill(&neighbors, 0, 3).unwrap();
        let first_page: Vec<NodeId> = fill.new_to_old.iter().copied().take(3).collect();
        assert!(first_page.contains(&0));
        assert!(first_page.contains(&1));
        assert!(first_page.contains(&2));
    }
}
