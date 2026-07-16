//! KV caching and PagedAttention memory management (Chapter 5 of `note.md`).
//!
//! Two things live here:
//!   1. `KvCache` — a per-layer contiguous store of key/value vectors that
//!      grows one token at a time during decode. This is what the attention
//!      layer actually reads from, and it's what turns O(n^2) naive decode into
//!      O(n) per step.
//!   2. The PagedAttention block machinery (`BlockId`, `BlockTable`,
//!      `PageAllocator`) — the OS-style fixed-size-block allocator that vLLM
//!      uses to eliminate KV-cache fragmentation. Implemented and tested as a
//!      standalone allocator; the single-request demo path uses `KvCache`.

use std::collections::VecDeque;

/// Per-layer KV cache. Keys and values are stored as flat `[tokens, kv_dim]`
/// buffers where `kv_dim = num_kv_heads * head_dim`, appended in position order.
#[derive(Clone)]
pub struct KvCache {
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// `k[t * kv_dim .. (t+1) * kv_dim]` is the key vector for token `t`.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
    capacity: usize,
}

impl KvCache {
    pub fn new(num_kv_heads: usize, head_dim: usize, capacity: usize) -> Self {
        let kv_dim = num_kv_heads * head_dim;
        Self {
            num_kv_heads,
            head_dim,
            k: Vec::with_capacity(capacity * kv_dim),
            v: Vec::with_capacity(capacity * kv_dim),
            len: 0,
            capacity,
        }
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    /// Append one token's key and value vectors (each `kv_dim` long).
    pub fn append(&mut self, k_new: &[f32], v_new: &[f32]) {
        assert_eq!(k_new.len(), self.kv_dim());
        assert_eq!(v_new.len(), self.kv_dim());
        assert!(self.len < self.capacity, "KV cache overflow (cap {})", self.capacity);
        self.k.extend_from_slice(k_new);
        self.v.extend_from_slice(v_new);
        self.len += 1;
    }

    /// Key vector for `kv_head` at token position `t`.
    #[inline]
    pub fn key(&self, t: usize, kv_head: usize) -> &[f32] {
        let base = t * self.kv_dim() + kv_head * self.head_dim;
        &self.k[base..base + self.head_dim]
    }

    /// Value vector for `kv_head` at token position `t`.
    #[inline]
    pub fn value(&self, t: usize, kv_head: usize) -> &[f32] {
        let base = t * self.kv_dim() + kv_head * self.head_dim;
        &self.v[base..base + self.head_dim]
    }

    /// Reset for reuse (called when a request completes).
    pub fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
        self.len = 0;
    }
}

// ---------------------------------------------------------------------------
// PagedAttention block allocator (Chapter 5).
// ---------------------------------------------------------------------------

/// Physical block identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockId(pub usize);

/// Maps a sequence's logical block indices to physical blocks.
#[derive(Debug, Default, Clone)]
pub struct BlockTable {
    pub blocks: Vec<BlockId>,
}

impl BlockTable {
    pub fn new() -> Self {
        Self { blocks: Vec::new() }
    }
    pub fn add_block(&mut self, id: BlockId) {
        self.blocks.push(id);
    }
    pub fn get_physical_block(&self, logical_idx: usize) -> Option<BlockId> {
        self.blocks.get(logical_idx).copied()
    }
    pub fn len(&self) -> usize {
        self.blocks.len()
    }
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

/// Manages a free pool of fixed-size KV blocks. Fragmentation is bounded to at
/// most one partially-filled block per sequence.
pub struct PageAllocator {
    total_pages: usize,
    used_pages: usize,
    free_queue: VecDeque<BlockId>,
}

impl PageAllocator {
    pub fn new(total_pages: usize) -> Self {
        let free_queue = (0..total_pages).map(BlockId).collect();
        Self { total_pages, used_pages: 0, free_queue }
    }

    /// Allocate one block, or `None` if the pool is exhausted.
    pub fn allocate(&mut self) -> Option<BlockId> {
        self.free_queue.pop_front().map(|id| {
            self.used_pages += 1;
            id
        })
    }

    /// Allocate enough blocks for `num_tokens` given `block_size`, returning a
    /// populated `BlockTable`, or `None` if there is not enough room.
    pub fn allocate_for(&mut self, num_tokens: usize, block_size: usize) -> Option<BlockTable> {
        let needed = num_tokens.div_ceil(block_size).max(1);
        if needed > self.available() {
            return None;
        }
        let mut table = BlockTable::new();
        for _ in 0..needed {
            table.add_block(self.allocate()?);
        }
        Some(table)
    }

    /// Return a block to the free pool.
    pub fn free(&mut self, id: BlockId) {
        self.free_queue.push_back(id);
        self.used_pages -= 1;
    }

    /// Free every block held by a sequence.
    pub fn free_table(&mut self, table: &BlockTable) {
        for &id in &table.blocks {
            self.free(id);
        }
    }

    pub fn available(&self) -> usize {
        self.total_pages - self.used_pages
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_append_and_read() {
        let mut c = KvCache::new(2, 3, 8); // kv_dim = 6
        c.append(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
        assert_eq!(c.len, 1);
        assert_eq!(c.key(0, 0), &[1.0, 2.0, 3.0]);
        assert_eq!(c.key(0, 1), &[4.0, 5.0, 6.0]);
        assert_eq!(c.value(0, 1), &[40.0, 50.0, 60.0]);
    }

    #[test]
    fn allocator_no_double_assignment() {
        // Allocate 100 blocks across 5 sequences of 20 each; none may overlap.
        let mut alloc = PageAllocator::new(100);
        let mut tables = Vec::new();
        for _ in 0..5 {
            tables.push(alloc.allocate_for(20 * 16, 16).unwrap()); // 20 blocks each
        }
        assert_eq!(alloc.available(), 0);
        let mut seen = std::collections::HashSet::new();
        for t in &tables {
            for b in &t.blocks {
                assert!(seen.insert(*b), "block {:?} assigned twice", b);
            }
        }
        assert_eq!(seen.len(), 100);
    }

    #[test]
    fn freed_blocks_are_reusable() {
        let mut alloc = PageAllocator::new(10);
        let t = alloc.allocate_for(10 * 16, 16).unwrap(); // 10 blocks
        assert_eq!(alloc.available(), 0);
        assert!(alloc.allocate().is_none());
        alloc.free_table(&t);
        assert_eq!(alloc.available(), 10);
        assert!(alloc.allocate().is_some());
    }
}
