//! A configuration's embedded decision graph and the two walks over it.
//!
//! Every node decides one board cell. Its zero-branch count is the number of admitted
//! boards that leave the cell empty, so an ID is the sum of the counts skipped by taking
//! one-branches. `rank` turns board cells into that sum; `select` inverts it.

use crate::Error;
use crate::table_format::{
    MediumNode, PREFIX_BITS, PREFIX_ENTRIES, PrefixJump, SmallNode, WideNode,
};
use tetris_macros::inline_conditioned;

/// Reads packed fields using the traversal's index and count types.
pub(crate) trait Decision: Copy {
    /// Returns the zero-branch child index.
    fn zero(self) -> u32;

    /// Returns the one-branch child index.
    fn one(self) -> u32;

    /// Returns the zero-branch completion count.
    fn weight(self) -> u64;
}

macro_rules! impl_decision {
    ($($ty:ty),+) => {
        $(impl Decision for $ty {
            /// Returns the zero-branch child index.
            #[inline_conditioned(always)]
            fn zero(self) -> u32 {
                u32::from(self.zero)
            }

            /// Returns the one-branch child index.
            #[inline_conditioned(always)]
            fn one(self) -> u32 {
                u32::from(self.one)
            }

            /// Returns the zero-branch completion count.
            #[inline_conditioned(always)]
            fn weight(self) -> u64 {
                u64::from(self.weight)
            }
        })+
    };
}

impl_decision!(SmallNode, MediumNode, WideNode);

/// Borrows the losslessly packed records selected during construction.
#[derive(Clone, Copy)]
pub(crate) enum Nodes {
    Small(&'static [SmallNode]),
    Medium(&'static [MediumNode]),
    Wide(&'static [WideNode]),
}

/// Compiled decision records, completion counts and optional traversal tables.
///
/// Fields are private because their layout depends on the carrier. Use
/// [`BoardCodec`] for encoding, decoding, counts, and storage statistics.
pub struct Tables {
    pub(crate) holes: usize,
    pub(crate) root: u32,
    pub(crate) count: u64,
    pub(crate) nodes: Nodes,
    pub(crate) levels: &'static [u16],
    pub(crate) prefix: &'static [PrefixJump],
}

/// Traverses completion counts to rank the supplied board bits.
#[inline_conditioned]
pub(crate) fn rank_nodes<T: Decision>(
    nodes: &[T],
    levels: &[u16],
    root: u32,
    total: u64,
    vars: usize,
    prefix: &[PrefixJump],
    mut bit: impl FnMut(usize) -> bool,
) -> Option<u64> {
    #[cfg(debug_assertions)]
    {
        debug_assert!(total > 0, "a graph carrier must contain the empty board");
        debug_assert!((root as usize) < nodes.len(), "root must be a stored node");
        debug_assert!(
            levels.is_empty() || levels.len() == nodes.len(),
            "node levels are inconsistent"
        );
    }

    let mut edge = root;
    let mut rank = 0;

    if levels.is_empty() {
        // A nontrivial occupancy modulus makes every live bit significant.
        let start = if prefix.is_empty() {
            0
        } else {
            debug_assert_eq!(prefix.len(), PREFIX_ENTRIES);
            debug_assert!(vars >= PREFIX_BITS, "prefix exceeds the board bit count");
            let mut index = 0;
            for level in 0..PREFIX_BITS {
                index = (index << 1) | usize::from(bit(level));
            }
            let jump = prefix[index];
            edge = jump.edge;
            rank = jump.rank;
            PREFIX_BITS
        };

        for level in start..vars {
            if edge == 0 {
                return None;
            }

            #[cfg(debug_assertions)]
            {
                debug_assert!(
                    edge > 1,
                    "significant variables must not skip to a terminal"
                );
            }

            let node = nodes[edge as usize];
            if bit(level) {
                rank += node.weight();
                edge = node.one();
            } else {
                edge = node.zero();
            }
        }

        #[cfg(debug_assertions)]
        {
            debug_assert!(edge != 1 || rank < total, "rank must fit the carrier");
        }

        return (edge == 1).then_some(rank);
    }

    let mut count = total;
    for level in 0..vars {
        if count == 0 {
            return None;
        }

        let node = nodes[edge as usize];
        let decision = edge > 1 && levels[edge as usize] as usize == level;
        let zero = if decision { node.weight() } else { count / 2 };

        #[cfg(debug_assertions)]
        {
            debug_assert!(zero <= count, "zero branch exceeds the remaining count");
            debug_assert!(
                decision || count.is_multiple_of(2),
                "free bits must split evenly"
            );
        }

        if bit(level) {
            rank += zero;
            count -= zero;
            if decision {
                edge = node.one();
            }
        } else {
            count = zero;
            if decision {
                edge = node.zero();
            }
        }
    }

    (edge == 1 && count == 1).then_some(rank)
}

/// Decodes a dense ID by emitting its board bits to the callback.
#[inline_conditioned]
pub(crate) fn select_nodes<T: Decision>(
    nodes: &[T],
    levels: &[u16],
    root: u32,
    total: u64,
    mut rank: u64,
    vars: usize,
    mut bit: impl FnMut(usize, bool),
) -> Result<(), Error> {
    if rank >= total {
        return Err(Error::InvalidId);
    }

    #[cfg(debug_assertions)]
    {
        debug_assert!((root as usize) < nodes.len(), "root must be a stored node");
        debug_assert!(
            levels.is_empty() || levels.len() == nodes.len(),
            "node levels are inconsistent"
        );
    }

    let mut edge = root;

    if levels.is_empty() {
        for level in 0..vars {
            #[cfg(debug_assertions)]
            {
                debug_assert!(
                    edge > 1,
                    "significant variables must not skip to a terminal"
                );
            }

            let node = nodes[edge as usize];
            let one = rank >= node.weight();
            if one {
                rank -= node.weight();
                edge = node.one();
            } else {
                edge = node.zero();
            }

            bit(level, one);
        }

        return if edge == 1 && rank == 0 {
            Ok(())
        } else {
            Err(Error::InvalidId)
        };
    }

    let mut count = total;
    for level in 0..vars {
        let node = nodes[edge as usize];
        let decision = edge > 1 && levels[edge as usize] as usize == level;
        let zero = if decision { node.weight() } else { count / 2 };

        #[cfg(debug_assertions)]
        {
            debug_assert!(zero <= count, "zero branch exceeds the remaining count");
            debug_assert!(
                decision || count.is_multiple_of(2),
                "free bits must split evenly"
            );
            debug_assert!(rank < count, "rank must fit the remaining suffix");
        }

        let one = rank >= zero;
        if one {
            rank -= zero;
            count -= zero;
            if decision {
                edge = node.one();
            }
        } else {
            count = zero;
            if decision {
                edge = node.zero();
            }
        }

        bit(level, one);
    }

    if edge == 1 && rank == 0 && count == 1 {
        Ok(())
    } else {
        Err(Error::InvalidId)
    }
}

impl Tables {
    /// Ranks board bits using the configured node representation.
    #[inline_conditioned]
    pub(crate) fn rank(&self, bit: impl FnMut(usize) -> bool, vars: usize) -> Option<u64> {
        match self.nodes {
            Nodes::Small(n) => rank_nodes(
                n,
                self.levels,
                self.root,
                self.count,
                vars,
                self.prefix,
                bit,
            ),
            Nodes::Medium(n) => rank_nodes(
                n,
                self.levels,
                self.root,
                self.count,
                vars,
                self.prefix,
                bit,
            ),
            Nodes::Wide(n) => rank_nodes(
                n,
                self.levels,
                self.root,
                self.count,
                vars,
                self.prefix,
                bit,
            ),
        }
    }

    /// Emits the board bits selected by a range-checked dense ID.
    #[inline_conditioned]
    pub(crate) fn select(
        &self,
        rank: u64,
        vars: usize,
        bit: impl FnMut(usize, bool),
    ) -> Result<(), Error> {
        match self.nodes {
            Nodes::Small(n) => select_nodes(n, self.levels, self.root, self.count, rank, vars, bit),
            Nodes::Medium(n) => {
                select_nodes(n, self.levels, self.root, self.count, rank, vars, bit)
            }
            Nodes::Wide(n) => select_nodes(n, self.levels, self.root, self.count, rank, vars, bit),
        }
    }
}
