//! Rule-derived, reduced decision diagram. All construction runs in const evaluation.
#![allow(
    long_running_const_eval,
    reason = "Decision-graph construction can exceed the const evaluator's progress threshold."
)]

use crate::board::{
    MediumNode, Nodes, PREFIX_BITS, PrefixJump, SmallNode, WideNode, occupancy_modulus,
};
use crate::{CompiledConfig, Dimensions, Tables, private};
use tetris_game::{Rotation, TetrisPiece};

/// Largest width whose canonical engine placement catalog fits in a byte.
pub(crate) const MAX_COLS: usize = 14;

/// Scratch entries covering every cell in the symbolic dimension range.
const MAX_VARS: usize = MAX_COLS * 31;

/// A construction node whose child edges may be complemented.
///
/// An edge stores the node index above its low complement bit. Edges 0 and 1
/// represent false and true; nonterminal children refer to earlier nodes.
#[derive(Clone, Copy)]
struct Raw {
    var: u16,
    zero: u32,
    one: u32,
}

impl Raw {
    const EMPTY: Self = Self {
        var: u16::MAX,
        zero: 0,
        one: 0,
    };
}

/// A counted node after complemented edges have been expanded into direct indices.
///
/// Indices 0 and 1 are the false and true terminals. `zero_count` includes any
/// free variables skipped between this decision and its zero-branch child.
#[derive(Clone, Copy)]
pub(crate) struct Node {
    pub zero: u32,
    pub one: u32,
    pub zero_count: u64,
    pub var: u16,
}

impl Node {
    const EMPTY: Self = Self {
        zero: 0,
        one: 0,
        zero_count: 0,
        var: u16::MAX,
    };
}

/// Estimates symbolic workspace size, clamped to the construction node budget.
///
/// This is scratch capacity, not the number of admitted boards. The builder
/// checks actual node usage; an estimate above the budget still permits a build.
pub const fn capacity(cols: usize, rows: usize, max_holes: usize) -> usize {
    // Validate geometry before estimating scratch storage.
    assert!(rows >= 2, "codec requires at least two rows");
    assert!(
        cols >= 1 && cols <= MAX_COLS && rows <= 31,
        "codec dimensions out of range"
    );

    // Budgets above the maximum possible hole count need no extra storage.
    let holes = if max_holes < cols * (rows - 1) {
        max_holes
    } else {
        cols * (rows - 1)
    };

    // Scale the estimate for wider boards and larger hole budgets.
    let width_scale = if cols > 6 { 1 << (cols - 6) } else { 1 };
    let hole_scale = if holes >= 4 {
        4
    } else if holes >= 3 {
        2
    } else {
        1
    };

    let estimate = (cols * rows * (holes + 1) * 32 * width_scale * hole_scale).next_power_of_two();
    let minimum = if cols > 4 && rows >= 3 { 32_768 } else { 8_192 };
    let capacity = if estimate < minimum {
        minimum
    } else {
        estimate
    };

    // An estimate above the budget does not establish that the actual diagram is too large.
    // Attempt construction within the budget; node insertion checks the actual capacity.
    if capacity > 1_048_576 {
        1_048_576
    } else {
        capacity
    }
}

/// Returns the size of the symbolic unique-node hash table.
pub const fn slots(cols: usize, rows: usize, max_holes: usize) -> usize {
    capacity(cols, rows, max_holes) * 2
}

/// Mixes a node key for indexing a power-of-two hash table.
#[allow(
    clippy::cast_possible_truncation,
    reason = "The shifted product fits in 32 bits; hash indexing permits truncation on narrower targets."
)]
const fn mix(x: u64) -> usize {
    // Use upper product bits to mix nearby keys without a multi-round finalizer.
    (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize
}

/// A suspended intersection with its zero-branch result and one-branch inputs.
#[derive(Clone, Copy)]
struct Frame {
    key: u64,
    /// Memo slot chosen before either branch is evaluated.
    slot: usize,
    var: u16,
    low: u32,
    high_a: u32,
    high_b: u32,
    returning_high: bool,
}

impl Frame {
    const EMPTY: Self = Self {
        key: 0,
        slot: 0,
        var: 0,
        low: 0,
        high_a: 0,
        high_b: 0,
        returning_high: false,
    };
}

/// Owns the scratch graph and caches used during symbolic construction.
struct Builder<const N: usize, const M: usize> {
    nodes: [Raw; N],
    len: usize,
    unique: [u32; M],

    // Memoized intersections require both a complete key and the current epoch.
    keys: [u64; M],
    values: [u32; M],
    stamps: [u32; M],
    epoch: u32,

    map: [u32; N],
    cols: usize,
    rows: usize,

    // Positive literal edges use zero as empty and stay valid until collection.
    literals: [u32; MAX_VARS],
    frames: [Frame; MAX_VARS + 1],
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "Bounded nodes fit u32 even with a complement bit; cell indices fit u16."
)]
impl<const N: usize, const M: usize> Builder<N, M> {
    /// Creates an empty symbolic builder for the requested dimensions.
    const fn new(cols: usize, rows: usize) -> Self {
        Self {
            nodes: [Raw::EMPTY; N],
            len: 1,
            unique: [0; M],
            keys: [0; M],
            values: [0; M],
            stamps: [0; M],
            epoch: 1,
            map: [0; N],
            cols,
            rows,
            literals: [0; MAX_VARS],
            frames: [Frame::EMPTY; MAX_VARS + 1],
        }
    }

    /// Interns a decision node, reducing identical branches.
    const fn node(&mut self, var: u16, zero: u32, one: u32) -> u32 {
        // Skip a decision when both cell values lead to the same result.
        if zero == one {
            return zero;
        }

        // Normalize the zero edge so a node and its complement share one record.
        let sign = zero & 1;
        let zero = zero ^ sign;
        let one = one ^ sign;

        // Reuse an identical node, probing past unrelated hash collisions.
        let mut at =
            mix(((zero as u64) << 32 | one as u64) ^ (var as u64).wrapping_mul(0x9e3779b97f4a7c15))
                & (M - 1);
        while self.unique[at] != 0 {
            let i = self.unique[at] as usize;
            let old = self.nodes[i];
            if old.var == var && old.zero == zero && old.one == one {
                return ((i as u32) * 2) ^ sign;
            }
            at = (at + 1) & (M - 1);
        }

        // Insert a new canonical record and restore the requested complement bit.
        assert!(self.len < N, "codec rule diagram exceeds node budget");

        let i = self.len;
        self.len += 1;
        self.nodes[i] = Raw { var, zero, one };
        self.unique[at] = i as u32;
        ((i as u32) * 2) ^ sign
    }

    /// Computes the intersection of two symbolic board languages.
    const fn and(&mut self, mut a: u32, mut b: u32) -> u32 {
        // Use explicit frames to evaluate intersections without recursive calls.
        let mut depth = 0;
        let mut returning = false;
        let mut result = 0;
        loop {
            // Resume the parent after finishing one of its branches.
            if returning {
                if depth == 0 {
                    return result;
                }

                let at = depth - 1;
                let frame = self.frames[at];

                // Save the zero result first, then combine both completed branches.
                if !frame.returning_high {
                    self.frames[at].low = result;
                    self.frames[at].returning_high = true;
                    a = frame.high_a;
                    b = frame.high_b;
                    returning = false;
                } else {
                    result = self.node(frame.var, frame.low, result);

                    // Collisions replace a hint; only a complete key match is a hit.
                    let at = frame.slot;
                    self.stamps[at] = self.epoch;
                    self.keys[at] = frame.key;
                    self.values[at] = result;

                    depth -= 1;
                }
                continue;
            }

            // Resolve terminal, identical, and complementary inputs immediately.
            if a == 0 || b == 0 {
                result = 0;
                returning = true;
                continue;
            }

            if a == 1 {
                result = b;
                returning = true;
                continue;
            }

            if b == 1 || a == b {
                result = a;
                returning = true;
                continue;
            }

            if a == b ^ 1 {
                result = 0;
                returning = true;
                continue;
            }

            // Canonicalize the input pair because intersection is commutative.
            if a > b {
                let t = a;
                a = b;
                b = t;
            }

            // Reuse a result only when both the full key and cache epoch match.
            let key = (a as u64) << 32 | b as u64;
            let at = mix(key) & (M - 1);
            if self.stamps[at] == self.epoch && self.keys[at] == key {
                result = self.values[at];
                returning = true;
                continue;
            }

            // Split both inputs at the earliest variable, preserving complement bits.
            let an = self.nodes[(a / 2) as usize];
            let bn = self.nodes[(b / 2) as usize];
            let var = if an.var < bn.var { an.var } else { bn.var };
            let (az, ao) = if an.var == var {
                (an.zero ^ (a & 1), an.one ^ (a & 1))
            } else {
                (a, a)
            };

            let (bz, bo) = if bn.var == var {
                (bn.zero ^ (b & 1), bn.one ^ (b & 1))
            } else {
                (b, b)
            };

            // Save the one-branch inputs and evaluate the zero branch first.
            assert!(depth < self.frames.len());
            self.frames[depth] = Frame {
                key,
                slot: at,
                var,
                low: 0,
                high_a: ao,
                high_b: bo,
                returning_high: false,
            };
            depth += 1;
            a = az;
            b = bz;
        }
    }

    /// Computes the union of two symbolic board languages.
    const fn or(&mut self, a: u32, b: u32) -> u32 {
        // De Morgan's law reuses intersection with complemented edges.
        self.and(a ^ 1, b ^ 1) ^ 1
    }

    /// Returns the Boolean variable for one board cell.
    const fn bit(&mut self, x: usize, y: usize) -> u32 {
        // Order cells by column, visiting each column from top to bottom.
        let var = x * self.rows + self.rows - 1 - y;
        let cached = self.literals[var];
        if cached != 0 {
            return cached;
        }

        // Intern a positive cell literal and cache it until the next collection.
        let edge = self.node(var as u16, 0, 1);
        self.literals[var] = edge;
        edge
    }

    /// Tests whether all cells are occupied (`all`) or at least one cell is occupied.
    const fn row(&mut self, y: usize, all: bool) -> u32 {
        // Start with the identity for intersection (all) or union (any).
        let mut f = if all { 1 } else { 0 };
        let mut x = 0;

        // Combine the occupancy predicates across this row.
        while x < self.cols {
            let b = self.bit(x, y);
            f = if all { self.and(f, b) } else { self.or(f, b) };
            x += 1;
        }

        f
    }

    /// Compacts nodes reachable from two roots and returns their relocated indices.
    const fn collect(&mut self, a: u32, b: u32) -> (u32, u32) {
        let old_len = self.len;

        // Bulk initialization avoids interpreting a separate write for every entry.
        self.map = [0; N];

        // Keep both roots, then mark their descendants in reverse construction order.
        if a >= 2 {
            self.map[(a / 2) as usize] = 1;
        }

        if b >= 2 {
            self.map[(b / 2) as usize] = 1;
        }

        let mut i = old_len;
        while i > 1 {
            i -= 1;
            if self.map[i] != 0 {
                let node = self.nodes[i];
                if node.zero >= 2 {
                    self.map[(node.zero / 2) as usize] = 1;
                }

                if node.one >= 2 {
                    self.map[(node.one / 2) as usize] = 1;
                }
            }
        }

        // Copy live nodes forward and relocate children before their parents.
        let mut len = 1;
        i = 1;
        while i < old_len {
            if self.map[i] != 0 {
                let n = self.nodes[i];
                self.map[i] = (len as u32) * 2;
                self.nodes[len] = Raw {
                    var: n.var,
                    zero: self.map[(n.zero / 2) as usize] ^ (n.zero & 1),
                    one: self.map[(n.one / 2) as usize] ^ (n.one & 1),
                };
                len += 1;
            }
            i += 1;
        }

        // Relocate the roots while preserving their complement bits.
        let a = self.map[(a / 2) as usize] ^ (a & 1);
        let b = self.map[(b / 2) as usize] ^ (b & 1);
        self.len = len;

        // Bulk initialization avoids interpreting a slot-by-slot clearing loop in const evaluation.
        self.unique = [0; M];

        // Rebuild the unique-node table using the compacted indices.
        i = 1;
        while i < len {
            let n = self.nodes[i];
            let mut at = mix(((n.zero as u64) << 32 | n.one as u64)
                ^ (n.var as u64).wrapping_mul(0x9e3779b97f4a7c15))
                & (M - 1);
            while self.unique[at] != 0 {
                at = (at + 1) & (M - 1);
            }

            self.unique[at] = i as u32;
            i += 1;
        }

        // Relocated edges invalidate both cached literals and memoized intersections.
        self.literals = [0; MAX_VARS];
        self.epoch += 1;
        (a, b)
    }

    /// Builds the structural board language for the given hole budget.
    const fn carrier(&mut self, holes: usize) -> u32 {
        // Track occupied-cell counts modulo the placement and row-clear constraint.
        let modulus = occupancy_modulus(self.cols);
        let mut residues = [0; 4];
        residues[0] = 1;
        let mut v = self.cols * self.rows;
        while v > 0 {
            v -= 1;
            let old = residues;
            let mut q = 0;
            while q < modulus {
                residues[q] = self.node(v as u16, old[q], old[(q + modulus - 1) % modulus]);
                q += 1;
            }
        }

        let mut f = residues[0];

        // Threshold q means at least q holes. Update backwards so each hole is counted once.
        let mut thresholds = [0u32; MAX_VARS + 1];
        thresholds[0] = 1;
        if holes < self.cols * (self.rows - 1) {
            let mut x = 0;
            while x < self.cols {
                let mut y = 0;
                while y + 1 < self.rows {
                    // An empty cell is a hole when its column has an occupied cell above.
                    let mut above = 0;
                    let mut z = y + 1;
                    while z < self.rows {
                        let bit = self.bit(x, z);
                        above = self.or(above, bit);
                        z += 1;
                    }

                    let bit = self.bit(x, y);
                    let hole = self.and(above, bit ^ 1);
                    let mut q = holes + 1;
                    while q > 0 {
                        let add = self.and(hole, thresholds[q - 1]);
                        thresholds[q] = self.or(thresholds[q], add);
                        q -= 1;
                    }
                    y += 1;
                }
                x += 1;
            }

            // Reject boards reaching the first forbidden hole threshold.
            f = self.and(f, thresholds[holes + 1] ^ 1);
        }

        // Solid columns have no internal empty rows, and a full row implies a full floor.
        let checked_rows = if holes == 0 { 1 } else { self.rows };
        let mut y = 0;
        while y < checked_rows {
            // Reject uncleared full rows and gaps between nonempty rows.
            let full = self.row(y, true);
            f = self.and(f, full ^ 1);
            if y > 0 {
                let nonempty = self.row(y, false);
                let below = self.row(y - 1, false);
                let implication = self.or(nonempty ^ 1, below);
                f = self.and(f, implication);
            }
            y += 1;
        }

        // At width three a full L/J row above the cap can clear while leaving
        // a new unsupported cell beside an existing unsupported top run.
        // At width four the only such full row is an I, which clears entirely.
        // Each unsupported top cell needs its own hole, so one hole cannot violate the limit.
        if self.cols >= 4 && holes > 1 {
            let mut unsupported = [0u32; 2];
            let mut long = 0;
            let mut a = 0;
            while a < self.cols {
                // Every unsupported cell consumes a distinct hole below the cap.
                let limit = if holes < self.cols - a {
                    a + holes
                } else {
                    self.cols
                };
                let mut end = a + 1;
                while end <= limit {
                    // Describe one maximal top run with no occupied cell directly below.
                    let mut term = 1;
                    let mut x = a;
                    let mut below = 0;
                    while x < end {
                        let top = self.bit(x, self.rows - 1);
                        term = self.and(term, top);
                        let b = self.bit(x, self.rows - 2);
                        below = self.or(below, b);
                        x += 1;
                    }

                    if a > 0 {
                        let b = self.bit(a - 1, self.rows - 1);
                        term = self.and(term, b ^ 1);
                    }

                    if end < self.cols {
                        let b = self.bit(end, self.rows - 1);
                        term = self.and(term, b ^ 1);
                    }
                    term = self.and(term, below ^ 1);

                    // Track runs that are too long or occur more than once.
                    if end - a > 3 {
                        long = self.or(long, term);
                    } else {
                        let two = self.and(unsupported[0], term);
                        unsupported[1] = self.or(unsupported[1], two);
                        unsupported[0] = self.or(unsupported[0], term);
                    }
                    end += 1;
                }
                a += 1;
            }

            // Exclude the unsupported-run patterns forbidden by capped play.
            f = self.and(f, long ^ 1);
            f = self.and(f, unsupported[1] ^ 1);
        }

        f
    }

    /// Builds the predicate for a legal zero-clear predecessor with this footprint.
    const fn removable(&mut self, cells: &[u32; MAX_COLS]) -> u32 {
        // Match the piece footprint and empty space above it in each used column.
        let mut term = 1;
        let mut support = 0;
        let mut floor = false;
        let mut occupied_rows = 0;
        let mut x = 0;
        while x < self.cols {
            let col = cells[x];
            occupied_rows |= col;
            if col != 0 {
                // A resting piece touches the floor or has support below a used column.
                let low = col.trailing_zeros() as usize;
                floor |= low == 0;
                if low > 0 {
                    let b = self.bit(x, low - 1);
                    support = self.or(support, b);
                }

                let mut y = low;
                while y < self.rows {
                    let bit = self.bit(x, y);
                    term = self.and(term, if col & (1 << y) != 0 { bit } else { bit ^ 1 });
                    y += 1;
                }
            }
            x += 1;
        }

        // Require support only when the footprint does not touch the floor.
        if !floor {
            term = self.and(term, support);
        }

        // With separated top runs a single tetromino cannot remove the entire top row.
        // Thus the predecessor also reaches the cap and every remaining row must be nonempty.
        let mut y = 0;
        while y < self.rows {
            if occupied_rows & (1 << y) != 0 {
                let mut other = 0;
                x = 0;
                while x < self.cols {
                    if cells[x] & (1 << y) == 0 {
                        let b = self.bit(x, y);
                        other = self.or(other, b);
                    }
                    x += 1;
                }
                term = self.and(term, other);
            }
            y += 1;
        }

        term
    }

    /// Matches one column against an exact playable-cell mask.
    const fn column_pattern(&mut self, x: usize, mask: u32) -> u32 {
        // Require every playable cell in this column to match the mask.
        let mut term = 1;
        let mut y = 0;
        while y < self.rows {
            let bit = self.bit(x, y);
            term = self.and(term, if mask & (1 << y) == 0 { bit ^ 1 } else { bit });
            y += 1;
        }

        term
    }

    /// Builds the isolated cap-column family with exactly one hole.
    ///
    /// Cap columns are nonadjacent. The hole lies above the floor in the top four rows; every
    /// other column is solid and reaches at most the hole row or exactly the cap.
    /// A zero-clear predecessor remains in this family, so it cannot originate
    /// from the empty board.
    const fn isolated_cap_family(&mut self) -> u32 {
        // State bits track cap adjacency, the unique hole, and another cap column.
        const PREVIOUS_CAP: usize = 1;
        const HOLE_USED: usize = 2;
        const OTHER_CAP_USED: usize = 4;

        // Union the family over eligible hole rows near the height cap.
        let mut excluded = 0;
        let mut y = if self.rows > 5 { self.rows - 4 } else { 1 };
        while y + 1 < self.rows {
            let mut states = [0; 8];
            states[0] = 1;
            let mut x = 0;
            while x < self.cols {
                // Build the allowed low, solid-cap, and one-hole column patterns.
                let mut low = 0;
                let mut height = 0;
                while height <= y {
                    let column = self.column_pattern(x, (1 << height) - 1);
                    low = self.or(low, column);
                    height += 1;
                }

                let cap = self.column_pattern(x, (1 << self.rows) - 1);
                let hole = self.column_pattern(x, ((1 << self.rows) - 1) ^ (1 << y));
                let mut next = [0; 8];

                // Extend each partial board while enforcing nonadjacent cap columns.
                let mut state = 0;
                while state < 8 {
                    if states[state] != 0 {
                        let lower = self.and(states[state], low);
                        next[state & !PREVIOUS_CAP] = self.or(next[state & !PREVIOUS_CAP], lower);
                        if state & PREVIOUS_CAP == 0 {
                            let solid = self.and(states[state], cap);
                            next[state | PREVIOUS_CAP | OTHER_CAP_USED] =
                                self.or(next[state | PREVIOUS_CAP | OTHER_CAP_USED], solid);
                            if state & HOLE_USED == 0 {
                                let distinguished = self.and(states[state], hole);
                                next[state | PREVIOUS_CAP | HOLE_USED] =
                                    self.or(next[state | PREVIOUS_CAP | HOLE_USED], distinguished);
                            }
                        }
                    }
                    state += 1;
                }
                states = next;
                x += 1;
            }

            // Keep completed boards with exactly one hole and at least two cap columns.
            let family = self.or(
                states[HOLE_USED | OTHER_CAP_USED],
                states[PREVIOUS_CAP | HOLE_USED | OTHER_CAP_USED],
            );
            excluded = self.or(excluded, family);
            y += 1;
        }

        excluded
    }

    /// Applies the shared structural, impossible-family and predecessor restrictions.
    const fn rules(&mut self, holes: usize) -> u32 {
        // Start with structural constraints and remove the isolated cap family.
        let mut carrier = self.carrier(holes);
        if self.cols > 4 && self.rows >= 4 && self.rows <= 28 && holes > 0 {
            carrier = self.collect(carrier, 0).0;
            let excluded = self.isolated_cap_family();
            carrier = self.and(carrier, excluded ^ 1);
            carrier = self.collect(carrier, 0).0;
        }

        // With at most one hole, a separated cap has a solid column whose top four
        // cells form a removable I. A nonempty predecessor follows from the other
        // cap columns or the isolated-family exclusion. At height four, the sole
        // exception has seven cells and a floor hole; even widths reject its parity.
        let simple_predecessor =
            self.rows >= 4 && holes <= 1 && (holes == 0 || self.rows > 4 || self.cols & 1 == 0);

        // Skip predecessor filtering outside its domain or when it is redundant.
        if self.cols <= 4 || self.rows > 28 || simple_predecessor {
            return self.collect(carrier, 0).0;
        }

        // Identify boards with at least two separated occupied runs at the cap.
        let mut prev = 0;
        let mut one = 0;
        let mut two = 0;
        let mut x = 0;
        while x < self.cols {
            let bit = self.bit(x, self.rows - 1);
            let start = self.and(bit, prev ^ 1);
            let add = self.and(one, start);
            two = self.or(two, add);
            one = self.or(one, start);
            prev = bit;
            x += 1;
        }

        // Treat those boards as candidates for exclusion until a predecessor is found.
        let mut bad = self.and(carrier, two);
        let roots = self.collect(carrier, bad);
        carrier = roots.0;
        bad = roots.1;
        let pieces = TetrisPiece::all();
        let mut pass = 0;
        let mut batch_len = 0;
        let mut covered = 0;

        // Vertical I first: it proves removability cheaply for many solid columns.
        while pass < 2 && bad != 0 {
            let mut p = 0;
            while p < pieces.len() && bad != 0 {
                let piece = pieces[p];
                let mut rotation = 0;
                while rotation < piece.num_rotations() && bad != 0 {
                    let rotation_value = Rotation::ALL[rotation as usize];
                    let (raw, width) = piece.shape_cols(rotation_value);
                    let width = width as usize;
                    let height = piece.height(rotation_value) as usize;
                    let vertical = width == 1 && height == 4;
                    if width <= self.cols && height <= self.rows && vertical == (pass == 0) {
                        // Normalize engine masks and check the geometry used by the rule.
                        let mut shift = 32;
                        let mut i = 0;
                        let mut cells = 0;
                        while i < width {
                            let trailing = raw[i].trailing_zeros();
                            if trailing < shift {
                                shift = trailing;
                            }
                            cells += raw[i].count_ones();
                            i += 1;
                        }

                        assert!(cells == 4, "codec needs four-cell tetrominoes");

                        let mut occupied = 0;
                        let mut col = 0;
                        while col < width {
                            occupied |= raw[col] >> shift;
                            col += 1;
                        }

                        assert!(
                            (u32::BITS - occupied.leading_zeros()) as usize == height,
                            "piece height must match engine masks"
                        );

                        let mut yy = 0;
                        while yy < height {
                            let mut row = 0u16;
                            i = 0;
                            while i < width {
                                row |= ((((raw[i] >> shift) >> yy) & 1) as u16) << i;
                                i += 1;
                            }

                            assert!(
                                (row & !(row << 1)).count_ones() == 1,
                                "codec needs contiguous piece rows"
                            );
                            yy += 1;
                        }

                        // Try every fitting translation as a removable last-piece footprint.
                        let mut dy = self.rows - height + 1;
                        while dy > 0 && bad != 0 {
                            dy -= 1;
                            let mut dx = 0;
                            while dx + width <= self.cols && bad != 0 {
                                let mut shape = [0; MAX_COLS];
                                i = 0;
                                while i < width {
                                    shape[dx + i] = (raw[i] >> shift) << dy;
                                    i += 1;
                                }

                                let possible = self.removable(&shape);
                                covered = self.or(covered, possible);
                                batch_len += 1;

                                // Intersect the large language once per batch of small predicates.
                                if batch_len == 16 || self.len >= N / 2 {
                                    bad = self.and(bad, covered ^ 1);
                                    covered = 0;
                                    let roots = self.collect(carrier, bad);
                                    carrier = roots.0;
                                    bad = roots.1;
                                    batch_len = 0;
                                }
                                dx += 1;
                            }
                        }
                    }
                    rotation += 1;
                }
                p += 1;
            }
            pass += 1;
        }

        // Apply the final batch and remove candidates with no matching predecessor.
        bad = self.and(bad, covered ^ 1);
        let roots = self.collect(carrier, bad);
        let result = self.and(roots.0, roots.1 ^ 1);
        self.collect(result, 0).0
    }
}

/// A counted diagram with reserved terminal slots and a live prefix of node storage.
///
/// Only `nodes[..len]` are used. Remaining entries are construction workspace;
/// runtime packing retains the live records and any required auxiliary tables.
pub struct Diagram<const N: usize> {
    pub nodes: [Node; N],
    pub len: usize,
    pub root: u32,
    pub count: u64,
}

/// Counts satisfying assignments, including skipped board variables.
#[allow(
    clippy::cast_possible_truncation,
    reason = "The shifted u128 count is checked against u64::MAX before narrowing."
)]
const fn assignments<const N: usize>(
    diagram: &Diagram<N>,
    totals: &[u64; N],
    edge: u32,
    level: usize,
    vars: usize,
) -> u64 {
    // The false terminal accepts no assignments, regardless of skipped variables.
    if edge == 0 {
        return 0;
    }

    // Each skipped variable doubles the stored suffix count.
    let (count, free) = if edge == 1 {
        (1, vars - level)
    } else {
        (
            totals[edge as usize],
            diagram.nodes[edge as usize].var as usize - level,
        )
    };

    assert!(free < 64, "codec count exceeds u64");

    // Check the expanded count before narrowing it to the public u64 range.
    let v = (count as u128) << free;
    assert!(v <= u64::MAX as u128, "codec count exceeds u64");
    v as u64
}

/// Constructs a reduced decision diagram and its completion counts at compile time.
#[allow(
    clippy::cast_possible_truncation,
    reason = "Workspace indices fit u32; every u128 completion total is checked against u64::MAX before narrowing."
)]
pub const fn build<const N: usize, const M: usize, const OUT: usize>(
    cols: usize,
    rows: usize,
    max_holes: usize,
) -> Diagram<OUT> {
    // Construct the symbolic rule predicate with a geometry-bounded hole budget.
    let holes = if max_holes < cols * (rows - 1) {
        max_holes
    } else {
        cols * (rows - 1)
    };
    let mut builder = Builder::<N, M>::new(cols, rows);
    let root = builder.rules(holes);

    // Reserve separate false and true terminals in the runtime diagram.
    let mut result = Diagram {
        nodes: [Node::EMPTY; OUT],
        len: 2,
        root: 0,
        count: 0,
    };

    // Mark reachable positive and complemented forms before expanding either.
    let mut seen = [0u8; N];
    if root >= 2 {
        seen[(root / 2) as usize] |= 1 << (root & 1);
    }

    let mut at = builder.len;
    while at > 1 {
        at -= 1;
        let node = builder.nodes[at];
        let mut sign = 0;
        while sign < 2 {
            if seen[at] & (1 << sign) != 0 {
                let zero = node.zero ^ sign;
                let one = node.one ^ sign;
                if zero >= 2 {
                    seen[(zero / 2) as usize] |= 1 << (zero & 1);
                }

                if one >= 2 {
                    seen[(one / 2) as usize] |= 1 << (one & 1);
                }
            }
            sign += 1;
        }
    }

    // Expand live edge forms into direct nodes and count their suffix assignments.
    let mut map = [0u32; OUT];
    map[1] = 1;
    let mut totals = [0u64; OUT];
    totals[1] = 1;
    let mut i = 1;
    while i < builder.len {
        let mut sign = 0;
        while sign < 2 {
            if seen[i] & (1 << sign) != 0 {
                let node = builder.nodes[i];
                let zero = map[(node.zero ^ sign) as usize];
                let one = map[(node.one ^ sign) as usize];
                let zero_count =
                    assignments(&result, &totals, zero, node.var as usize + 1, cols * rows);
                let one_count =
                    assignments(&result, &totals, one, node.var as usize + 1, cols * rows);
                let count = zero_count as u128 + one_count as u128;
                assert!(count <= u64::MAX as u128, "codec count exceeds u64");

                let at = result.len;
                assert!(at < OUT);
                result.len += 1;
                result.nodes[at] = Node {
                    zero,
                    one,
                    zero_count,
                    var: node.var,
                };
                totals[at] = count as u64;
                map[i * 2 + sign as usize] = at as u32;
            }
            sign += 1;
        }
        i += 1;
    }

    // Include any variables skipped before the root in the total board count.
    result.root = map[root as usize];
    result.count = assignments(&result, &totals, result.root, 0, cols * rows);
    assert!(result.count > 0);

    // Residue-constrained diagrams must visit every variable on accepting paths.
    if occupancy_modulus(cols) > 1 {
        assert!(result.root >= 2 && result.nodes[result.root as usize].var == 0);

        let mut at = 2;
        while at < result.len {
            let node = result.nodes[at];
            let children = [node.zero, node.one];
            let mut j = 0;
            while j < 2 {
                let child = children[j];
                if child == 1 {
                    assert!(node.var as usize + 1 == cols * rows);
                } else if child > 1 {
                    assert!(result.nodes[child as usize].var == node.var + 1);
                }
                j += 1;
            }
            at += 1;
        }
    }

    result
}

/// Shares one uncompressed diagram across the count and storage projections.
pub struct Configuration<const C: usize, const R: usize, const H: usize>;

impl<const C: usize, const R: usize, const H: usize> Configuration<C, R, H>
where
    [(); capacity(C, R, H)]:,
    [(); slots(C, R, H)]:,
    [(); capacity(C, R, H) * 2]:,
{
    /// The rule-derived diagram before runtime records are packed.
    pub const GRAPH: Diagram<{ capacity(C, R, H) * 2 }> =
        build::<{ capacity(C, R, H) }, { slots(C, R, H) }, { capacity(C, R, H) * 2 }>(C, R, H);
}

/// Projects a shared diagram into the lengths and data needed for runtime packing.
pub(crate) trait Source: private::Sealed {
    /// Hole budget clamped to the configured geometry.
    const HOLES: usize;
    /// Uncompressed node storage, including entries beyond the live prefix.
    const NODES: &'static [Node];
    /// Live record count, including the two reserved terminal slots.
    const LEN: usize;
    /// Direct index of the root decision or terminal.
    const ROOT: u32;
    /// Number of assignments accepted by the root.
    const COUNT: u64;

    /// Live record count when u16 children and counts are selected; otherwise zero.
    const SMALL: usize;
    /// Live record count when u16 children and u32 counts are selected; otherwise zero.
    const MEDIUM: usize;
    /// Live record count when u32 children and u64 counts are selected; otherwise zero.
    const WIDE: usize;
    /// Decision-level entries needed when variables can be skipped; otherwise zero.
    const LEVELS: usize;
    /// Encoding-prefix entries when the prefix optimization applies; otherwise zero.
    const PREFIX: usize;
}

impl<const C: usize, const R: usize, const H: usize> private::Sealed for Dimensions<C, R, H> {}

impl<const C: usize, const R: usize, const H: usize> Source for Dimensions<C, R, H>
where
    [(); capacity(C, R, H)]:,
    [(); slots(C, R, H)]:,
    [(); capacity(C, R, H) * 2]:,
{
    const HOLES: usize = if H < C * (R - 1) { H } else { C * (R - 1) };

    const NODES: &'static [Node] = &Configuration::<C, R, H>::GRAPH.nodes;
    const LEN: usize = Configuration::<C, R, H>::GRAPH.len;
    const ROOT: u32 = Configuration::<C, R, H>::GRAPH.root;
    const COUNT: u64 = Configuration::<C, R, H>::GRAPH.count;

    const SMALL: usize = if storage_kind(Self::LEN, Self::COUNT) == 0 {
        Self::LEN
    } else {
        0
    };

    const MEDIUM: usize = if storage_kind(Self::LEN, Self::COUNT) == 1 {
        Self::LEN
    } else {
        0
    };

    const WIDE: usize = if storage_kind(Self::LEN, Self::COUNT) == 2 {
        Self::LEN
    } else {
        0
    };

    const PREFIX: usize =
        if occupancy_modulus(C) > 1 && C * R >= PREFIX_BITS && C * R <= u64::BITS as usize {
            1 << PREFIX_BITS
        } else {
            0
        };

    const LEVELS: usize = if occupancy_modulus(C) == 1 {
        Self::LEN
    } else {
        0
    };
}

/// Selects small (0), medium (1), or wide (2) records from index and count bounds.
///
/// The total board count provides a conservative bound on zero-branch weights.
const fn storage_kind(len: usize, count: u64) -> usize {
    if len <= u16::MAX as usize + 1 && count <= u16::MAX as u64 {
        0
    } else if len <= u16::MAX as usize + 1 && count <= u32::MAX as u64 {
        1
    } else {
        2
    }
}

/// Packs nodes whose children and completion counts fit in u16.
#[allow(
    clippy::cast_possible_truncation,
    reason = "Each record is asserted to fit its u16 children and completion count before narrowing."
)]
const fn small<const N: usize>(nodes: &[Node]) -> [SmallNode; N] {
    let mut out = [SmallNode {
        zero: 0,
        one: 0,
        weight: 0,
    }; N];

    // Retain only the live records in the selected runtime representation.
    let mut i = 0;
    while i < N {
        let n = nodes[i];
        assert!(
            n.zero <= u16::MAX as u32
                && n.one <= u16::MAX as u32
                && n.zero_count <= u16::MAX as u64
        );
        out[i] = SmallNode {
            zero: n.zero as u16,
            one: n.one as u16,
            weight: n.zero_count as u16,
        };
        i += 1;
    }

    out
}

/// Packs u16 children with u32 completion counts.
#[allow(
    clippy::cast_possible_truncation,
    reason = "Each record is asserted to fit its u16 children and u32 completion count before narrowing."
)]
const fn medium<const N: usize>(nodes: &[Node]) -> [MediumNode; N] {
    let mut out = [MediumNode {
        zero: 0,
        one: 0,
        weight: 0,
    }; N];

    // Retain only the live records in the selected runtime representation.
    let mut i = 0;
    while i < N {
        let n = nodes[i];
        assert!(
            n.zero <= u16::MAX as u32
                && n.one <= u16::MAX as u32
                && n.zero_count <= u32::MAX as u64
        );
        out[i] = MediumNode {
            zero: n.zero as u16,
            one: n.one as u16,
            weight: n.zero_count as u32,
        };
        i += 1;
    }

    out
}

/// Packs u32 children with u64 completion counts.
const fn wide<const N: usize>(nodes: &[Node]) -> [WideNode; N] {
    let mut out = [WideNode {
        zero: 0,
        one: 0,
        weight: 0,
    }; N];

    // Retain only the live records in the selected runtime representation.
    let mut i = 0;
    while i < N {
        let n = nodes[i];
        out[i] = WideNode {
            zero: n.zero,
            one: n.one,
            weight: n.zero_count,
        };
        i += 1;
    }

    out
}

/// Extracts decision levels for diagrams with skipped variables.
const fn levels<const N: usize>(nodes: &[Node]) -> [u16; N] {
    let mut out = [0; N];

    // Preserve variable positions for traversal across skipped decisions.
    let mut i = 0;
    while i < N {
        out[i] = nodes[i].var;
        i += 1;
    }

    out
}

/// Builds prefix jumps from the first `PREFIX_BITS` significant board decisions.
const fn prefix<const N: usize>(nodes: &[Node], root: u32) -> [PrefixJump; N] {
    let mut out = [PrefixJump { edge: 0, rank: 0 }; N];
    let mut index = 0;

    // Precompute the destination and accumulated rank for each leading bit pattern.
    while index < N {
        let mut edge = root;
        let mut rank = 0;
        let mut bit = PREFIX_BITS;
        while bit > 0 && edge != 0 {
            bit -= 1;
            assert!(edge > 1);
            let node = nodes[edge as usize];
            if index & (1 << bit) == 0 {
                edge = node.zero;
            } else {
                rank += node.zero_count;
                edge = node.one;
            }
        }
        out[index] = PrefixJump { edge, rank };
        index += 1;
    }

    out
}

impl<T: Source> CompiledConfig for T
where
    [(); T::SMALL]:,
    [(); T::MEDIUM]:,
    [(); T::WIDE]:,
    [(); T::LEVELS]:,
    [(); T::PREFIX]:,
{
    const BOARD_COUNT: u64 = T::COUNT;
    const TABLES: &'static Tables = &Tables {
        holes: T::HOLES,
        root: T::ROOT,
        count: T::COUNT,
        nodes: if T::SMALL != 0 {
            Nodes::Small(&small::<{ T::SMALL }>(T::NODES))
        } else if T::MEDIUM != 0 {
            Nodes::Medium(&medium::<{ T::MEDIUM }>(T::NODES))
        } else {
            Nodes::Wide(&wide::<{ T::WIDE }>(T::NODES))
        },
        levels: &levels::<{ T::LEVELS }>(T::NODES),
        prefix: if T::PREFIX == 0 {
            &[]
        } else {
            &prefix::<{ T::PREFIX }>(T::NODES, T::ROOT)
        },
    };
}

#[cfg(test)]
mod tests {
    use super::storage_kind;
    use tetris_game::{
        Column, Rotation, TetrisBoard, TetrisPiece, TetrisPieceOrientation, TetrisPiecePlacement,
    };

    /// Exhausts the 20-cell boundary case against an independent column-mask predicate.
    #[test]
    fn isolated_cap_family_matches_all_five_column_four_row_boards() {
        let mut builder = super::Builder::<4096, 8192>::new(5, 4);
        let root = builder.isolated_cap_family();
        let mut matches = 0;
        for bits in 0u32..1 << 20 {
            let columns: [u32; 5] = std::array::from_fn(|x| (bits >> ((4 - x) * 4)) & 15);
            let heights = columns.map(|column| 32 - column.leading_zeros());
            let holes: u32 = columns
                .iter()
                .zip(heights)
                .map(|(&column, height)| height - column.count_ones())
                .sum();
            let expected = if holes == 1 {
                let hole_col = columns
                    .iter()
                    .zip(heights)
                    .position(|(&column, height)| column.count_ones() != height)
                    .expect("one hole has a column");
                let hole_row =
                    (((1u32 << heights[hole_col]) - 1) ^ columns[hole_col]).trailing_zeros();
                let caps = heights.iter().enumerate().fold(0u32, |mask, (x, &height)| {
                    mask | (u32::from(height == 4) << x)
                });
                heights[hole_col] == 4
                    && hole_row > 0
                    && caps.count_ones() > 1
                    && caps & (caps << 1) == 0
                    && heights
                        .iter()
                        .all(|&height| height == 4 || height <= hole_row)
            } else {
                false
            };

            let mut edge = root;
            while edge > 1 {
                let node = builder.nodes[(edge / 2) as usize];
                let one = bits & (1 << (19 - node.var)) != 0;
                edge = (if one { node.one } else { node.zero }) ^ (edge & 1);
            }
            assert_eq!(edge == 1, expected, "columns={columns:?}");
            matches += u32::from(expected);
        }
        assert!(matches > 0, "the family check must not be vacuous");
    }

    /// Checks the geometry boundary independently of the workspace estimate.
    #[test]
    fn large_estimates_attempt_construction_within_the_workspace_budget() {
        assert_eq!(super::capacity(14, 10, 0), 1_048_576);
        assert_eq!(super::capacity(10, 6, 4), 1_048_576);
        assert_eq!(TetrisPiecePlacement::<14>::NUM_PLACEMENTS, 238);
    }

    /// Exhausts three-variable Boolean functions and every pairwise intersection and union.
    #[test]
    fn boolean_operations_match_all_three_variable_truth_tables() {
        let mut builder = super::Builder::<512, 1024>::new(1, 3);
        let variables = [0, 1, 2].map(|var| builder.node(var, 0, 1));
        let mut roots = [0; 256];

        for (table, root) in roots.iter_mut().enumerate() {
            for assignment in 0..8 {
                if table & (1 << assignment) == 0 {
                    continue;
                }

                let mut term = 1;
                for (var, &edge) in variables.iter().enumerate() {
                    let literal = edge ^ u32::from(assignment & (1 << var) == 0);
                    term = builder.and(term, literal);
                }
                *root = builder.or(*root, term);
            }
        }

        let evaluate = |builder: &super::Builder<512, 1024>, root: u32| {
            let mut table = 0u8;
            for assignment in 0..8 {
                let mut edge = root;
                while edge > 1 {
                    let node = builder.nodes[(edge / 2) as usize];
                    edge = (if assignment & (1 << node.var) == 0 {
                        node.zero
                    } else {
                        node.one
                    }) ^ (edge & 1);
                }
                table |= u8::from(edge == 1) << assignment;
            }
            table
        };

        let initial_epoch = builder.epoch;
        for (a, &left) in roots.iter().enumerate() {
            if a.is_multiple_of(17) {
                builder.epoch += 1;
            }

            assert_eq!(usize::from(evaluate(&builder, left)), a);
            assert_eq!(
                evaluate(&builder, left ^ 1),
                !u8::try_from(a).expect("truth table fits u8")
            );

            for (b, &right) in roots.iter().enumerate() {
                let intersection = builder.and(left, right);
                let union = builder.or(left, right);
                assert_eq!(usize::from(evaluate(&builder, intersection)), a & b);
                assert_eq!(usize::from(evaluate(&builder, union)), a | b);
            }
        }

        assert!(builder.epoch > initial_epoch, "exercise memoization resets");
    }

    /// Checks normalized engine masks against placements, including symmetric rotations.
    #[test]
    fn engine_shapes_normalize_to_every_placement() {
        let normalized = |piece: TetrisPiece, rotation: Rotation| {
            let (columns, width) = piece.shape_cols(rotation);
            let shift = u32::BITS - u32::from(piece.height(rotation));
            (columns.map(|column| column >> shift), width)
        };

        for &placement in TetrisPiecePlacement::<10>::ALL_PLACEMENTS {
            let (columns, width) = normalized(placement.piece, placement.orientation.rotation);
            let mut board = TetrisBoard::<10, 20>::new();
            let result = board.apply_piece_placement(placement);
            assert_eq!(result.lines_cleared, 0);
            assert_eq!(board.count(), 4);

            let start = usize::from(placement.orientation.column.inner());
            let expected = std::array::from_fn(|x| {
                if (start..start + usize::from(width)).contains(&x) {
                    columns[x - start]
                } else {
                    0
                }
            });

            assert_eq!(board.as_limbs(), &expected);
        }

        // Also compare the symmetric rotations omitted from the canonical catalog.
        for piece in TetrisPiece::all() {
            for rotation in Rotation::ALL {
                let (columns, _) = normalized(piece, rotation);
                let mut board = TetrisBoard::<10, 20>::new();
                board.apply_piece_placement(TetrisPiecePlacement {
                    piece,
                    orientation: TetrisPieceOrientation {
                        rotation,
                        column: Column::new(0),
                    },
                });

                assert_eq!(&board.as_limbs()[..4], &columns);
            }
        }
    }

    /// Checks that child intersections cannot change the parent's memo destination.
    #[test]
    fn completed_intersections_use_the_original_lookup_slot() {
        let mut builder = super::Builder::<32, 64>::new(4, 2);
        let variables = [0, 1, 2, 3].map(|x| builder.bit(x, 0));
        let left = builder.or(variables[0], variables[1]);
        let right = builder.or(variables[2], variables[3]);
        let key = (u64::from(left.min(right)) << 32) | u64::from(left.max(right));
        let slot = super::mix(key) & 63;

        let root = builder.and(left, right);
        assert_eq!(builder.stamps[slot], builder.epoch);
        assert_eq!(builder.keys[slot], key);
        assert_eq!(builder.values[slot], root);
        assert_eq!(builder.and(right, left), root);

        for assignment in 0..1 << 8 {
            let mut edge = root;
            while edge > 1 {
                let node = builder.nodes[(edge / 2) as usize];
                let one = assignment & (1 << node.var) != 0;
                edge = (if one { node.one } else { node.zero }) ^ (edge & 1);
            }

            let expected = assignment & 0b0000_1010 != 0 && assignment & 0b1010_0000 != 0;
            assert_eq!(edge == 1, expected, "assignment={assignment:08b}");
        }
    }

    /// Checks that repeated compaction preserves truth tables and unique retained nodes.
    #[test]
    fn collection_preserves_complements_and_reinterns_retained_nodes() {
        let mut builder = super::Builder::<32, 64>::new(4, 2);
        let first = builder.bit(0, 0);
        let second = builder.bit(1, 0);
        let mut root = builder.and(first, second);
        let mut complement = root ^ 1;

        let evaluate = |builder: &super::Builder<32, 64>, mut edge: u32, assignment: u32| {
            while edge >= 2 {
                let node = builder.nodes[(edge / 2) as usize];
                let one = assignment & (1 << node.var) != 0;
                edge = (if one { node.one } else { node.zero }) ^ (edge & 1);
            }
            edge == 1
        };

        for _ in 0..3 {
            let discarded = builder.bit(3, 0);
            let _discarded_root = builder.or(root, discarded);
            let old_len = builder.len;
            let old_epoch = builder.epoch;
            (root, complement) = builder.collect(root, complement);

            assert!(builder.len < old_len);
            assert_eq!(complement, root ^ 1);
            assert!(builder.epoch > old_epoch);
            assert!(
                builder
                    .unique
                    .iter()
                    .all(|&index| (index as usize) < builder.len)
            );

            for assignment in 0..256 {
                let expected = assignment & 0b1010 == 0b1010;
                assert_eq!(evaluate(&builder, root, assignment), expected);
                assert_eq!(evaluate(&builder, complement, assignment), !expected);
            }

            let first = builder.bit(0, 0);
            let second = builder.bit(1, 0);
            let retained_len = builder.len;
            assert_eq!(builder.and(first, second), root);
            assert_eq!(builder.len, retained_len);
        }
    }

    /// Checks that compaction invalidates literals whose indices moved or were discarded.
    #[test]
    fn collection_invalidates_cached_literals() {
        let mut builder = super::Builder::<32, 64>::new(1, 3);
        let _discarded = builder.bit(0, 2);
        let kept = builder.bit(0, 0);
        let (kept, _) = builder.collect(kept, 0);

        let recreated = builder.bit(0, 2);
        assert_eq!(builder.nodes[(recreated / 2) as usize].var, 0);
        assert_eq!(builder.bit(0, 0), kept);

        for assignment in 0..8 {
            for (mut edge, var) in [(kept, 2), (recreated, 0)] {
                while edge > 1 {
                    let node = builder.nodes[(edge / 2) as usize];
                    edge = (if assignment & (1 << node.var) == 0 {
                        node.zero
                    } else {
                        node.one
                    }) ^ (edge & 1);
                }

                assert_eq!(edge == 1, assignment & (1 << var) != 0);
            }
        }
    }

    /// Checks that recycled input indices cannot reuse an intersection from an earlier epoch.
    #[test]
    fn collection_invalidates_intersections_when_node_indices_are_reused() {
        let mut builder = super::Builder::<64, 128>::new(3, 2);
        let kept = builder.bit(0, 0);
        let first = builder.bit(1, 0);
        let second = builder.bit(2, 0);
        let discarded = builder.and(first, second);
        let old_epoch = builder.epoch;

        // Drop both inputs and their cached result, retaining only the first variable.
        let (kept, _) = builder.collect(kept, 0);
        assert_eq!(builder.len, 2);
        assert!(builder.epoch > old_epoch);
        assert_eq!(builder.bit(0, 0), kept);

        // Reuse the same numeric inputs for different variables.
        let replacement_first = builder.bit(1, 1);
        let replacement_second = builder.bit(2, 1);
        assert_eq!(replacement_first, first);
        assert_eq!(replacement_second, second);

        let root = builder.and(replacement_first, replacement_second);
        assert_eq!(root, discarded, "the result index is also recycled");
        assert!(((root / 2) as usize) < builder.len);

        for assignment in 0..1 << 6 {
            let mut edge = root;
            while edge > 1 {
                let node = builder.nodes[(edge / 2) as usize];
                let one = assignment & (1 << node.var) != 0;
                edge = (if one { node.one } else { node.zero }) ^ (edge & 1);
            }

            let expected = assignment & 0b010100 == 0b010100;
            assert_eq!(edge == 1, expected, "assignment={assignment:06b}");
        }
    }

    #[test]
    fn packed_children_and_weights_are_selected_without_narrowing_loss() {
        assert_eq!(std::mem::size_of::<super::MediumNode>(), 8);
        assert_eq!(std::mem::align_of::<super::MediumNode>(), 8);
        assert_eq!(storage_kind(65536, 65535), 0);
        assert_eq!(storage_kind(65536, 65536), 1);
        assert_eq!(storage_kind(65536, u32::MAX as u64), 1);
        assert_eq!(storage_kind(65536, u32::MAX as u64 + 1), 2);
        assert_eq!(storage_kind(65537, 1), 2);
    }
}
