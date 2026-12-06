//! Boolean functions over numbered variables, stored as a shared decision diagram.
//!
//! This is a reduced ordered binary decision diagram with complemented edges. It knows
//! nothing about Tetris: `admission_rules` builds the board rules out of the operations
//! here, and `counted_graph` turns the finished diagram into table nodes.
//!
//! Two properties make the result canonical. Variables are decided in increasing order
//! along every path, and no two nodes are equal, so a function has exactly one edge.
//!
//! ```text
//!     edge = node index * 2 + complement bit
//!
//!     edge 0  FALSE          edge 1  TRUE  (the complement of FALSE)
//!
//!     node 1: variable 0                 edge 2  "variable 0 is true"
//!        zero -> FALSE, one -> TRUE      edge 3  "variable 0 is false"  (same node)
//!
//!     and(a, b):  split both on the earliest variable either decides,
//!                 solve the zero halves and the one halves, then
//!                 decide(variable, zero result, one result)
//!     or(a, b)  = not(and(not(a), not(b)))
//!     not(a)    = a ^ 1
//! ```

/// A Boolean function, as a reference into a [`DecisionDiagram`].
///
/// The low bit complements the function and the remaining bits index a node. Node 0 is
/// the terminal, so the edges 0 and 1 are the constants.
pub(crate) type Edge = u32;

/// The function that rejects every assignment.
pub(crate) const FALSE: Edge = 0;
/// The function that accepts every assignment.
pub(crate) const TRUE: Edge = 1;

/// Returns the complement of a function. Complementing is free: it flips the edge's low bit.
pub(crate) const fn not(edge: Edge) -> Edge {
    edge ^ 1
}

/// Returns the node an edge points at.
const fn node_index(edge: Edge) -> usize {
    (edge >> 1) as usize
}

/// One decision: `variable` selects the `zero` or the `one` edge.
///
/// The `zero` edge is never complemented, which gives a function and its complement the
/// same node. Both children refer to nodes created earlier.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecisionNode {
    pub variable: u16,
    pub zero: Edge,
    pub one: Edge,
}

impl DecisionNode {
    /// Hashes the node's contents for the unique-node table.
    fn hash(self) -> usize {
        mix((u64::from(self.zero) << 32 | u64::from(self.one))
            ^ u64::from(self.variable).wrapping_mul(HASH_MULTIPLIER))
    }
}

const HASH_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;

/// Smallest unique-table and cache size. Both stay powers of two.
const MIN_SLOTS: usize = 1 << 14;

/// Mixes a key so that nearby keys land in unrelated slots of a power-of-two table.
#[allow(
    clippy::cast_possible_truncation,
    reason = "The shifted product fits in 32 bits."
)]
const fn mix(key: u64) -> usize {
    (key.wrapping_mul(HASH_MULTIPLIER) >> 32) as usize
}

/// Owns every node and the two tables that keep construction fast.
pub(crate) struct DecisionDiagram {
    nodes: Vec<DecisionNode>,

    /// Open-addressing index of `nodes` by content. Zero marks an empty slot.
    unique: Vec<u32>,

    /// Direct-mapped memo of `and` results. A zero key marks an empty slot, and a
    /// colliding entry simply overwrites the older one.
    and_keys: Vec<u64>,
    and_results: Vec<Edge>,

    /// The edge of each single-variable function requested so far. Zero means absent.
    variables: Vec<Edge>,
}

impl DecisionDiagram {
    /// Creates an empty diagram over `variable_count` variables.
    pub(crate) fn new(variable_count: usize) -> Self {
        Self {
            // Index 0 stands for the terminal and is never read as a decision.
            nodes: vec![DecisionNode {
                variable: u16::MAX,
                zero: FALSE,
                one: FALSE,
            }],
            unique: vec![0; MIN_SLOTS],
            and_keys: vec![0; MIN_SLOTS],
            and_results: vec![0; MIN_SLOTS],
            variables: vec![0; variable_count],
        }
    }

    /// Returns the number of stored nodes, including the terminal placeholder.
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns a stored node. Index 0 is the terminal placeholder.
    pub(crate) fn node(&self, index: usize) -> DecisionNode {
        self.nodes[index]
    }

    /// Returns the function that is true exactly when `variable` is true.
    pub(crate) fn variable(&mut self, variable: usize) -> Edge {
        let cached = self.variables[variable];
        if cached != 0 {
            return cached;
        }

        let edge = self.decide(variable, FALSE, TRUE);
        self.variables[variable] = edge;
        edge
    }

    /// Returns the function that equals `zero` when `variable` is false and `one` otherwise.
    ///
    /// Both branches must only depend on later variables.
    pub(crate) fn decide(&mut self, variable: usize, zero: Edge, one: Edge) -> Edge {
        // A decision whose branches agree does not depend on the variable.
        if zero == one {
            return zero;
        }

        // Store the form with an uncomplemented zero edge and complement the result instead.
        let complement = zero & 1;
        let node = DecisionNode {
            variable: u16::try_from(variable).expect("variable index fits u16"),
            zero: zero ^ complement,
            one: one ^ complement,
        };

        let mask = self.unique.len() - 1;
        let mut slot = node.hash() & mask;
        while self.unique[slot] != 0 {
            let index = self.unique[slot];
            if self.nodes[index as usize] == node {
                return (index << 1) ^ complement;
            }
            slot = (slot + 1) & mask;
        }

        let index = u32::try_from(self.nodes.len()).expect("node index fits u32");
        assert!(index < 1 << 31, "decision diagram exceeds the edge range");
        self.nodes.push(node);
        self.unique[slot] = index;

        // Keep the unique table at most half full so probes stay short.
        if self.nodes.len() * 2 > self.unique.len() {
            self.resize_tables(self.unique.len() * 2);
        }

        (index << 1) ^ complement
    }

    /// Returns the function that is true when both `a` and `b` are true.
    pub(crate) fn and(&mut self, a: Edge, b: Edge) -> Edge {
        // Constant, identical and complementary operands need no new nodes.
        if a == FALSE || b == FALSE {
            return FALSE;
        }
        if a == TRUE {
            return b;
        }
        if b == TRUE || a == b {
            return a;
        }
        if a == not(b) {
            return FALSE;
        }

        // The operation is commutative, so one cache entry serves both operand orders.
        let (a, b) = if a < b { (a, b) } else { (b, a) };
        let key = u64::from(a) << 32 | u64::from(b);
        let slot = mix(key) & (self.and_keys.len() - 1);
        if self.and_keys[slot] == key {
            return self.and_results[slot];
        }

        // Split both operands on the earliest variable either of them decides.
        let a_node = self.nodes[node_index(a)];
        let b_node = self.nodes[node_index(b)];
        let variable = a_node.variable.min(b_node.variable);
        let (a_zero, a_one) = Self::branches(a, a_node, variable);
        let (b_zero, b_one) = Self::branches(b, b_node, variable);

        let zero = self.and(a_zero, b_zero);
        let one = self.and(a_one, b_one);
        let result = self.decide(usize::from(variable), zero, one);

        // The tables may have grown during the recursion, so the slot is recomputed.
        let slot = mix(key) & (self.and_keys.len() - 1);
        self.and_keys[slot] = key;
        self.and_results[slot] = result;
        result
    }

    /// Returns the function that is true when `a` or `b` is true.
    pub(crate) fn or(&mut self, a: Edge, b: Edge) -> Edge {
        // De Morgan's law: complements are free, so `or` reuses `and`.
        not(self.and(not(a), not(b)))
    }

    /// Returns an operand's two branches at `variable`.
    ///
    /// An operand that decides a later variable does not depend on this one.
    fn branches(edge: Edge, node: DecisionNode, variable: u16) -> (Edge, Edge) {
        if node.variable == variable {
            let complement = edge & 1;
            (node.zero ^ complement, node.one ^ complement)
        } else {
            (edge, edge)
        }
    }

    /// Discards every node that `roots` do not reach and returns the relocated roots.
    ///
    /// Surviving nodes keep their relative order. All other edges become invalid.
    pub(crate) fn retain<const ROOTS: usize>(&mut self, roots: [Edge; ROOTS]) -> [Edge; ROOTS] {
        // Children precede their parents, so one backward pass marks everything reachable.
        let mut relocated = vec![0u32; self.nodes.len()];
        for root in roots {
            relocated[node_index(root)] = 1;
        }
        for index in (1..self.nodes.len()).rev() {
            if relocated[index] != 0 {
                let node = self.nodes[index];
                relocated[node_index(node.zero)] = 1;
                relocated[node_index(node.one)] = 1;
            }
        }

        // Slide the live nodes forward, rewriting each child to its new position.
        relocated[0] = 0;
        let mut live = 1;
        for index in 1..self.nodes.len() {
            if relocated[index] == 0 {
                continue;
            }
            let node = self.nodes[index];
            self.nodes[live] = DecisionNode {
                variable: node.variable,
                zero: relocated[node_index(node.zero)] | (node.zero & 1),
                one: relocated[node_index(node.one)] | (node.one & 1),
            };
            relocated[index] = u32::try_from(live << 1).expect("node index fits u32");
            live += 1;
        }
        self.nodes.truncate(live);

        // Every cached edge may now point at a different node.
        self.variables.fill(0);
        self.resize_tables(self.unique.len());

        roots.map(|root| relocated[node_index(root)] | (root & 1))
    }

    /// Rebuilds the unique table at `slots` entries and clears the `and` memo.
    fn resize_tables(&mut self, slots: usize) {
        self.unique = vec![0; slots];
        self.and_keys = vec![0; slots];
        self.and_results = vec![0; slots];

        let mask = slots - 1;
        for index in 1..self.nodes.len() {
            let mut slot = self.nodes[index].hash() & mask;
            while self.unique[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            self.unique[slot] = u32::try_from(index).expect("node index fits u32");
        }
    }

    /// Evaluates a function for one assignment, given as a predicate on variables.
    #[cfg(test)]
    pub(crate) fn evaluate(&self, mut edge: Edge, assignment: impl Fn(usize) -> bool) -> bool {
        while edge > TRUE {
            let node = self.nodes[node_index(edge)];
            let child = if assignment(usize::from(node.variable)) {
                node.one
            } else {
                node.zero
            };
            edge = child ^ (edge & 1);
        }
        edge == TRUE
    }
}

#[cfg(test)]
mod tests {
    use super::{DecisionDiagram, FALSE, TRUE, not};

    /// Exhausts three-variable Boolean functions and every pairwise intersection and union.
    #[test]
    fn operations_match_all_three_variable_truth_tables() {
        let mut diagram = DecisionDiagram::new(3);
        let variables = [0, 1, 2].map(|variable| diagram.variable(variable));
        let mut functions = [FALSE; 256];

        // Build each function as the union of the assignments its truth table accepts.
        for (table, function) in functions.iter_mut().enumerate() {
            for assignment in 0..8 {
                if table & (1 << assignment) == 0 {
                    continue;
                }

                let mut term = TRUE;
                for (variable, &edge) in variables.iter().enumerate() {
                    let literal = if assignment & (1 << variable) == 0 {
                        not(edge)
                    } else {
                        edge
                    };
                    term = diagram.and(term, literal);
                }
                *function = diagram.or(*function, term);
            }
        }

        let truth_table = |diagram: &DecisionDiagram, edge| {
            (0..8).fold(0usize, |table, assignment| {
                let accepted = diagram.evaluate(edge, |variable| assignment & (1 << variable) != 0);
                table | usize::from(accepted) << assignment
            })
        };

        for (a, &left) in functions.iter().enumerate() {
            assert_eq!(truth_table(&diagram, left), a);
            assert_eq!(truth_table(&diagram, not(left)), !a & 0xff);

            for (b, &right) in functions.iter().enumerate() {
                let intersection = diagram.and(left, right);
                let union = diagram.or(left, right);
                assert_eq!(truth_table(&diagram, intersection), a & b);
                assert_eq!(truth_table(&diagram, union), a | b);
            }
        }
    }

    /// Checks that equal functions share one edge, in either operand order.
    #[test]
    fn equal_functions_share_one_edge() {
        let mut diagram = DecisionDiagram::new(4);
        let [a, b, c, d] = [0, 1, 2, 3].map(|variable| diagram.variable(variable));
        let left = diagram.or(a, b);
        let right = diagram.or(c, d);

        let product = diagram.and(left, right);
        assert_eq!(diagram.and(right, left), product);

        // (a or b) and (c or d), assembled term by term, is the same function.
        let mut expanded = FALSE;
        for first in [a, b] {
            for second in [c, d] {
                let term = diagram.and(first, second);
                expanded = diagram.or(expanded, term);
            }
        }
        assert_eq!(expanded, product);
    }

    /// Checks that repeated compaction preserves functions and reuses the retained nodes.
    #[test]
    fn retain_preserves_functions_and_reuses_retained_nodes() {
        let mut diagram = DecisionDiagram::new(8);
        let first = diagram.variable(1);
        let second = diagram.variable(3);
        let mut root = diagram.and(first, second);
        let mut complement = not(root);

        for _ in 0..3 {
            let discarded = diagram.variable(7);
            let _unused = diagram.or(root, discarded);
            let nodes_before = diagram.node_count();
            [root, complement] = diagram.retain([root, complement]);

            assert!(diagram.node_count() < nodes_before);
            assert_eq!(complement, not(root));
            for assignment in 0..256usize {
                let expected = assignment & 0b1010 == 0b1010;
                let value = |variable: usize| assignment & (1 << variable) != 0;
                assert_eq!(diagram.evaluate(root, value), expected);
                assert_eq!(diagram.evaluate(complement, value), !expected);
            }

            // Rebuilding the same function finds the retained nodes instead of adding more.
            let first = diagram.variable(1);
            let second = diagram.variable(3);
            let nodes_retained = diagram.node_count();
            assert_eq!(diagram.and(first, second), root);
            assert_eq!(diagram.node_count(), nodes_retained);
        }
    }

    /// Checks that compaction forgets single-variable edges whose nodes moved or vanished.
    #[test]
    fn retain_forgets_cached_variables() {
        let mut diagram = DecisionDiagram::new(3);
        let _discarded = diagram.variable(0);
        let kept = diagram.variable(2);
        let [kept] = diagram.retain([kept]);

        let recreated = diagram.variable(0);
        assert_eq!(diagram.variable(2), kept);
        for assignment in 0..8usize {
            let value = |variable: usize| assignment & (1 << variable) != 0;
            assert_eq!(diagram.evaluate(kept, value), assignment & 0b100 != 0);
            assert_eq!(diagram.evaluate(recreated, value), assignment & 0b001 != 0);
        }
    }

    /// Checks that reused node indices cannot return a result memoized before compaction.
    #[test]
    fn retain_forgets_memoized_results_when_node_indices_are_reused() {
        let mut diagram = DecisionDiagram::new(6);
        let kept = diagram.variable(5);
        let first = diagram.variable(3);
        let second = diagram.variable(1);
        let discarded = diagram.and(first, second);

        // Drop both operands and their result, keeping one unrelated variable.
        let [kept] = diagram.retain([kept]);
        assert_eq!(diagram.node_count(), 2);
        assert_eq!(diagram.variable(5), kept);

        // Different variables now receive the same edges the discarded operands had.
        let replacement_first = diagram.variable(4);
        let replacement_second = diagram.variable(2);
        assert_eq!(replacement_first, first);
        assert_eq!(replacement_second, second);

        let root = diagram.and(replacement_first, replacement_second);
        assert_eq!(root, discarded, "the result index is also reused");
        for assignment in 0..64usize {
            let value = |variable: usize| assignment & (1 << variable) != 0;
            assert_eq!(
                diagram.evaluate(root, value),
                assignment & 0b01_0100 == 0b01_0100
            );
        }
    }
}
