//! The boards a configuration admits, expressed as one Boolean function of its cells.
//!
//! A board is admitted when it passes all six rules below. Each rule is a necessary
//! condition for a board to arise in play that never exceeds the height cap after a
//! clear, so the rules never exclude such a board. They do not prove reachability.
//!
//! Each rule is described the same way: what it says, why it holds, when it applies,
//! which error the codec reports for a board that breaks it, and one rejected and one
//! admitted example. A unit test encodes every example and checks the outcome shown.
//!
//! ```text
//!     #  occupied    .  empty    o  the last piece
//!     Every picture is a board of 6 columns with a height cap of 4 and a hole cap of 2,
//!     drawn top row first.
//!
//!     Rule 1: cell count                                    reports OccupancyResidue
//!       Says     the number of occupied cells is a multiple of gcd(4, columns).
//!       Why      a piece adds 4 cells, and a cleared row removes one cell per column.
//!       Applies  to every configuration.
//!
//!       rejected       admitted       With 6 columns the count must be even.
//!       ......         ......
//!       ......         ......
//!       ......         ......
//!       #.....         ##....
//!       1 cell         2 cells
//!
//!     Rule 2: hole cap                                      reports TooManyHoles
//!       Says     the board has at most MAX_HOLES holes. A hole is an empty cell with an
//!                occupied cell above it in its column.
//!       Why      it is the configuration's own limit, not a fact about Tetris.
//!       Applies  whenever a board could hold more holes than the cap.
//!
//!       rejected       admitted
//!       ......         ......
//!       ####..         .###..
//!       ...#..         ...#..
//!       #####.         ####..
//!       3 holes        2 holes
//!
//!     Rule 3: rows                                          reports FullRow or EmptyInternalRow
//!       Says     no row is full, and no empty row lies below an occupied row.
//!       Why      a full row is cleared as soon as it forms, the rows above a cleared row
//!                drop down, and a piece always rests on the floor or on another cell.
//!       Applies  to every configuration.
//!
//!       rejected       rejected       admitted
//!       ......         ......         ......
//!       ......         ##....         ......
//!       ##....         ......         ##....
//!       ######         ####..         ####..
//!       full row       empty row
//!                      under cells
//!
//!     Rule 4: top-row runs at the cap                       reports UnsupportedTopRun
//!       Says     in a top row at the height cap, at most one run of cells has no cell
//!                directly below it, and that run is at most three cells long.
//!       Why      a piece that ends at the cap can leave one such run, of at most three
//!                cells, and never two.
//!       Applies  from 4 columns, with a hole cap of at least 2.
//!
//!       rejected       admitted
//!       #...#.         #....#         Left: both top runs hang over empty cells.
//!       .#...#         .#...#         Right: the run in column 5 rests on the cell below
//!       ###.##         ###.##         it, so only the run in column 0 is unsupported.
//!       ###.##         ###.##
//!
//!     Rule 5: the isolated-cap family                       reports ImpossibleBoard
//!       Says     the board is not in this family: it has exactly one hole; at least two
//!                columns reach the cap and no two of them are adjacent; one of them
//!                holds the hole, above the floor and within the top four rows; every
//!                other column is solid and no taller than the hole's row.
//!       Why      lifting any last piece off such a board leaves another board of the
//!                family, so none of them can be reached from an empty board.
//!       Applies  from 5 columns, with a height cap of at least 4 and a hole cap of at
//!                least 1.
//!
//!       rejected       admitted
//!       #.#...         #.#...         Left: columns 0 and 2 reach the cap, and column 0
//!       ..#...         #.#...         holds the board's only hole.
//!       #.#...         #.##..         Right: there is no hole, so the board is outside
//!       #.##..         #.##..         the family.
//!
//!     Rule 6: a last piece                                  reports ImpossibleBoard
//!       Says     if the top row at the cap has two or more separate runs, some tetromino
//!                can be lifted off the board without leaving an empty row.
//!       Why      one piece cannot have made two separate runs, so the board before the
//!                last piece also reached the cap, and it had no empty row.
//!       Applies  from 5 columns, except where rules 1 to 5 already imply it.
//!
//!       rejected       admitted
//!       #.#...         o...#.         Left: the only tetromino that can be lifted is the
//!       #.#...         o...#.         vertical I in column 2, and lifting it empties the
//!       #.#.#.         o...##         bottom row.
//!       ..#...         o##.##         Right: the vertical I marked o lifts off, and every
//!                                     row keeps another cell.
//! ```
//!
//! A set of boards is a [`Boards`] value, and sets combine with `&`, `|` and `!`, so a
//! rule reads as the condition it states. Each rule is a function that narrows the set
//! of boards, applied in order, together with a predicate that says when it applies:
//!
//! ```text
//!     all boards over the cells
//!             |  rule 1  boards_with_valid_occupancy
//!             |  rule 2  limit_holes
//!             |  rule 3  reject_full_and_floating_rows
//!             |  rule 4  reject_unsupported_top_runs
//!             |  rule 5  reject_isolated_cap_family
//!             |  rule 6  require_last_piece
//!             v
//!     admitted boards  ->  counted_graph  ->  table
//! ```

use super::codec_configuration::{CodecConfiguration, MAX_COLS, maximum_holes};
use super::decision_diagram::{DecisionDiagram, Edge, FALSE, TRUE, not};
use std::cell::RefCell;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Not};
use tetris_game::config::constants::BackingColType;
use tetris_game::{Rotation, TetrisPiece};

/// Number of cells in a tetromino.
const TETROMINO_CELLS: u32 = 4;
/// Most columns a tetromino orientation spans.
const MAX_PIECE_WIDTH: usize = 4;

/// Returns `gcd(4, cols)`, the number every admitted board's cell count is a multiple of.
///
/// A tetromino adds four cells and each cleared row removes `cols` cells, so play
/// preserves the cell count modulo both.
pub(crate) const fn occupancy_modulus(cols: usize) -> usize {
    if cols.is_multiple_of(4) {
        4
    } else if cols.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// Number of last-piece candidates combined before they are applied and the diagram is
/// compacted. Applying them in batches intersects the large board set less often.
const PREDECESSOR_BATCH: usize = 16;

/// Builds the function that accepts exactly the boards `configuration` admits.
///
/// # Panics
///
/// Panics if a piece shape of the canonical engine breaks an assumption that rule 6
/// relies on.
pub(crate) fn admitted_boards(configuration: CodecConfiguration) -> (DecisionDiagram, Edge) {
    let rules = Rules::new(configuration);
    let admitted = rules.admitted_boards().edge;
    (rules.diagram.into_inner(), admitted)
}

/// A set of boards, written as a condition on the cells.
///
/// Sets combine like conditions: `a & b` holds the boards in both, `a | b` the boards in
/// either, and `!a` the boards not in `a`. Each operation runs when it is written, so a
/// rule's statements execute in the order they appear.
#[derive(Clone, Copy)]
struct Boards<'d> {
    edge: Edge,
    diagram: &'d RefCell<DecisionDiagram>,
}

impl Boards<'_> {
    /// Returns whether no board is in the set.
    fn is_empty(self) -> bool {
        self.edge == FALSE
    }
}

impl BitAnd for Boards<'_> {
    type Output = Self;

    fn bitand(self, other: Self) -> Self {
        let edge = self.diagram.borrow_mut().and(self.edge, other.edge);
        Self { edge, ..self }
    }
}

impl BitOr for Boards<'_> {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        let edge = self.diagram.borrow_mut().or(self.edge, other.edge);
        Self { edge, ..self }
    }
}

impl BitAndAssign for Boards<'_> {
    fn bitand_assign(&mut self, other: Self) {
        *self = *self & other;
    }
}

impl BitOrAssign for Boards<'_> {
    fn bitor_assign(&mut self, other: Self) {
        *self = *self | other;
    }
}

impl Not for Boards<'_> {
    type Output = Self;

    fn not(self) -> Self {
        Self {
            edge: not(self.edge),
            ..self
        }
    }
}

/// A piece's cells as one bit mask per board column, bit `y` for row `y`.
type ColumnMasks = [BackingColType; MAX_COLS];

/// One configuration's rules over one diagram.
///
/// The diagram sits in a `RefCell` so that sets of boards can share it and still be
/// combined with operators. Generation is single-threaded and no borrow outlives one
/// operation.
struct Rules {
    diagram: RefCell<DecisionDiagram>,
    cols: usize,
    rows: usize,
    max_holes: usize,
}

impl Rules {
    fn new(configuration: CodecConfiguration) -> Self {
        let CodecConfiguration {
            cols,
            rows,
            max_holes,
        } = configuration;
        Self {
            diagram: RefCell::new(DecisionDiagram::new(cols * rows)),
            cols,
            rows,
            max_holes,
        }
    }

    /// Applies every rule in order and returns the admitted boards in a compacted diagram.
    fn admitted_boards(&self) -> Boards<'_> {
        let mut boards = self.boards_with_valid_occupancy();
        if self.hole_cap_can_be_exceeded() {
            boards = self.limit_holes(boards);
        }
        boards = self.reject_full_and_floating_rows(boards);
        if self.top_run_rule_applies() {
            boards = self.reject_unsupported_top_runs(boards);
        }
        if self.isolated_cap_rule_applies() {
            boards = self.reject_isolated_cap_family(boards);
        }
        if self.last_piece_rule_applies() {
            boards = self.require_last_piece(boards);
        }

        let [boards] = self.retain([boards]);
        boards
    }

    // ---- Building blocks ----

    fn boards(&self, edge: Edge) -> Boards<'_> {
        Boards {
            edge,
            diagram: &self.diagram,
        }
    }

    /// Returns the set of all boards.
    fn every_board(&self) -> Boards<'_> {
        self.boards(TRUE)
    }

    /// Returns the empty set.
    fn no_board(&self) -> Boards<'_> {
        self.boards(FALSE)
    }

    /// Returns the boards that are in every one of `sets`.
    fn all<'d>(&'d self, sets: impl IntoIterator<Item = Boards<'d>>) -> Boards<'d> {
        sets.into_iter()
            .fold(self.every_board(), |all, set| all & set)
    }

    /// Returns the boards that are in at least one of `sets`.
    fn any<'d>(&'d self, sets: impl IntoIterator<Item = Boards<'d>>) -> Boards<'d> {
        sets.into_iter().fold(self.no_board(), |any, set| any | set)
    }

    /// Returns the boards whose cell (`x`, `y`) is occupied, with `y` counted from the floor.
    ///
    /// Cells are ordered by column, and within a column from the top down. This order is
    /// the order of decisions in the table, and therefore the order of board IDs.
    fn cell(&self, x: usize, y: usize) -> Boards<'_> {
        let variable = x * self.rows + self.rows - 1 - y;
        self.boards(self.diagram.borrow_mut().variable(variable))
    }

    /// Returns the boards in `if_empty` whose cell number `variable` is empty, together
    /// with the boards in `if_occupied` whose cell is occupied.
    ///
    /// Both sets must only depend on later cells.
    fn decide<'d>(
        &'d self,
        variable: usize,
        if_empty: Boards<'d>,
        if_occupied: Boards<'d>,
    ) -> Boards<'d> {
        let edge = self
            .diagram
            .borrow_mut()
            .decide(variable, if_empty.edge, if_occupied.edge);
        self.boards(edge)
    }

    /// Discards everything the given sets do not need and returns them relocated.
    ///
    /// Every other set built so far becomes invalid.
    fn retain<'d, const SETS: usize>(&'d self, sets: [Boards<'d>; SETS]) -> [Boards<'d>; SETS] {
        let edges = self.diagram.borrow_mut().retain(sets.map(|set| set.edge));
        edges.map(|edge| self.boards(edge))
    }

    /// Returns the boards whose row `y` is full.
    fn row_is_full(&self, y: usize) -> Boards<'_> {
        self.all((0..self.cols).map(|x| self.cell(x, y)))
    }

    /// Returns the boards with some occupied cell in row `y`.
    fn row_is_occupied(&self, y: usize) -> Boards<'_> {
        self.any((0..self.cols).map(|x| self.cell(x, y)))
    }

    /// Returns the boards whose column `x` holds exactly the cells in `mask`.
    fn column_equals(&self, x: usize, mask: BackingColType) -> Boards<'_> {
        self.all((0..self.rows).map(|y| {
            let cell = self.cell(x, y);
            if mask & (1 << y) == 0 { !cell } else { cell }
        }))
    }

    // ---- Rule 1 ----

    /// Rule 1: the boards whose cell count is a multiple of the occupancy modulus.
    ///
    /// A tetromino adds four cells and a cleared row removes `cols`, so the count stays
    /// a multiple of `gcd(4, cols)`.
    fn boards_with_valid_occupancy(&self) -> Boards<'_> {
        let modulus = occupancy_modulus(self.cols);

        // `residues[r]` holds the ways to fill the later cells with `r` cells modulo
        // `modulus`. Cells are added from the last one back to the first.
        let mut residues = [self.no_board(); 4];
        residues[0] = self.every_board();
        for variable in (0..self.cols * self.rows).rev() {
            let later = residues;
            for residue in 0..modulus {
                let one_cell_fewer = (residue + modulus - 1) % modulus;
                residues[residue] = self.decide(variable, later[residue], later[one_cell_fewer]);
            }
        }
        residues[0]
    }

    // ---- Rule 2 ----

    /// Rule 2 only matters when a board can hold more holes than the cap allows.
    fn hole_cap_can_be_exceeded(&self) -> bool {
        self.max_holes < maximum_holes(self.cols, self.rows)
    }

    /// Rule 2: rejects boards with more than `max_holes` holes.
    ///
    /// A hole is an empty cell with an occupied cell above it in the same column.
    fn limit_holes<'d>(&'d self, boards: Boards<'d>) -> Boards<'d> {
        // `at_least[n]` holds the boards with at least `n` holes among the cells seen so far.
        let mut at_least = vec![self.no_board(); self.max_holes + 2];
        at_least[0] = self.every_board();
        for x in 0..self.cols {
            for y in 0..self.rows - 1 {
                let occupied_above = self.any((y + 1..self.rows).map(|above| self.cell(x, above)));
                let is_hole = occupied_above & !self.cell(x, y);

                // Update from the highest count down so this hole is counted once.
                for holes in (1..=self.max_holes + 1).rev() {
                    let one_more_hole = is_hole & at_least[holes - 1];
                    at_least[holes] |= one_more_hole;
                }
            }
        }

        let too_many = at_least[self.max_holes + 1];
        boards & !too_many
    }

    // ---- Rule 3 ----

    /// Rule 3: rejects uncleared full rows and empty rows below occupied rows.
    fn reject_full_and_floating_rows<'d>(&'d self, mut boards: Boards<'d>) -> Boards<'d> {
        // Without holes every column is solid, so a full row or a gap between rows
        // always shows up in the bottom row.
        let checked_rows = if self.max_holes == 0 { 1 } else { self.rows };
        for y in 0..checked_rows {
            boards &= !self.row_is_full(y);
            if y > 0 {
                // An occupied row rests on an occupied row.
                boards &= !self.row_is_occupied(y) | self.row_is_occupied(y - 1);
            }
        }
        boards
    }

    // ---- Rule 4 ----

    /// Rule 4 applies from width four and with at least two holes allowed.
    ///
    /// At width three a full L or J row above the cap can clear and leave a second
    /// unsupported cell. Each unsupported cell needs its own hole, so one hole cannot
    /// break the rule.
    fn top_run_rule_applies(&self) -> bool {
        self.cols >= 4 && self.max_holes > 1
    }

    /// Rule 4: at the height cap, rejects a second unsupported top run and any
    /// unsupported top run longer than three cells.
    ///
    /// A top run is unsupported when no cell directly below it is occupied. A piece
    /// that ends at the cap can leave at most one such run, at most three cells wide.
    fn reject_unsupported_top_runs<'d>(&'d self, boards: Boards<'d>) -> Boards<'d> {
        let top = self.rows - 1;
        let mut one_short_run = self.no_board();
        let mut two_short_runs = self.no_board();
        let mut long_run = self.no_board();
        for start in 0..self.cols {
            // Every cell of an unsupported run sits above a distinct hole.
            let longest_end = if self.max_holes < self.cols - start {
                start + self.max_holes
            } else {
                self.cols
            };

            for end in start + 1..=longest_end {
                // The boards whose top row has a maximal run exactly at `start..end`
                // with nothing occupied directly below it.
                let mut run = self.every_board();
                let mut supported = self.no_board();
                for x in start..end {
                    run &= self.cell(x, top);
                    supported |= self.cell(x, top - 1);
                }
                if start > 0 {
                    run &= !self.cell(start - 1, top);
                }
                if end < self.cols {
                    run &= !self.cell(end, top);
                }
                let unsupported_run = run & !supported;

                if end - start > 3 {
                    long_run |= unsupported_run;
                } else {
                    two_short_runs |= one_short_run & unsupported_run;
                    one_short_run |= unsupported_run;
                }
            }
        }

        boards & !long_run & !two_short_runs
    }

    // ---- Rule 5 ----

    /// Rule 5 needs room for two separate cap columns, a hole above the floor, and a
    /// hole cap that allows the family's one hole.
    fn isolated_cap_rule_applies(&self) -> bool {
        self.cols > 4 && self.rows >= 4 && self.max_holes > 0
    }

    /// Rule 5: rejects the isolated-cap family.
    ///
    /// The family has exactly one hole. Columns that reach the cap are not adjacent,
    /// and there are at least two of them. One cap column holds the hole, above the
    /// floor and within the top four rows. Every other column is solid and reaches at
    /// most the hole's row or exactly the cap.
    ///
    /// Removing the last piece of such a board without a clear leaves a board in the
    /// same family, so no board of the family descends from the empty board.
    fn reject_isolated_cap_family<'d>(&'d self, boards: Boards<'d>) -> Boards<'d> {
        // Compacting before and after keeps the family's intermediate sets small.
        let [boards] = self.retain([boards]);
        let boards = boards & !self.isolated_cap_family();
        let [boards] = self.retain([boards]);
        boards
    }

    /// Returns exactly the isolated-cap family.
    fn isolated_cap_family(&self) -> Boards<'_> {
        // What a scan over the columns has seen so far, as three independent flags.
        const PREVIOUS_IS_CAP: usize = 1;
        const HOLE_SEEN: usize = 2;
        const SOLID_CAP_SEEN: usize = 4;
        const STATES: usize = 8;

        let full_column = (1 << self.rows) - 1;
        let lowest_hole_row = if self.rows > 5 { self.rows - 4 } else { 1 };

        let mut family = self.no_board();
        for hole_row in lowest_hole_row..self.rows - 1 {
            // `states[s]` holds the ways to fill the columns scanned so far that end in state `s`.
            let mut states = [self.no_board(); STATES];
            states[0] = self.every_board();
            for x in 0..self.cols {
                // The three shapes a column may take for this hole row.
                let low_solid =
                    self.any((0..=hole_row).map(|height| self.column_equals(x, (1 << height) - 1)));
                let solid_cap = self.column_equals(x, full_column);
                let cap_with_hole = self.column_equals(x, full_column ^ (1 << hole_row));

                let mut next = [self.no_board(); STATES];
                for (state, &so_far) in states.iter().enumerate() {
                    if so_far.is_empty() {
                        continue;
                    }

                    let after_low = state & !PREVIOUS_IS_CAP;
                    next[after_low] |= so_far & low_solid;

                    // Cap columns may not be adjacent.
                    if state & PREVIOUS_IS_CAP != 0 {
                        continue;
                    }

                    let after_cap = state | PREVIOUS_IS_CAP | SOLID_CAP_SEEN;
                    next[after_cap] |= so_far & solid_cap;

                    if state & HOLE_SEEN == 0 {
                        let after_hole = state | PREVIOUS_IS_CAP | HOLE_SEEN;
                        next[after_hole] |= so_far & cap_with_hole;
                    }
                }
                states = next;
            }

            // Keep boards with the hole column and at least one other cap column.
            let complete = states[HOLE_SEEN | SOLID_CAP_SEEN]
                | states[PREVIOUS_IS_CAP | HOLE_SEEN | SOLID_CAP_SEEN];
            family |= complete;
        }
        family
    }

    // ---- Rule 6 ----

    /// Rule 6 needs at least five columns, and is skipped where the earlier rules
    /// already imply it.
    ///
    /// With at most one hole, a separated cap has a solid column whose top four cells
    /// are a removable vertical I. The one exception, at cap four, has seven cells and
    /// a floor hole, and even widths reject its cell count.
    fn last_piece_rule_applies(&self) -> bool {
        let implied_by_earlier_rules = self.rows >= 4
            && self.max_holes <= 1
            && (self.max_holes == 0 || self.rows > 4 || self.cols.is_multiple_of(2));
        self.cols > 4 && !implied_by_earlier_rules
    }

    /// Rule 6: a board with separate runs at the height cap must have a last piece.
    ///
    /// One tetromino cannot fill two separate top runs, so removing the last piece
    /// leaves the board at the cap. The predecessor is then a board with no empty row
    /// below its top, and the piece was placed without a clear. The rule keeps such a
    /// board only if some tetromino can be lifted off it that way.
    fn require_last_piece<'d>(&'d self, boards: Boards<'d>) -> Boards<'d> {
        let suspects = boards & self.two_or_more_top_runs();
        let [boards, unexplained] = self.clear_suspects_with_a_last_piece(boards, suspects);
        boards & !unexplained
    }

    /// Returns the boards whose top row has at least two separate occupied runs.
    fn two_or_more_top_runs(&self) -> Boards<'_> {
        let mut left_neighbor = self.no_board();
        let mut one_run = self.no_board();
        let mut two_runs = self.no_board();
        for x in 0..self.cols {
            let cell = self.cell(x, self.rows - 1);
            let run_starts = cell & !left_neighbor;
            two_runs |= one_run & run_starts;
            one_run |= run_starts;
            left_neighbor = cell;
        }
        two_runs
    }

    /// Removes from `suspects` every board that some last piece explains.
    ///
    /// Returns `boards` and the suspects that remain. Both come back relocated, because
    /// the candidates are applied a batch at a time and the diagram is compacted after
    /// each batch. This only keeps generation fast and small: the result is the
    /// suspects minus every candidate's boards. The scan stops once no suspect is left.
    fn clear_suspects_with_a_last_piece<'d>(
        &'d self,
        boards: Boards<'d>,
        suspects: Boards<'d>,
    ) -> [Boards<'d>; 2] {
        let [mut boards, mut unexplained] = self.retain([boards, suspects]);

        let mut explained = self.no_board();
        let mut pending = 0;
        for piece in self.last_piece_candidates() {
            if unexplained.is_empty() {
                break;
            }

            explained |= self.piece_was_placed_last(&piece);
            pending += 1;

            if pending == PREDECESSOR_BATCH {
                [boards, unexplained] = self.retain([boards, unexplained & !explained]);
                explained = self.no_board();
                pending = 0;
            }
        }

        self.retain([boards, unexplained & !explained])
    }

    /// Lists every position of every tetromino orientation that fits the board.
    ///
    /// The vertical I comes first: it explains most boards with a solid cap column, so
    /// the remaining pieces usually face a much smaller set. Within an orientation,
    /// higher positions come first.
    fn last_piece_candidates(&self) -> Vec<ColumnMasks> {
        let mut vertical_i = Vec::new();
        let mut others = Vec::new();
        for piece in TetrisPiece::all() {
            for rotation in 0..piece.num_rotations() {
                let orientation = Orientation::of(piece, Rotation::ALL[usize::from(rotation)]);
                if orientation.width > self.cols || orientation.height > self.rows {
                    continue;
                }

                // A tetromino in a single column is the vertical I.
                let positions = if orientation.width == 1 {
                    &mut vertical_i
                } else {
                    &mut others
                };
                for lift in (0..=self.rows - orientation.height).rev() {
                    for shift in 0..=self.cols - orientation.width {
                        let mut cells = [0; MAX_COLS];
                        for (column, mask) in orientation.columns().iter().enumerate() {
                            cells[shift + column] = mask << lift;
                        }
                        positions.push(cells);
                    }
                }
            }
        }

        vertical_i.extend(others);
        vertical_i
    }

    /// Returns the boards that end with `piece` placed here, without a clear, on a
    /// board that had no empty row below its top.
    fn piece_was_placed_last(&self, piece: &ColumnMasks) -> Boards<'_> {
        // The piece's cells are occupied and nothing lies above them in their columns.
        let mut placed = self.every_board();
        let mut resting_cell = self.no_board();
        let mut on_floor = false;
        let mut piece_rows = 0;
        for (x, &column) in piece.iter().enumerate() {
            piece_rows |= column;
            if column == 0 {
                continue;
            }

            let lowest = column.trailing_zeros() as usize;
            on_floor |= lowest == 0;
            if lowest > 0 {
                resting_cell |= self.cell(x, lowest - 1);
            }

            for y in lowest..self.rows {
                let cell = self.cell(x, y);
                placed &= if column & (1 << y) != 0 { cell } else { !cell };
            }
        }

        // A dropped piece comes to rest on the floor or on a cell below one of its columns.
        if !on_floor {
            placed &= resting_cell;
        }

        // Each row the piece touches keeps another cell, so the predecessor has no
        // empty row there.
        for y in 0..self.rows {
            if piece_rows & (1 << y) == 0 {
                continue;
            }

            let other_columns = piece
                .iter()
                .enumerate()
                .take(self.cols)
                .filter(|&(_, &column)| column & (1 << y) == 0);
            placed &= self.any(other_columns.map(|(x, _)| self.cell(x, y)));
        }
        placed
    }
}

/// One tetromino orientation as column masks with its lowest cell in row 0.
struct Orientation {
    masks: [BackingColType; MAX_PIECE_WIDTH],
    width: usize,
    height: usize,
}

impl Orientation {
    /// Reads an orientation from the canonical engine and checks what rule 6 assumes.
    ///
    /// # Panics
    ///
    /// Panics, naming the piece and rotation, if the engine's shape breaks an assumption.
    /// See [`Orientation::from_engine_masks`]. The build script generates every table,
    /// so this stops the build.
    #[allow(
        clippy::panic,
        reason = "generation runs in the build script, where this panic stops the build"
    )]
    fn of(piece: TetrisPiece, rotation: Rotation) -> Self {
        let (engine_masks, width) = piece.shape_cols(rotation);
        let height = usize::from(piece.height(rotation));

        match Self::from_engine_masks(&engine_masks[..usize::from(width)], height) {
            Ok(orientation) => orientation,
            Err(broken_assumption) => panic!(
                "engine shape of piece {piece:?} at rotation {rotation:?}: {broken_assumption}"
            ),
        }
    }

    /// Normalizes engine column masks and checks what rule 6 assumes about a piece.
    ///
    /// # Errors
    ///
    /// Returns a description of the first broken assumption: the shape is empty or too
    /// wide, does not have [`TETROMINO_CELLS`] cells, does not span `height` rows, or
    /// has a row whose cells are not contiguous.
    fn from_engine_masks(engine_masks: &[BackingColType], height: usize) -> Result<Self, String> {
        let width = engine_masks.len();
        if !(1..=MAX_PIECE_WIDTH).contains(&width) {
            return Err(format!(
                "shape spans {width} columns, expected 1..={MAX_PIECE_WIDTH}"
            ));
        }

        // The engine stores shapes at the top of its columns; move them down to row 0.
        let lowest = engine_masks
            .iter()
            .map(|mask| mask.trailing_zeros())
            .min()
            .unwrap_or(0);
        let mut masks = [0; MAX_PIECE_WIDTH];
        for (mask, engine_mask) in masks.iter_mut().zip(engine_masks) {
            *mask = engine_mask.checked_shr(lowest).unwrap_or(0);
        }

        let cells: u32 = masks.iter().map(|mask| mask.count_ones()).sum();
        if cells != TETROMINO_CELLS {
            return Err(format!(
                "shape has {cells} cells, expected {TETROMINO_CELLS}"
            ));
        }

        let occupied_rows = masks.iter().fold(0, |rows, mask| rows | mask);
        let spanned_rows = (BackingColType::BITS - occupied_rows.leading_zeros()) as usize;
        if spanned_rows != height {
            return Err(format!(
                "shape spans {spanned_rows} rows, but the engine reports a height of {height}"
            ));
        }

        for y in 0..height {
            let row = (0..width).fold(0u16, |row, x| {
                row | u16::from((masks[x] >> y) & 1 == 1) << x
            });
            let runs = (row & !(row << 1)).count_ones();
            if runs != 1 {
                return Err(format!(
                    "row {y} of the shape has {runs} separate runs of cells, expected 1"
                ));
            }
        }

        Ok(Self {
            masks,
            width,
            height,
        })
    }

    /// Returns the masks of the columns the orientation occupies.
    fn columns(&self) -> &[BackingColType] {
        &self.masks[..self.width]
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "Test dimensions are bounded; random-word casts intentionally retain low bits."
)]
pub(crate) mod tests {
    use super::{
        CodecConfiguration, MAX_COLS, MAX_PIECE_WIDTH, Orientation, Rules, TETROMINO_CELLS,
    };
    use crate::codec::BoardCodec;
    use crate::codec::tests::{CODEC, Game, random};
    use crate::configuration::{GameDimensions, SupportedConfiguration};
    use crate::decision_table::{rank, unrank};
    use crate::error::Error;
    use crate::table_format::WideNode;
    use std::sync::LazyLock;
    use tetris_game::{
        Column, Rotation, TetrisBoard, TetrisPiece, TetrisPieceOrientation, TetrisPiecePlacement,
    };
    use tetris_game::{StandardTetris, TetrisGame, TetrisGameConfig};

    /// Exhausts the 20-cell boundary case against an independent column-mask predicate.
    #[test]
    fn isolated_cap_family_matches_all_five_column_four_row_boards() {
        let configuration = CodecConfiguration::new(5, 4, 1);
        let rules = Rules::new(configuration);
        let family = rules.isolated_cap_family().edge;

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

            let accepted = rules
                .diagram
                .borrow()
                .evaluate(family, |variable| bits & (1 << (19 - variable)) != 0);
            assert_eq!(accepted, expected, "columns={columns:?}");
            matches += u32::from(expected);
        }
        assert!(matches > 0, "the family check must not be vacuous");
    }

    /// Checks normalized engine masks against placements, including symmetric rotations.
    #[test]
    fn orientations_match_every_engine_placement() {
        for &placement in TetrisPiecePlacement::<10>::ALL_PLACEMENTS {
            let orientation = Orientation::of(placement.piece, placement.orientation.rotation);
            let mut board = TetrisBoard::<10, 20>::new();
            let result = board.apply_piece_placement(placement);
            assert_eq!(result.lines_cleared, 0);
            assert_eq!(board.count(), 4);

            let start = usize::from(placement.orientation.column.inner());
            let expected = std::array::from_fn(|x| {
                if (start..start + orientation.width).contains(&x) {
                    orientation.masks[x - start]
                } else {
                    0
                }
            });
            assert_eq!(board.as_limbs(), &expected);
        }

        // Also compare the symmetric rotations omitted from the canonical catalog.
        for piece in TetrisPiece::all() {
            for rotation in Rotation::ALL {
                let orientation = Orientation::of(piece, rotation);
                let mut board = TetrisBoard::<10, 20>::new();
                board.apply_piece_placement(TetrisPiecePlacement {
                    piece,
                    orientation: TetrisPieceOrientation {
                        rotation,
                        column: Column::new(0),
                    },
                });
                assert_eq!(&board.as_limbs()[..MAX_PIECE_WIDTH], &orientation.masks);
            }
        }
    }

    /// The widest supported board keeps the engine's placement catalog within a byte.
    #[test]
    fn placement_catalog_at_the_maximum_width_fits_a_byte() {
        assert_eq!(TetrisPiecePlacement::<{ MAX_COLS }>::NUM_PLACEMENTS, 238);
    }

    /// Each assumption of rule 6 has its own error, stated with the values involved.
    #[test]
    fn shapes_that_break_an_assumption_are_reported() {
        let error = |masks: &[u32], height| {
            Orientation::from_engine_masks(masks, height)
                .err()
                .expect("the shape breaks an assumption")
        };

        // Three cells in one column.
        assert_eq!(
            error(&[0b111], 3),
            format!("shape has 3 cells, expected {TETROMINO_CELLS}")
        );
        // Four cells spanning two rows, reported as three rows tall.
        assert_eq!(
            error(&[0b11, 0b11], 3),
            "shape spans 2 rows, but the engine reports a height of 3"
        );
        // Two cells, a gap, then two cells along the bottom row.
        assert_eq!(
            error(&[0b1, 0b1, 0, 0b11], 2),
            "row 0 of the shape has 2 separate runs of cells, expected 1"
        );
        // More columns than any tetromino spans.
        assert_eq!(
            error(&[0b1; MAX_PIECE_WIDTH + 1], 1),
            format!(
                "shape spans {} columns, expected 1..={MAX_PIECE_WIDTH}",
                MAX_PIECE_WIDTH + 1
            )
        );
    }

    /// The error for a real piece names the piece and rotation it came from.
    #[test]
    fn engine_orientations_satisfy_every_assumption() {
        for piece in TetrisPiece::all() {
            for rotation in Rotation::ALL {
                let orientation = Orientation::of(piece, rotation);
                assert!(orientation.width <= MAX_PIECE_WIDTH);
            }
        }
    }

    /// Encodes every board pictured in this module's documentation and in the README.
    ///
    /// Each picture is a 6-column board with a height cap of 4 and a hole cap of 2. Row
    /// masks are listed bottom row first; bit `x` is column `x`.
    #[test]
    fn documented_rule_examples_have_the_outcomes_shown() {
        let codec = BoardCodec::<Game<6, 20>, 4, 2>::new();
        let rejection_of = |rows: [u16; 4]| {
            codec
                .encode_rows(&rows)
                .expect_err("the example is rejected")
        };
        let is_admitted = |rows: [u16; 4]| codec.encode_rows(&rows).is_ok();

        // Rule 1: cell count.
        assert_eq!(rejection_of([0b000001, 0, 0, 0]), Error::OccupancyResidue);
        assert!(is_admitted([0b000011, 0, 0, 0]));

        // Rule 2: hole cap.
        assert_eq!(
            rejection_of([0b011111, 0b001000, 0b001111, 0]),
            Error::TooManyHoles
        );
        assert!(is_admitted([0b001111, 0b001000, 0b001110, 0]));

        // Rule 3: rows.
        assert_eq!(rejection_of([0b111111, 0b000011, 0, 0]), Error::FullRow);
        assert_eq!(
            rejection_of([0b001111, 0, 0b000011, 0]),
            Error::EmptyInternalRow
        );
        assert!(is_admitted([0b001111, 0b000011, 0, 0]));

        // Rule 4: top-row runs at the cap.
        assert_eq!(
            rejection_of([0b110111, 0b110111, 0b100010, 0b010001]),
            Error::UnsupportedTopRun
        );
        assert!(is_admitted([0b110111, 0b110111, 0b100010, 0b100001]));

        // Rule 5: the isolated-cap family.
        assert_eq!(
            rejection_of([0b001101, 0b000101, 0b000100, 0b000101]),
            Error::ImpossibleBoard
        );
        assert!(is_admitted([0b001101, 0b001101, 0b000101, 0b000101]));

        // Rule 6: a last piece.
        assert_eq!(
            rejection_of([0b000100, 0b010101, 0b000101, 0b000101]),
            Error::ImpossibleBoard
        );
        assert!(is_admitted([0b110111, 0b110001, 0b010001, 0b010001]));
    }

    /// A canonical placement applied to an empty standard board.
    struct Footprint {
        placement: TetrisPiecePlacement<{ MAX_COLS }>,
        columns: [u32; MAX_COLS],
        height: usize,
    }

    static FOOTPRINTS: LazyLock<Vec<Footprint>> = LazyLock::new(|| {
        TetrisPiecePlacement::<{ MAX_COLS }>::ALL_PLACEMENTS
            .iter()
            .copied()
            .map(|placement| {
                let mut b = TetrisBoard::<{ MAX_COLS }, { StandardTetris::ROWS }>::new();
                b.apply_piece_placement(placement);
                Footprint {
                    placement,
                    columns: b.as_limbs().to_owned(),
                    height: b.height() as usize,
                }
            })
            .collect()
    });

    /// Independent engine oracle. Tests use widths <= the engine's placement inventory.
    pub(crate) fn has_predecessor<C: TetrisGameConfig, const R: usize>(rows: &[u16; R]) -> bool
    where
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        let columns = std::array::from_fn(|x| {
            (0..R).fold(0u32, |v, y| v | (u32::from((rows[y] >> x) & 1) << y))
        });

        let target = TetrisBoard::<{ C::COLS }, { C::ROWS }>::from_limbs(columns);
        for shape in FOOTPRINTS.iter() {
            if shape.height > R
                || shape
                    .columns
                    .iter()
                    .enumerate()
                    .any(|(x, &v)| x >= C::COLS && v != 0)
            {
                continue;
            }

            for dy in 0..=R - shape.height {
                if !(0..C::COLS)
                    .all(|x| (shape.columns[x] << dy) & columns[x] == shape.columns[x] << dy)
                {
                    continue;
                }

                let mut before =
                    TetrisBoard::<{ C::COLS }, { C::ROWS }>::from_limbs(std::array::from_fn(|x| {
                        columns[x] & !(shape.columns[x] << dy)
                    }));
                let cols = before.as_limbs().to_owned();
                if (0..before.height()).any(|y| cols.iter().all(|c| c & (1 << y) == 0)) {
                    continue;
                }

                let result = before.apply_piece_placement(tetris_game::TetrisPiecePlacement {
                    piece: shape.placement.piece,
                    orientation: tetris_game::TetrisPieceOrientation {
                        rotation: shape.placement.orientation.rotation,
                        column: tetris_game::Column::new(
                            shape.placement.orientation.column.inner(),
                        ),
                    },
                });

                if result.lines_cleared == 0 && before == target {
                    return true;
                }
            }
        }

        false
    }

    /// Checks admission with independent cell scans and engine predecessor replay.
    pub(crate) fn admitted<C: TetrisGameConfig, const R: usize, const H: usize>(
        rows: &[u16; R],
    ) -> bool
    where
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        let full = (1u16 << C::COLS) - 1;
        if rows.iter().any(|&r| r & !full != 0) {
            return false;
        }

        let height = rows.iter().rposition(|&r| r != 0).map_or(0, |y| y + 1);
        if rows[..height].iter().any(|&r| r == 0 || r == full) {
            return false;
        }

        let (mut divisor, mut width) = (4, C::COLS);
        while width != 0 {
            (divisor, width) = (width, divisor % width);
        }

        if rows.iter().map(|r| r.count_ones() as usize).sum::<usize>() % divisor != 0 {
            return false;
        }

        let mut holes = 0;
        for x in 0..C::COLS {
            if let Some(top) = rows.iter().rposition(|r| r & (1 << x) != 0) {
                holes += rows[..top].iter().filter(|r| **r & (1 << x) == 0).count();
            }
        }

        if holes > H {
            return false;
        }

        if C::COLS > 4 && R >= 4 && holes == 1 {
            let columns: [u32; C::COLS] = std::array::from_fn(|x| {
                rows.iter().enumerate().fold(0, |column, (y, row)| {
                    column | (u32::from((row >> x) & 1) << y)
                })
            });
            let hole_col = columns
                .iter()
                .position(|&column| column.count_ones() < 32 - column.leading_zeros())
                .expect("one hole has a column");
            let hole_height = (32 - columns[hole_col].leading_zeros()) as usize;
            let hole_row =
                (((1u32 << hole_height) - 1) ^ columns[hole_col]).trailing_zeros() as usize;
            let mut cap_mask = 0u16;
            let mut family = hole_height == R && hole_row > 0 && hole_row + 4 >= R;
            for (x, &column) in columns.iter().enumerate() {
                let column_height = (32 - column.leading_zeros()) as usize;
                if column_height == R {
                    cap_mask |= 1 << x;
                } else {
                    family &= column_height <= hole_row;
                }
            }

            if family && cap_mask.count_ones() > 1 && cap_mask & (cap_mask << 1) == 0 {
                return false;
            }
        }

        if C::COLS >= 4 && height == R && R >= 2 {
            let mut unsupported = 0;
            let mut x = 0;
            while x < C::COLS {
                if rows[R - 1] & (1 << x) == 0 {
                    x += 1;
                    continue;
                }

                let start = x;
                let mut supported = false;
                while x < C::COLS && rows[R - 1] & (1 << x) != 0 {
                    supported |= rows[R - 2] & (1 << x) != 0;
                    x += 1;
                }

                if !supported {
                    unsupported += 1;
                    if unsupported > 1 || x - start > 3 {
                        return false;
                    }
                }
            }
        }
        !(height == R
            && R <= 28
            && C::COLS > 4
            && (rows[R - 1] & !(rows[R - 1] << 1)).count_ones() > 1
            && !has_predecessor::<C, R>(rows))
    }

    /// Checks the shared family across hole budgets using a small even-width game.
    fn closed_family<const H: usize>()
    where
        GameDimensions<Game<6, 20>, 4, H>: SupportedConfiguration,
    {
        let codec = BoardCodec::<Game<6, 20>, 4, H>::new();
        let before = [11, 0, 15, 1, 0, 0];
        let target = [11, 0, 15, 1, 3, 3];
        for columns in [before, target] {
            let board = TetrisBoard::from_limbs(columns);
            assert_eq!(codec.id_u64(&board), Err(Error::ImpossibleBoard));
        }

        // A legal final move does not establish that its predecessor is reachable.
        let action = TetrisPiecePlacement::<6>::ALL_PLACEMENTS
            .iter()
            .copied()
            .find(|p| p.piece == TetrisPiece::O && usize::from(p.orientation.column.inner()) == 4)
            .expect("O placement at column four exists");
        let mut replay = TetrisBoard::<6, 20>::from_limbs(before);
        assert_eq!(replay.apply_piece_placement(action).lines_cleared, 0);
        assert_eq!(*replay.as_limbs(), target);
    }

    #[test]
    fn closed_family_rejection_is_shared_across_hole_budgets() {
        closed_family::<1>();
        closed_family::<2>();
        closed_family::<3>();
        closed_family::<4>();
    }

    #[test]
    fn odd_width_floor_hole_still_requires_a_nonempty_predecessor() {
        let codec = BoardCodec::<Game<5, 20>, 4, 1>::new();
        let board = TetrisBoard::from_limbs([14, 0, 15, 0, 0]);
        assert_eq!(codec.id_u64(&board), Err(Error::ImpossibleBoard));

        let reachable = TetrisBoard::from_limbs([3, 3, 0, 0, 0]);
        let id = codec.id_u64(&reachable).expect("a floor O is admitted");
        assert_eq!(codec.board_from_u64(id), Ok(reachable));
    }

    /// Compares every small raw board with the independent admission oracle.
    fn exhaustive<C: TetrisGameConfig, const R: usize, const H: usize>()
    where
        GameDimensions<C, R, H>: SupportedConfiguration,
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        let codec = BoardCodec::<C, R, H>::new();
        let mut seen = vec![false; codec.len() as usize];
        for bits in 0..1u64 << (C::COLS * R) {
            let rows =
                std::array::from_fn(|y| ((bits >> (y * C::COLS)) & ((1 << C::COLS) - 1)) as u16);
            let result = codec.id_rows_u64(&rows);
            assert_eq!(result.is_ok(), admitted::<C, R, H>(&rows), "{rows:?}");

            if let Ok(id) = result {
                assert!(!seen[id as usize], "collision: {rows:?}");
                seen[id as usize] = true;
                assert_eq!(codec.rows_from_u64(id), Ok(rows));

                let b = codec
                    .board_from_u64(id)
                    .expect("valid fixture in exhaustive");
                assert_eq!(codec.id_u64(&b), Ok(id));
            }
        }

        assert!(seen.into_iter().all(|x| x));
        assert_eq!(codec.rows_from_u64(codec.len()), Err(Error::InvalidId));
    }

    #[test]
    /// Compares every small raw board with the independent admission oracle.
    fn exhaustive_small_carriers_match_engine_rule_with_dense_coverage() {
        exhaustive::<Game<2, 20>, 3, 1>();
        exhaustive::<Game<3, 20>, 3, 2>();
        exhaustive::<Game<4, 20>, 2, 1>();
        exhaustive::<Game<5, 20>, 2, 1>();
        exhaustive::<Game<5, 20>, 2, 4>();
        exhaustive::<Game<6, 20>, 2, 1>();
        exhaustive::<Game<5, 20>, 4, 1>();
    }

    /// Audits freshly built graphs for every hole cap of one odd-width board: admission
    /// matches the oracle, and IDs follow the lexicographic order of the cells.
    #[test]
    fn fresh_graphs_match_engine_admission_across_hole_caps() {
        use crate::generator::{CodecConfiguration, build_graph};

        let predicates: [fn(&[u16; 3]) -> bool; 5] = [
            admitted::<Game<5, 20>, 3, 0>,
            admitted::<Game<5, 20>, 3, 1>,
            admitted::<Game<5, 20>, 3, 2>,
            admitted::<Game<5, 20>, 3, 3>,
            admitted::<Game<5, 20>, 3, 4>,
        ];

        for (holes, admitted) in predicates.into_iter().enumerate() {
            let graph = build_graph(CodecConfiguration::new(5, 3, holes));
            let nodes: Vec<WideNode> = graph
                .nodes
                .iter()
                .map(|node| WideNode {
                    zero: node.zero,
                    one: node.one,
                    zero_count: node.zero_count,
                })
                .collect();
            let mut next_id = 0;

            // Counting upward visits boards in the codec's order: by column, top cell first.
            for code in 0u32..1 << 15 {
                let rows = std::array::from_fn(|y| {
                    (0..5).fold(0u16, |row, x| {
                        row | ((((code >> ((4 - x) * 3 + y)) & 1) as u16) << x)
                    })
                });
                let actual = rank(&nodes, graph.root, None, 15, |cell| {
                    code & (1 << (14 - cell)) != 0
                });

                if !admitted(&rows) {
                    assert_eq!(actual, None, "holes={holes}, rows={rows:?}");
                    continue;
                }
                assert_eq!(actual, Some(next_id), "holes={holes}, rows={rows:?}");

                let mut decoded = 0u32;
                unrank(&nodes, graph.root, next_id, 15, |cell, occupied| {
                    decoded |= u32::from(occupied) << (14 - cell)
                });
                assert_eq!(decoded, code, "holes={holes}, id={next_id}");
                next_id += 1;
            }

            assert_eq!(next_id, graph.board_count, "holes={holes}");
        }
    }

    #[test]
    fn engine_shapes_satisfy_the_exclusion_proof_premises() {
        for action in TetrisPiecePlacement::<10>::ALL_PLACEMENTS.iter().copied() {
            let width = action.piece.width(action.orientation.rotation);
            let mut footprint = TetrisBoard::<10, 20>::new();
            footprint.apply_piece_placement(TetrisPiecePlacement {
                orientation: tetris_game::TetrisPieceOrientation {
                    column: tetris_game::Column::new(0),
                    ..action.orientation
                },
                ..action
            });

            let columns = &footprint.as_limbs()[..usize::from(width)];
            assert_eq!(columns.iter().map(|c| c.count_ones()).sum::<u32>(), 4);

            let shift = columns
                .iter()
                .map(|c| c.trailing_zeros())
                .min()
                .expect("valid fixture in engine_shapes_satisfy_the_exclusion_proof_premises");
            let occupied = columns.iter().fold(0, |mask, c| mask | (c >> shift));
            let height = 32 - occupied.leading_zeros();
            let row = |y| {
                columns.iter().enumerate().fold(0u16, |mask, (x, c)| {
                    mask | ((((c >> shift) >> y) & 1) as u16) << x
                })
            };

            for y in 0..height {
                let mask = row(y);
                assert_eq!((mask & !(mask << 1)).count_ones(), 1);
            }

            if height > 1 {
                assert_ne!(row(height - 1) & row(height - 2), 0);
            } else {
                assert_eq!(row(0), 0b1111);
            }
        }
    }

    #[test]
    fn all_reachable_three_column_two_row_bag_states_are_admitted() {
        use std::collections::{HashSet, VecDeque};

        type Narrow = Game<3, 20>;
        let codec = BoardCodec::<Narrow, 2, 2>::new();
        let empty = TetrisBoard::<{ Narrow::COLS }, { Narrow::ROWS }>::new();
        let full_bag = u8::from(tetris_game::TetrisPieceBagState::full());
        let mut seen = HashSet::from([(empty.as_limbs().to_owned(), full_bag)]);
        let mut pending = VecDeque::from([(empty, full_bag)]);

        // Independent forward reachability: do not prune parents by codec admission
        // or hole count, which could otherwise hide an unsound carrier constraint.
        while let Some((board, bag)) = pending.pop_front() {
            for action in TetrisPiecePlacement::<3>::ALL_PLACEMENTS.iter().copied() {
                let bit = 1 << action.piece.index();
                if bag & bit == 0
                    || usize::from(action.orientation.column.inner())
                        + usize::from(action.piece.width(action.orientation.rotation))
                        > Narrow::COLS
                {
                    continue;
                }

                let mut next = board;
                next.apply_piece_placement(action);
                if next.is_lost() || next.height() > 2 {
                    continue;
                }

                if next.total_holes() <= 2 {
                    assert!(
                        codec.id_u64(&next).is_ok(),
                        "{:?}",
                        next.as_limbs().to_owned()
                    );
                }

                let remaining = if bag & !bit == 0 {
                    full_bag
                } else {
                    bag & !bit
                };

                if seen.insert((next.as_limbs().to_owned(), remaining)) {
                    pending.push_back((next, remaining));
                }
            }
        }

        assert!(seen.len() > 1);
    }

    /// Enumerates arbitrary-piece-order engine successors under the height cap.
    fn forward_closure<C: TetrisGameConfig, const R: usize, const H: usize>()
    where
        GameDimensions<C, R, H>: SupportedConfiguration,
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        use std::collections::HashSet;
        let codec = BoardCodec::<C, R, H>::new();
        let empty = TetrisBoard::<{ C::COLS }, { C::ROWS }>::new();
        let mut seen = HashSet::from([empty.as_limbs().to_owned()]);
        let mut arena = vec![(empty, usize::MAX, usize::MAX)];
        let mut head = 0;
        let mut checks = 0u64;
        let mut checked_boards = 0u64;
        let mut hole_returns = 0u64;

        // Allow every piece at every step: this contains all legal bag histories.
        // Neither the codec nor the target hole budget filters exploration.
        while head < arena.len() {
            let parent = arena[head].0;
            for (index, action) in TetrisPiecePlacement::<{ C::COLS }>::ALL_PLACEMENTS
                .iter()
                .copied()
                .enumerate()
            {
                if usize::from(action.orientation.column.inner())
                    + usize::from(action.piece.width(action.orientation.rotation))
                    > C::COLS
                {
                    continue;
                }

                let mut next = parent;
                next.apply_piece_placement(action);
                if next.is_lost() || next.height() as usize > R {
                    continue;
                }

                let fresh = seen.insert(next.as_limbs().to_owned());
                if next.total_holes() as usize <= H {
                    checks += 1;
                    hole_returns += u64::from(parent.total_holes() as usize > H);
                    if fresh {
                        checked_boards += 1;
                    }

                    let id = codec.id_u64(&next);
                    if id.is_err() {
                        let mut path = vec![index];
                        let mut node = head;
                        while arena[node].1 != usize::MAX {
                            path.push(arena[node].2);
                            node = arena[node].1;
                        }
                        path.reverse();
                        assert!(
                            id.is_ok(),
                            "false exclusion: cols={} R={R} H={H} board={:?} error={id:?} placement_indices={path:?}",
                            C::COLS,
                            next.as_limbs().to_owned()
                        );
                    }

                    assert_eq!(
                        codec.board_from_u64(id.expect("valid fixture in forward_closure")),
                        Ok(next)
                    );
                }

                if fresh {
                    arena.push((next, head, index));
                }
            }
            head += 1;
        }
        eprintln!(
            "FORWARD_CLOSURE cols={} R={R} H={H} reachable_boards={} target_boards={} target_edges={checks} hole_return_edges={hole_returns}",
            C::COLS,
            arena.len(),
            checked_boards + 1
        );
    }

    #[test]
    fn all_piece_order_forward_closures_have_no_false_exclusions() {
        forward_closure::<Game<1, 20>, 3, 2>();
        forward_closure::<Game<2, 20>, 3, 1>();
        forward_closure::<Game<3, 20>, 3, 2>();
        forward_closure::<Game<4, 20>, 3, 2>();
        forward_closure::<Game<5, 20>, 3, 2>();
        forward_closure::<Game<6, 20>, 3, 2>();
        forward_closure::<Game<7, 20>, 3, 1>();
        forward_closure::<StandardTetris, 2, 2>();
    }

    /// Samples legal bag histories while retaining parents above the target hole budget.
    fn legal_histories<C: TetrisGameConfig, const R: usize, const H: usize>()
    where
        GameDimensions<C, R, H>: SupportedConfiguration,
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        let codec = BoardCodec::<C, R, H>::new();
        let full_bag = u8::from(C::PIECE_SET);
        let mut checks = 0u64;
        let mut at_cap = 0u64;
        let mut clears = 0u64;
        let mut hole_returns = 0u64;
        let mut max_history = 0;
        let mut unique = std::collections::HashSet::new();
        for seed in [
            1,
            7,
            42,
            127,
            0xb04d_c0de,
            0xdead_beef,
            0x1234_5678,
            u64::MAX,
        ] {
            let mut state = seed;
            let mut board = TetrisBoard::<{ C::COLS }, { C::ROWS }>::new();
            let mut bag = full_bag;
            let mut history = Vec::new();
            for _ in 0..16_384 {
                let piece_bit = {
                    let draw = random(&mut state) % u64::from(bag.count_ones());
                    (0..7)
                        .filter(|p| bag & (1 << p) != 0)
                        .nth(draw as usize)
                        .expect("valid fixture in legal_histories")
                };

                let mut successors = Vec::new();
                for (index, action) in TetrisPiecePlacement::<{ C::COLS }>::ALL_PLACEMENTS
                    .iter()
                    .copied()
                    .enumerate()
                {
                    if action.piece.index() as usize != piece_bit
                        || usize::from(action.orientation.column.inner())
                            + usize::from(action.piece.width(action.orientation.rotation))
                            > C::COLS
                    {
                        continue;
                    }

                    let mut next = board;
                    let outcome = next.apply_piece_placement(action);
                    if next.is_lost() || next.height() as usize > R {
                        continue;
                    }

                    if next.total_holes() as usize <= H {
                        checks += 1;
                        at_cap += u64::from(next.height() as usize == R);
                        clears += u64::from(outcome.lines_cleared > 0);
                        hole_returns += u64::from(board.total_holes() as usize > H);
                        unique.insert(next.as_limbs().to_owned());
                        let id = codec.id_u64(&next);
                        assert!(
                            id.is_ok(),
                            "false exclusion: cols={} R={R} H={H} seed={seed} history={history:?} next_index={index} board={:?} error={id:?}",
                            C::COLS,
                            next.as_limbs().to_owned()
                        );
                        assert_eq!(
                            codec.board_from_u64(id.expect("valid fixture in legal_histories")),
                            Ok(next)
                        );
                    }
                    successors.push((next, index));
                }

                if successors.is_empty() {
                    board = TetrisBoard::<{ C::COLS }, { C::ROWS }>::new();
                    bag = full_bag;
                    history.clear();
                    continue;
                }

                // Mix unconstrained choices with low-hole choices. Both are actual
                // legal play; even the latter never filters by codec membership.
                if !random(&mut state).is_multiple_of(3) {
                    let min_holes = successors
                        .iter()
                        .map(|(b, _)| b.total_holes())
                        .min()
                        .expect("valid fixture in legal_histories");
                    successors.retain(|(b, _)| b.total_holes() == min_holes);
                }

                let (next, index) = successors[random(&mut state) as usize % successors.len()];
                history.push(index);
                max_history = max_history.max(history.len());
                board = next;
                bag &= !(1 << piece_bit);
                if bag == 0 {
                    bag = full_bag;
                }
            }
        }

        assert!(checks > 0);
        eprintln!(
            "LEGAL_HISTORIES cols={} R={R} H={H} seeds=8 steps_per_seed=16384 target_edges={checks} unique_targets={} cap_edges={at_cap} clearing_edges={clears} hole_return_edges={hole_returns} max_history={max_history}",
            C::COLS,
            unique.len()
        );
    }

    #[test]
    fn one_hole_legal_histories_have_no_false_exclusions() {
        legal_histories::<StandardTetris, 4, 1>();
        legal_histories::<StandardTetris, 5, 1>();
        legal_histories::<StandardTetris, 6, 1>();
    }

    #[test]
    fn legal_seven_bag_histories_have_no_false_exclusions() {
        legal_histories::<StandardTetris, 4, 2>();
        legal_histories::<Game<6, 20>, 4, 2>();
        legal_histories::<Game<7, 20>, 3, 1>();
        legal_histories::<StandardTetris, 20, 0>();
        legal_histories::<Game<9, 20>, 20, 0>();
    }

    #[test]
    fn three_column_line_clear_can_create_two_unsupported_top_runs() {
        type Narrow = Game<3, 20>;
        let codec = BoardCodec::<Narrow, 2, 2>::new();

        // Two full seven-bags, followed by J from the third bag. Its full
        // three-cell row clears above the history cap and leaves a cell behind.
        let actions = [
            [0, 0, 0],
            [1, 1, 2],
            [2, 0, 0],
            [5, 2, 0],
            [6, 0, 0],
            [3, 1, 1],
            [4, 0, 0],
            [1, 1, 0],
            [0, 0, 1],
            [2, 0, 0],
            [5, 2, 0],
            [4, 1, 1],
            [3, 1, 0],
            [6, 0, 0],
            [6, 2, 0],
        ];
        let mut board = TetrisBoard::<{ Narrow::COLS }, { Narrow::ROWS }>::new();
        let mut bag = tetris_game::TetrisPieceBagState::full();
        for action in actions {
            let placement = *TetrisPiecePlacement::<3>::ALL_PLACEMENTS
                .iter()
                .find(|p| {
                    [
                        p.piece.index(),
                        p.orientation.rotation.index(),
                        usize::from(p.orientation.column.inner()) as u8,
                    ] == action
                })
                .expect(
                    "valid fixture in three_column_line_clear_can_create_two_unsupported_top_runs",
                );
            assert!(bag.contains(placement.piece));
            bag.remove(placement.piece);
            if bag.empty() {
                bag = tetris_game::TetrisPieceBagState::full();
            }
            board.apply_piece_placement(placement);
            assert!(!board.is_lost());
            assert!(board.height() <= 2);

            let id = codec.id_u64(&board).expect(
                "valid fixture in three_column_line_clear_can_create_two_unsupported_top_runs",
            );
            assert_eq!(codec.board_from_u64(id), Ok(board));
        }

        assert_eq!(board.as_limbs().to_owned(), [2, 1, 2]);
        assert_eq!(board.total_holes(), 2);
        assert_eq!(codec.len(), 43);
    }

    #[test]
    fn mutations_match_independent_cell_and_engine_oracle() {
        let mut s = 0x58a1_2095;
        for _ in 0..2048 {
            let mut rows = CODEC
                .rows_from_u64(random(&mut s) % CODEC.len())
                .expect("valid fixture in mutations_match_independent_cell_and_engine_oracle");
            let bit = random(&mut s) as usize % 40;
            rows[bit / 10] ^= 1 << (bit % 10);
            assert_eq!(
                CODEC.id_rows_u64(&rows).is_ok(),
                admitted::<StandardTetris, 4, 2>(&rows),
                "{rows:?}"
            );
        }
    }

    #[test]
    fn known_impossible_family_is_intrinsically_absent() {
        for a in 0usize..10 {
            for b in 0usize..10 {
                if a.abs_diff(b) < 2 {
                    continue;
                }

                for low in 0..3 {
                    let board =
                    TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::from_limbs(
                        std::array::from_fn(|x| {
                            if x == a {
                                15
                            } else if x == b {
                                8 | (1 << low)
                            } else {
                                0
                            }
                        }),
                    );
                    assert_eq!(CODEC.id_u64(&board), Err(Error::ImpossibleBoard));
                }
            }
        }
    }

    #[test]
    fn seeded_legal_play_survives_the_filter() {
        let mut seed = 0x8013_2261;
        for _ in 0..512 {
            let mut board =
                TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::new();
            for _ in 0..32 {
                let mut choices = Vec::new();
                for p in TetrisPiecePlacement::<10>::ALL_PLACEMENTS.iter().copied() {
                    let mut next = board;
                    next.apply_piece_placement(p);
                    if !next.is_lost() && next.height() <= 4 && next.total_holes() <= 2 {
                        choices.push(next);
                    }
                }

                if choices.is_empty() {
                    break;
                }
                board = choices[random(&mut seed) as usize % choices.len()];
                let id = CODEC
                    .id_u64(&board)
                    .expect("valid fixture in seeded_legal_play_survives_the_filter");
                assert_eq!(CODEC.board_from_u64(id), Ok(board));
            }
        }
    }

    /// Keeps low boards reached through taller histories available under larger caps.
    #[test]
    fn a_low_target_after_a_higher_history_is_not_excluded_from_larger_caps() {
        let wanted = TetrisPiece::I.mask() | TetrisPiece::T.mask() | TetrisPiece::L.mask();
        let mut witness = None;
        for seed in 1..=1024 {
            let mut game = TetrisGame::<StandardTetris>::new_with_seed(seed);
            let mut played = 0;
            for _ in 0..3 {
                let piece = game.current_piece();
                let column = match piece {
                    TetrisPiece::I => 0,
                    TetrisPiece::T => 4,
                    TetrisPiece::L => 7,
                    _ => break,
                };

                let placement = TetrisPiecePlacement::<10>::ALL_PLACEMENTS
                    .iter()
                    .copied()
                    .find(|p| {
                        if p.piece != piece || p.orientation.column.inner() != column {
                            return false;
                        }

                        let width = p.piece.width(p.orientation.rotation);
                        if usize::from(width) != if piece == TetrisPiece::I { 4 } else { 3 } {
                            return false;
                        }

                        let mut footprint = TetrisBoard::<10, 20>::new();
                        footprint.apply_piece_placement(*p);
                        let start = usize::from(p.orientation.column.inner());
                        footprint.as_limbs()[start..start + usize::from(width)]
                            .iter()
                            .all(|col| col & 1 == 1)
                    })
                    .expect("piece can tile its disjoint floor interval");
                assert!(!game.apply_placement(placement).is_lost);
                assert!(game.board.height() <= 2);
                played |= piece.mask();
            }

            if played == wanted {
                witness = Some((seed, game.board));
                break;
            }
        }

        let (seed, board) = witness.expect("fixed seeds include an I/T/L first-bag prefix");
        assert_eq!(board.height(), 1);
        assert_eq!(board.count(), 2);

        let higher = BoardCodec::<StandardTetris, 2, 0>::new();
        let id = higher
            .id_u64(&board)
            .expect("legal capped-history witness encodes");
        assert_eq!(higher.board_from_u64(id), Ok(board));
        assert!(
            BoardCodec::<StandardTetris, 4, 1>::new()
                .id_u64(&board)
                .is_ok()
        );
        assert!(
            BoardCodec::<StandardTetris, 5, 1>::new()
                .id_u64(&board)
                .is_ok()
        );
        assert!(
            BoardCodec::<StandardTetris, 6, 1>::new()
                .id_u64(&board)
                .is_ok()
        );
        eprintln!("HIGHER_HISTORY_LOW_TARGET seed={seed} max_height=2 target_height=1");
    }

    /// Checks the impossible-family geometry against local engine footprints.
    fn local_engine_geometry<const R: usize>() {
        use tetris_game::{TetrisBoard, TetrisPiecePlacement};
        let mut checked = 0;
        for action in TetrisPiecePlacement::<10>::ALL_PLACEMENTS.iter().copied() {
            if usize::from(action.orientation.column.inner()) != 3 {
                continue;
            }

            let width = usize::from(action.piece.width(action.orientation.rotation));
            let mut shape =
                TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::new();
            shape.apply_piece_placement(action);
            let height = shape.height() as usize;
            let mask = shape.as_limbs().to_owned();
            for y in R - 4..R - 1 {
                for raw in 0..(y + 3).pow(width as u32) {
                    let mut raw = raw;
                    let mut cols = [0u32; 10];
                    let mut hole = 0;
                    let mut holes = 0;
                    let mut caps = 0u16;
                    for (x, col) in cols.iter_mut().enumerate().skip(3).take(width) {
                        let digit = raw % (y + 3);
                        raw /= y + 3;
                        *col = if digit <= y {
                            (1 << digit) - 1
                        } else if digit == y + 1 {
                            (1 << R) - 1
                        } else {
                            hole = x;
                            holes += 1;
                            ((1 << R) - 1) ^ (1 << y)
                        };

                        if digit > y {
                            caps |= 1 << x;
                        }
                    }

                    if holes > 1 || caps & (caps << 1) != 0 {
                        continue;
                    }
                    cols[0] = if holes == 0 {
                        ((1 << R) - 1) ^ (1 << y)
                    } else {
                        (1 << R) - 1
                    };
                    cols[9] = (1 << R) - 1;
                    let target =
                    TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::from_limbs(
                        cols,
                    );
                    for dy in 0..=R - height {
                        let cells = mask.map(|c| c << dy);
                        if !(3..3 + width).all(|x| cols[x] & cells[x] == cells[x]) {
                            continue;
                        }

                        let before = std::array::from_fn(|x| cols[x] & !cells[x]);
                        let mut replay = TetrisBoard::<
                            { StandardTetris::COLS },
                            { StandardTetris::ROWS },
                        >::from_limbs(before);
                        let result = replay.apply_piece_placement(action);
                        if result.lines_cleared != 0 || replay != target {
                            continue;
                        }

                        assert_eq!(
                            before[hole], cols[hole],
                            "hole fragment removed R={R} y={y} action={action:?}"
                        );

                        for (x, &column) in before.iter().enumerate().skip(3).take(width) {
                            if x == hole {
                                continue;
                            }

                            let h = (32 - column.leading_zeros()) as usize;
                            assert!(
                                h <= y || h == R,
                                "intermediate column created R={R} y={y} action={action:?}"
                            );
                            assert_eq!(column, (1 << h) - 1);
                        }
                        checked += 1;
                    }
                }
            }
        }

        assert!(checked > 0);
    }

    #[test]
    fn every_local_engine_footprint_preserves_the_impossible_family_geometry() {
        local_engine_geometry::<4>();
        local_engine_geometry::<5>();
        local_engine_geometry::<6>();
        local_engine_geometry::<7>();
        local_engine_geometry::<8>();
    }
}
