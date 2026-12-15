//! The boards a configuration admits, expressed as one Boolean function of its cells.
//!
//! A board is admitted when it passes every rule below. Each rule is a necessary
//! condition for a board to arise in play that never exceeds the height cap after a
//! clear, so the rules never exclude such a board. They do not prove reachability.
//!
//! 1. The occupied-cell count is a multiple of `gcd(4, columns)`.
//! 2. The board has at most `max_holes` holes.
//! 3. No row is full, and no empty row lies below an occupied row.
//! 4. At the height cap, at most one run of top-row cells lacks support, and that run
//!    has at most three cells.
//! 5. The board is not in the isolated-cap family, which no legal move can enter.
//! 6. A board with two or more separate runs at the height cap is the result of placing
//!    some tetromino without clearing a row.
//!
//! Rules 4 to 6 apply only on the widths, caps and hole caps where they are sound and
//! not already implied; each function states its conditions.
//!
//! ```text
//!     #  occupied      .  empty      o  the last piece      height cap of 4 in each picture
//!
//!     rule 2: a hole            rule 3: a full row         rule 3: a floating row
//!     . . . .                   . . . .                    . . . .
//!     # # # .                   . . . .                    # . . #
//!     . # # .  <- empty cell    # # # #  <- should have    . . . .  <- empty row below
//!     # # # .     under a cell  # . # #     been cleared   # # . #     an occupied row
//!
//!     rule 4: two unsupported top runs
//!     # . . . # .     The top row has two runs, in columns 0 and 4. Neither has a
//!     . # . . . #     cell directly below it. A piece that ends at the cap can
//!     # # # . # #     leave one such run of at most three cells, never two.
//!     # # # . # #
//!
//!     rule 5: the isolated-cap family
//!     # . # . . .     Columns 0 and 2 reach the cap and are not adjacent.
//!     . . # . . .     Column 0 holds the board's only hole, above the floor.
//!     # . # . . .     Every other column is solid and no taller than the hole's row.
//!     # . # # . .     Lifting any last piece off leaves a board of the same family.
//!
//!     rule 6: separate runs at the cap need a last piece
//!     o . . . # .     The top row has two runs, so one piece cannot have made both.
//!     o . . . # .     Some tetromino must lift off and leave no empty row. Here the
//!     o . . . # #     vertical I marked o can: it stands on the floor and every row
//!     o # # . # #     keeps another cell. This board is admitted.
//! ```
//!
//! Each rule is a function that narrows the set of boards, applied in order:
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

use super::codec_configuration::CodecConfiguration;
use super::decision_diagram::{DecisionDiagram, Edge, FALSE, TRUE, not};
use crate::limits::{MAX_COLS, maximum_holes, occupancy_modulus};
use anyhow::{Context, Result, ensure};
use tetris_game::{Rotation, TetrisPiece};

/// Number of cells in a tetromino.
const TETROMINO_CELLS: u32 = 4;
/// Most columns a tetromino orientation spans.
const MAX_PIECE_WIDTH: usize = 4;

/// Number of last-piece predicates combined before they are applied and the diagram is
/// compacted. Applying them in batches intersects the large board set less often.
const PREDECESSOR_BATCH: usize = 16;

/// Builds the function that accepts exactly the boards `configuration` admits.
///
/// # Errors
///
/// Returns an error if a piece shape of the canonical engine breaks an assumption that
/// rule 6 relies on.
pub(crate) fn admitted_boards(
    configuration: CodecConfiguration,
) -> Result<(DecisionDiagram, Edge)> {
    let mut rules = Rules {
        diagram: DecisionDiagram::new(configuration.cols * configuration.rows),
        cols: configuration.cols,
        rows: configuration.rows,
        max_holes: configuration.max_holes,
    };
    let boards = rules.admitted_boards()?;
    Ok((rules.diagram, boards))
}

/// A piece's cells as one bit mask per board column, bit `y` for row `y`.
type ColumnMasks = [u32; MAX_COLS];

struct Rules {
    diagram: DecisionDiagram,
    cols: usize,
    rows: usize,
    max_holes: usize,
}

impl Rules {
    /// Applies every rule and returns the admitted boards in a compacted diagram.
    fn admitted_boards(&mut self) -> Result<Edge> {
        let mut boards = self.boards_with_valid_occupancy();
        boards = self.limit_holes(boards);
        boards = self.reject_full_and_floating_rows(boards);
        boards = self.reject_unsupported_top_runs(boards);
        boards = self.reject_isolated_cap_family(boards);
        boards = self.require_last_piece(boards)?;

        let [boards] = self.diagram.retain([boards]);
        Ok(boards)
    }

    /// Returns the function "cell (`x`, `y`) is occupied", with `y` counted from the floor.
    ///
    /// Cells are ordered by column, and within a column from the top down. This order is
    /// the order of decisions in the table, and therefore the order of board IDs.
    fn cell(&mut self, x: usize, y: usize) -> Edge {
        self.diagram.variable(x * self.rows + self.rows - 1 - y)
    }

    /// Returns the function "every cell of row `y` is occupied".
    fn row_is_full(&mut self, y: usize) -> Edge {
        let mut full = TRUE;
        for x in 0..self.cols {
            let cell = self.cell(x, y);
            full = self.diagram.and(full, cell);
        }
        full
    }

    /// Returns the function "some cell of row `y` is occupied".
    fn row_is_occupied(&mut self, y: usize) -> Edge {
        let mut occupied = FALSE;
        for x in 0..self.cols {
            let cell = self.cell(x, y);
            occupied = self.diagram.or(occupied, cell);
        }
        occupied
    }

    /// Returns the function "column `x` holds exactly the cells in `mask`".
    fn column_equals(&mut self, x: usize, mask: u32) -> Edge {
        let mut matches = TRUE;
        for y in 0..self.rows {
            let cell = self.cell(x, y);
            let wanted = if mask & (1 << y) == 0 {
                not(cell)
            } else {
                cell
            };
            matches = self.diagram.and(matches, wanted);
        }
        matches
    }

    /// Rule 1: accepts boards whose cell count is a multiple of the occupancy modulus.
    ///
    /// A tetromino adds four cells and a cleared row removes `cols`, so the count stays
    /// a multiple of `gcd(4, cols)`.
    fn boards_with_valid_occupancy(&mut self) -> Edge {
        let modulus = occupancy_modulus(self.cols);

        // `residues[r]` accepts the later cells when they hold `r` cells modulo `modulus`.
        let mut residues = [FALSE; 4];
        residues[0] = TRUE;
        for variable in (0..self.cols * self.rows).rev() {
            let later = residues;
            for residue in 0..modulus {
                let with_empty_cell = later[residue];
                let with_occupied_cell = later[(residue + modulus - 1) % modulus];
                residues[residue] =
                    self.diagram
                        .decide(variable, with_empty_cell, with_occupied_cell);
            }
        }
        residues[0]
    }

    /// Rule 2: rejects boards with more than `max_holes` holes.
    ///
    /// A hole is an empty cell with an occupied cell above it in the same column.
    fn limit_holes(&mut self, boards: Edge) -> Edge {
        // Every board fits a cap that the geometry cannot exceed.
        if self.max_holes >= maximum_holes(self.cols, self.rows) {
            return boards;
        }

        // `at_least[n]` accepts boards with at least `n` holes among the cells seen so far.
        let mut at_least = vec![FALSE; self.max_holes + 2];
        at_least[0] = TRUE;
        for x in 0..self.cols {
            for y in 0..self.rows - 1 {
                let mut occupied_above = FALSE;
                for above in y + 1..self.rows {
                    let cell = self.cell(x, above);
                    occupied_above = self.diagram.or(occupied_above, cell);
                }
                let cell = self.cell(x, y);
                let is_hole = self.diagram.and(occupied_above, not(cell));

                // Update from the highest count down so this hole is counted once.
                for holes in (1..=self.max_holes + 1).rev() {
                    let one_more = self.diagram.and(is_hole, at_least[holes - 1]);
                    at_least[holes] = self.diagram.or(at_least[holes], one_more);
                }
            }
        }

        let too_many = at_least[self.max_holes + 1];
        self.diagram.and(boards, not(too_many))
    }

    /// Rule 3: rejects uncleared full rows and empty rows below occupied rows.
    fn reject_full_and_floating_rows(&mut self, mut boards: Edge) -> Edge {
        // Without holes every column is solid, so a full row or a gap between rows
        // always shows up in the bottom row.
        let checked_rows = if self.max_holes == 0 { 1 } else { self.rows };
        for y in 0..checked_rows {
            let full = self.row_is_full(y);
            boards = self.diagram.and(boards, not(full));

            if y > 0 {
                let occupied = self.row_is_occupied(y);
                let below_is_occupied = self.row_is_occupied(y - 1);
                let rests_on_a_row = self.diagram.or(not(occupied), below_is_occupied);
                boards = self.diagram.and(boards, rests_on_a_row);
            }
        }
        boards
    }

    /// Rule 4: at the height cap, rejects a second unsupported top run and any
    /// unsupported top run longer than three cells.
    ///
    /// A top run is unsupported when no cell directly below it is occupied. A piece
    /// that ends at the cap can leave at most one such run, at most three cells wide.
    ///
    /// The rule applies from width four and with at least two holes allowed. At width
    /// three a full L or J row above the cap can clear and leave a second unsupported
    /// cell. Each unsupported cell needs its own hole, so one hole cannot break the rule.
    fn reject_unsupported_top_runs(&mut self, boards: Edge) -> Edge {
        if self.cols < 4 || self.max_holes <= 1 {
            return boards;
        }

        let top = self.rows - 1;
        let mut one_short_run = FALSE;
        let mut two_short_runs = FALSE;
        let mut long_run = FALSE;
        for start in 0..self.cols {
            // Every cell of an unsupported run sits above a distinct hole.
            let longest_end = if self.max_holes < self.cols - start {
                start + self.max_holes
            } else {
                self.cols
            };

            for end in start + 1..=longest_end {
                // Accept boards whose top row has a maximal run exactly at `start..end`
                // with nothing occupied directly below it.
                let mut run = TRUE;
                let mut supported = FALSE;
                for x in start..end {
                    let top_cell = self.cell(x, top);
                    run = self.diagram.and(run, top_cell);
                    let cell_below = self.cell(x, top - 1);
                    supported = self.diagram.or(supported, cell_below);
                }
                if start > 0 {
                    let left_neighbor = self.cell(start - 1, top);
                    run = self.diagram.and(run, not(left_neighbor));
                }
                if end < self.cols {
                    let right_neighbor = self.cell(end, top);
                    run = self.diagram.and(run, not(right_neighbor));
                }
                let unsupported_run = self.diagram.and(run, not(supported));

                if end - start > 3 {
                    long_run = self.diagram.or(long_run, unsupported_run);
                } else {
                    let second = self.diagram.and(one_short_run, unsupported_run);
                    two_short_runs = self.diagram.or(two_short_runs, second);
                    one_short_run = self.diagram.or(one_short_run, unsupported_run);
                }
            }
        }

        let boards = self.diagram.and(boards, not(long_run));
        self.diagram.and(boards, not(two_short_runs))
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
    fn reject_isolated_cap_family(&mut self, boards: Edge) -> Edge {
        if self.cols <= 4 || self.rows < 4 || self.max_holes == 0 {
            return boards;
        }

        let [boards] = self.diagram.retain([boards]);
        let family = self.isolated_cap_family();
        let boards = self.diagram.and(boards, not(family));
        let [boards] = self.diagram.retain([boards]);
        boards
    }

    /// Returns the function that accepts exactly the isolated-cap family.
    fn isolated_cap_family(&mut self) -> Edge {
        // What a scan over the columns has seen so far, as three independent flags.
        const PREVIOUS_IS_CAP: usize = 1;
        const HOLE_SEEN: usize = 2;
        const SOLID_CAP_SEEN: usize = 4;
        const STATES: usize = 8;

        let full_column = (1 << self.rows) - 1;
        let lowest_hole_row = if self.rows > 5 { self.rows - 4 } else { 1 };

        let mut family = FALSE;
        for hole_row in lowest_hole_row..self.rows - 1 {
            let mut states = [FALSE; STATES];
            states[0] = TRUE;
            for x in 0..self.cols {
                // The three shapes a column may take for this hole row.
                let mut low_solid = FALSE;
                for height in 0..=hole_row {
                    let column = self.column_equals(x, (1 << height) - 1);
                    low_solid = self.diagram.or(low_solid, column);
                }
                let solid_cap = self.column_equals(x, full_column);
                let cap_with_hole = self.column_equals(x, full_column ^ (1 << hole_row));

                let mut next = [FALSE; STATES];
                for (state, &boards) in states.iter().enumerate() {
                    if boards == FALSE {
                        continue;
                    }

                    let after_low = state & !PREVIOUS_IS_CAP;
                    let extended = self.diagram.and(boards, low_solid);
                    next[after_low] = self.diagram.or(next[after_low], extended);

                    // Cap columns may not be adjacent.
                    if state & PREVIOUS_IS_CAP != 0 {
                        continue;
                    }

                    let after_cap = state | PREVIOUS_IS_CAP | SOLID_CAP_SEEN;
                    let extended = self.diagram.and(boards, solid_cap);
                    next[after_cap] = self.diagram.or(next[after_cap], extended);

                    if state & HOLE_SEEN == 0 {
                        let after_hole = state | PREVIOUS_IS_CAP | HOLE_SEEN;
                        let extended = self.diagram.and(boards, cap_with_hole);
                        next[after_hole] = self.diagram.or(next[after_hole], extended);
                    }
                }
                states = next;
            }

            // Keep boards with the hole column and at least one other cap column.
            let complete = self.diagram.or(
                states[HOLE_SEEN | SOLID_CAP_SEEN],
                states[PREVIOUS_IS_CAP | HOLE_SEEN | SOLID_CAP_SEEN],
            );
            family = self.diagram.or(family, complete);
        }
        family
    }

    /// Rule 6: a board with separate runs at the height cap must have a last piece.
    ///
    /// One tetromino cannot fill two separate top runs, so removing the last piece
    /// leaves the board at the cap. The predecessor is then a board with no empty row
    /// below its top, and the piece was placed without a clear. The rule keeps such a
    /// board only if some tetromino can be lifted off it that way.
    ///
    /// The rule needs at least five columns. It is skipped where the earlier rules
    /// already imply it: with at most one hole, a separated cap has a solid column whose
    /// top four cells are a removable vertical I. The one exception, at cap four, has
    /// seven cells and a floor hole, and even widths reject its cell count.
    fn require_last_piece(&mut self, boards: Edge) -> Result<Edge> {
        let implied_by_earlier_rules = self.rows >= 4
            && self.max_holes <= 1
            && (self.max_holes == 0 || self.rows > 4 || self.cols.is_multiple_of(2));
        if self.cols <= 4 || implied_by_earlier_rules {
            return Ok(boards);
        }

        // Start by suspecting every board with two or more separate top runs.
        let separated = self.two_or_more_top_runs();
        let unexplained = self.diagram.and(boards, separated);
        let [mut boards, mut unexplained] = self.diagram.retain([boards, unexplained]);

        // Clear the suspicion of every board some last piece explains.
        let mut explained = FALSE;
        let mut pending = 0;
        for piece in self.last_piece_candidates()? {
            if unexplained == FALSE {
                break;
            }

            let removable = self.piece_was_placed_last(&piece);
            explained = self.diagram.or(explained, removable);
            pending += 1;

            if pending == PREDECESSOR_BATCH {
                unexplained = self.diagram.and(unexplained, not(explained));
                [boards, unexplained] = self.diagram.retain([boards, unexplained]);
                explained = FALSE;
                pending = 0;
            }
        }

        unexplained = self.diagram.and(unexplained, not(explained));
        [boards, unexplained] = self.diagram.retain([boards, unexplained]);
        Ok(self.diagram.and(boards, not(unexplained)))
    }

    /// Returns the function "the top row has at least two separate occupied runs".
    fn two_or_more_top_runs(&mut self) -> Edge {
        let mut left_neighbor = FALSE;
        let mut one_run = FALSE;
        let mut two_runs = FALSE;
        for x in 0..self.cols {
            let cell = self.cell(x, self.rows - 1);
            let run_starts = self.diagram.and(cell, not(left_neighbor));
            let second_run = self.diagram.and(one_run, run_starts);
            two_runs = self.diagram.or(two_runs, second_run);
            one_run = self.diagram.or(one_run, run_starts);
            left_neighbor = cell;
        }
        two_runs
    }

    /// Lists every position of every tetromino orientation that fits the board.
    ///
    /// The vertical I comes first: it explains most boards with a solid cap column, so
    /// the remaining pieces usually face a much smaller set. Within an orientation,
    /// higher positions come first.
    fn last_piece_candidates(&self) -> Result<Vec<ColumnMasks>> {
        let mut vertical_i = Vec::new();
        let mut others = Vec::new();
        for piece in TetrisPiece::all() {
            for rotation in 0..piece.num_rotations() {
                let orientation = Orientation::of(piece, Rotation::ALL[usize::from(rotation)])?;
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
        Ok(vertical_i)
    }

    /// Returns the function "the board ends with `piece` placed here, without a clear,
    /// on a board that had no empty row below its top".
    fn piece_was_placed_last(&mut self, piece: &ColumnMasks) -> Edge {
        // The piece's cells are occupied and nothing lies above them in their columns.
        let mut placed = TRUE;
        let mut resting_cell = FALSE;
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
                let cell_below = self.cell(x, lowest - 1);
                resting_cell = self.diagram.or(resting_cell, cell_below);
            }

            for y in lowest..self.rows {
                let cell = self.cell(x, y);
                let wanted = if column & (1 << y) != 0 {
                    cell
                } else {
                    not(cell)
                };
                placed = self.diagram.and(placed, wanted);
            }
        }

        // A dropped piece comes to rest on the floor or on a cell below one of its columns.
        if !on_floor {
            placed = self.diagram.and(placed, resting_cell);
        }

        // Each row the piece touches keeps another cell, so the predecessor has no
        // empty row there.
        for y in 0..self.rows {
            if piece_rows & (1 << y) == 0 {
                continue;
            }

            let mut other_cell = FALSE;
            for (x, &column) in piece.iter().enumerate().take(self.cols) {
                if column & (1 << y) == 0 {
                    let cell = self.cell(x, y);
                    other_cell = self.diagram.or(other_cell, cell);
                }
            }
            placed = self.diagram.and(placed, other_cell);
        }
        placed
    }
}

/// One tetromino orientation as column masks with its lowest cell in row 0.
struct Orientation {
    masks: [u32; MAX_PIECE_WIDTH],
    width: usize,
    height: usize,
}

impl Orientation {
    /// Reads an orientation from the canonical engine.
    ///
    /// # Errors
    ///
    /// Returns an error naming the piece and rotation if the engine's shape breaks an
    /// assumption of rule 6. See [`Orientation::from_engine_masks`].
    fn of(piece: TetrisPiece, rotation: Rotation) -> Result<Self> {
        let (engine_masks, width) = piece.shape_cols(rotation);
        let height = usize::from(piece.height(rotation));

        Self::from_engine_masks(&engine_masks[..usize::from(width)], height)
            .with_context(|| format!("engine shape of piece {piece:?} at rotation {rotation:?}"))
    }

    /// Normalizes engine column masks and checks what rule 6 assumes about a piece.
    ///
    /// # Errors
    ///
    /// Returns an error if the shape is empty or too wide, does not have
    /// [`TETROMINO_CELLS`] cells, does not span `height` rows, or has a row whose cells
    /// are not contiguous.
    fn from_engine_masks(engine_masks: &[u32], height: usize) -> Result<Self> {
        let width = engine_masks.len();
        ensure!(
            (1..=MAX_PIECE_WIDTH).contains(&width),
            "shape spans {width} columns, expected 1..={MAX_PIECE_WIDTH}"
        );

        // The engine stores shapes at the top of its columns; move them down to row 0.
        let lowest = engine_masks
            .iter()
            .map(|mask| mask.trailing_zeros())
            .min()
            .context("shape has no columns")?;
        let mut masks = [0; MAX_PIECE_WIDTH];
        for (mask, engine_mask) in masks.iter_mut().zip(engine_masks) {
            *mask = engine_mask.checked_shr(lowest).unwrap_or(0);
        }

        let cells: u32 = masks.iter().map(|mask| mask.count_ones()).sum();
        ensure!(
            cells == TETROMINO_CELLS,
            "shape has {cells} cells, expected {TETROMINO_CELLS}"
        );

        let occupied_rows = masks.iter().fold(0, |rows, mask| rows | mask);
        let spanned_rows = (u32::BITS - occupied_rows.leading_zeros()) as usize;
        ensure!(
            spanned_rows == height,
            "shape spans {spanned_rows} rows, but the engine reports a height of {height}"
        );

        for y in 0..height {
            let row = (0..width).fold(0u16, |row, x| {
                row | u16::from((masks[x] >> y) & 1 == 1) << x
            });
            let runs = (row & !(row << 1)).count_ones();
            ensure!(
                runs == 1,
                "row {y} of the shape has {runs} separate runs of cells, expected 1"
            );
        }

        Ok(Self {
            masks,
            width,
            height,
        })
    }

    /// Returns the masks of the columns the orientation occupies.
    fn columns(&self) -> &[u32] {
        &self.masks[..self.width]
    }
}

#[cfg(test)]
mod tests {
    use super::{CodecConfiguration, MAX_PIECE_WIDTH, Orientation, Rules, TETROMINO_CELLS};
    use crate::generator::decision_diagram::DecisionDiagram;
    use tetris_game::{
        Column, Rotation, TetrisBoard, TetrisPiece, TetrisPieceOrientation, TetrisPiecePlacement,
    };

    /// Exhausts the 20-cell boundary case against an independent column-mask predicate.
    #[test]
    fn isolated_cap_family_matches_all_five_column_four_row_boards() {
        let configuration = CodecConfiguration::new(5, 4, 1);
        let mut rules = Rules {
            diagram: DecisionDiagram::new(20),
            cols: configuration.cols,
            rows: configuration.rows,
            max_holes: configuration.max_holes,
        };
        let family = rules.isolated_cap_family();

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
            let orientation = Orientation::of(placement.piece, placement.orientation.rotation)
                .expect("engine shapes satisfy the rule's assumptions");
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
                let orientation = Orientation::of(piece, rotation)
                    .expect("engine shapes satisfy the rule's assumptions");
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
        assert_eq!(
            TetrisPiecePlacement::<{ crate::limits::MAX_COLS }>::NUM_PLACEMENTS,
            238
        );
    }

    /// Each assumption of rule 6 has its own error, stated with the values involved.
    #[test]
    fn shapes_that_break_an_assumption_are_reported() {
        let error = |masks: &[u32], height| {
            Orientation::from_engine_masks(masks, height)
                .err()
                .expect("the shape breaks an assumption")
                .to_string()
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
                let orientation = Orientation::of(piece, rotation)
                    .expect("engine shapes satisfy the rule's assumptions");
                assert!(orientation.width <= MAX_PIECE_WIDTH);
            }
        }
    }
}
