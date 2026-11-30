import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecReachability.bend as Reach
import ../Tetris/Game.bend as Game
import ./CodecReachability.bend as Fixture

type Pattern is Data:
  Pattern{solid: Nat, gapped: Nat, upper_hole: Nat, lower_hole: Nat}

def column(+at: Nat, +solid: Nat, gapped: Nat, holey: U32) -> U32:
  Bool.pick(U32, Nat.is_eq(at, solid), 1048575, Bool.pick(U32, Nat.is_eq(at, gapped), holey, 0))

def board(pattern: Pattern) -> Game.Board:
  Pattern{+solid, +gapped, upper, lower} = pattern
  +holey = U32.xor(1048575, U32.or(U32.shln(1, upper), U32.shln(1, lower)))
  Game.Board{column(0n, solid, gapped, holey), column(1n, solid, gapped, holey),
    column(2n, solid, gapped, holey), column(3n, solid, gapped, holey),
    column(4n, solid, gapped, holey), column(5n, solid, gapped, holey),
    column(6n, solid, gapped, holey), column(7n, solid, gapped, holey),
    column(8n, solid, gapped, holey), column(9n, solid, gapped, holey)}

def scan_if_needed(audit: Bool, board: Game.Board) -> Bool:
  match audit:
    case False{}: True{}
    case True{}: Bool.not(Reach.scan(20n, board, Game.pieces()))

def excludes(correction: Filter.Earlier) -> Bool:
  match correction:
    case Filter.Excluded{}: True{}
    case Filter.Before{_}: False{}

def verdict(ok: Bool) -> Nat:
  match ok:
    case True{}: 1n
    case False{}: 0n

def validate(+layout: Game.Board, audit: Bool) -> Nat:
  +columns = Cells.columns(layout)
  +word = Fixture.pack_columns(10n, columns)
  verdict(Bool.and(Catalog.accepts_stats(10n, 2n, Catalog.measure(columns)),
    Bool.and(excludes(Filter.earlier(200n, Filter.initial(), Filter.removed_count(Filter.initial()), word)),
      scan_if_needed(audit, layout))))

def lower_holes(remaining: Nat, +solid: Nat, +gapped: Nat, +upper: Nat, +audit: Bool) -> Nat:
  match remaining:
    case 0n: 0n
    case 1n++lower:
      Nat.add(validate(board(Pattern{solid, gapped, upper, lower}), audit), lower_holes(lower, solid, gapped, upper, audit))

def upper_holes(remaining: Nat, +solid: Nat, +gapped: Nat, +audit: Bool) -> Nat:
  match remaining:
    case 0n: 0n
    case 1n++offset:
      +upper = Nat.add(16n, offset)
      Nat.add(lower_holes(upper, solid, gapped, upper, audit), upper_holes(offset, solid, gapped, audit))

def column_pair(separated: Bool, solid: Nat, gapped: Nat, audit: Bool) -> Nat:
  match separated:
    case False{}: 0n
    case True{}: upper_holes(3n, solid, gapped, audit)

def other_columns(remaining: Nat, +solid: Nat, +audit: Bool) -> Nat:
  match remaining:
    case 0n: 0n
    case 1n++gapped:
      Nat.add(column_pair(Bool.or(Nat.is_lt(1n+solid, gapped), Nat.is_lt(1n+gapped, solid)), solid, gapped, audit),
        other_columns(gapped, solid, audit))

def solid_columns(remaining: Nat, +audit: Bool) -> Nat:
  match remaining:
    case 0n: 0n
    case 1n++solid:
      Nat.add(other_columns(10n, solid, audit), solid_columns(solid, audit))
