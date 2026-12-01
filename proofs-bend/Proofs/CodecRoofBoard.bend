import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecReachability.bend as Scan
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ../Tetris/Placement.bend as Place
import ../Tetris/Policy.bend as Move
import ../Tetris/Predecessor.bend as Actions
import ./Arithmetic.bend as A
import ./CodecRoofBand.bend as Band
import ./CodecRoofBandLaws.bend as Bounds
import ./CodecRoofBoardLaws.bend as Laws
import ./CodecRoofProfile.bend as Slice
import ./CodecRoofWindow.bend as WindowProof
import ./CodecRoofWindowLaws.bend as Window
import ./Limits.bend as Limits

def misses_equal(+head: Bool, -l: Unit -> Bool, -r: Unit -> Bool, rest: {l(Unit{}) == r(Unit{}) : Bool}) ->
  {List.any.if(l, head) == List.any.if(r, head) : Bool}:
  match head:
    case True{}: {==}
    case False{}: rest

def scan_same(~Item: Data, ~L: Data, ~R: Data, ~Ctx: Data,
  ~left: @+ctx: Ctx -> L, ~right: @+ctx: Ctx -> R,
  ~f: @+ctx: L -> @+item: Item -> Bool, ~g: @+ctx: R -> @+item: Item -> Bool,
  ~agrees: @+ctx: Ctx -> @+item: Item -> {f(left(ctx), item) == g(right(ctx), item) : Bool},
  +context: Ctx, +items: +List<Item>) ->
  {Scan.any(~Item, ~L, ~f, left(context), items) == Scan.any(~Item, ~R, ~g, right(context), items) : Bool}:
  match items:
    case Nil{}: {==}
    case Con{+head, +tail}:
      +a = f(left(context), head)
      +b = g(right(context), head)
      Equal.trans(Bool, Scan.any(~Item, ~L, ~f, left(context), items),
        List.any.if(unit => Scan.any(~Item, ~L, ~f, left(context), tail), b),
        Scan.any(~Item, ~R, ~g, right(context), items),
        Equal.cong(Bool, Bool, test => List.any.if(unit => Scan.any(~Item, ~L, ~f, left(context), tail), test),
          a, b, agrees(context, head)),
        misses_equal(b, unit => Scan.any(~Item, ~L, ~f, left(context), tail),
          unit => Scan.any(~Item, ~R, ~g, right(context), tail),
          scan_same(~Item, ~L, ~R, ~Ctx, ~left, ~right, ~f, ~g, ~agrees, context, tail)))

def empty_column() -> Window.ColumnSame<0, 0>:
  Window.Same{{==}, {==}}

def windows(+origin: Nat, +left: Game.Board, +right: Game.Board, same: Laws.BoardSame<left,right>) ->
  Window.WindowSame<Game.read_window(origin, left), Game.read_window(origin, right)>:
  match origin left right:
    case 0n Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Laws.SameBoard{a, b, c, d, _, _, _, _, _, _} = same
      Window.SameWindow{a, b, c, d}
    case 1n Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Laws.SameBoard{_, b, c, d, e, _, _, _, _, _} = same
      Window.SameWindow{b, c, d, e}
    case 2n Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Laws.SameBoard{_, _, c, d, e, f, _, _, _, _} = same
      Window.SameWindow{c, d, e, f}
    case 3n Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Laws.SameBoard{_, _, _, d, e, f, g, _, _, _} = same
      Window.SameWindow{d, e, f, g}
    case 4n Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Laws.SameBoard{_, _, _, _, e, f, g, h, _, _} = same
      Window.SameWindow{e, f, g, h}
    case 5n Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Laws.SameBoard{_, _, _, _, _, f, g, h, i, _} = same
      Window.SameWindow{f, g, h, i}
    case 6n Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Laws.SameBoard{_, _, _, _, _, _, g, h, i, j} = same
      Window.SameWindow{g, h, i, j}
    case 7n Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Laws.SameBoard{_, _, _, _, _, _, _, h, i, j} = same
      Window.SameWindow{h, i, j, empty_column()}
    case 8n Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Laws.SameBoard{_, _, _, _, _, _, _, _, i, j} = same
      Window.SameWindow{i, j, empty_column(), empty_column()}
    case 9n Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Laws.SameBoard{_, _, _, _, _, _, _, _, _, j} = same
      Window.SameWindow{j, empty_column(), empty_column(), empty_column()}
    case 10n+k Game.Board{la,lb,lc,ld,le,lf,lg,lh,li,lj} Game.Board{ra,rb,rc,rd,re,rf,rg,rh,ri,rj}:
      Window.SameWindow{empty_column(), empty_column(), empty_column(), empty_column()}

def first_limit(+window: Game.Window4, heights: Place.WindowHeights(window)) ->
  {Nat.is_le(Game.height(Roof.left_lane(window)), 20n) == True{} : Bool}:
  match window:
    case Game.Window4{a,b,c,d}:
      (top, _, _, _) = heights
      top

type BoardInputs is Data:
  BoardInputs{left: Game.Board, right: Game.Board, live: {Game.is_lost(left) == False{} : Bool}, summaries: Laws.BoardSame<left,right>}

def get_left(+pair: BoardInputs) -> Game.Board:
  BoardInputs{left, right, live, summaries} = pair
  left

def get_right(+pair: BoardInputs) -> Game.Board:
  BoardInputs{left, right, live, summaries} = pair
  right

type AtPiece is Data:
  AtPiece{pair: BoardInputs, piece: Game.Piece}

def left_query(+at: AtPiece) -> Roof.Query:
  AtPiece{pair, piece} = at
  Roof.Query{get_left(pair), piece}

def right_query(+at: AtPiece) -> Roof.Query:
  AtPiece{pair, piece} = at
  Roof.Query{get_right(pair), piece}

def move_same(+at: AtPiece, +attempt: Move.AtlasMove) ->
  {Roof.at_move(left_query(at), attempt) == Roof.at_move(right_query(at), attempt) : Bool}:
  match at attempt:
    case AtPiece{BoardInputs{+left, +right, live, summaries}, piece} Move.AtlasMove{rotation, +origin}:
      Window.codec_roof_five_cell_candidate(Game.read_window(origin, left), Game.read_window(origin, right), piece, rotation,
        first_limit(Game.read_window(origin, left), Limits.window_of_live(origin, left, live)), windows(origin, left, right, summaries))

def piece_same(+pair: BoardInputs, +piece: Game.Piece) ->
  {Roof.at_piece(get_left(pair), piece) == Roof.at_piece(get_right(pair), piece) : Bool}:
  scan_same(~Move.AtlasMove, ~Roof.Query, ~Roof.Query, ~AtPiece, ~left_query, ~right_query,
    ~Roof.at_move, ~Roof.at_move, ~move_same, AtPiece{pair, piece}, Actions.actions(piece))

def scan(+board: Game.Board,catalog: +List<Game.Piece>) -> Bool:
  Scan.any(~Game.Piece,~Game.Board,~Roof.at_piece,board,catalog)

def moves_same(+pair: BoardInputs,catalog: +List<Game.Piece>) ->
  {scan(get_left(pair),catalog) == scan(get_right(pair),catalog) : Bool}:
  scan_same(~Game.Piece, ~Game.Board, ~Game.Board, ~BoardInputs, ~get_left, ~get_right,
    ~Roof.at_piece, ~Roof.at_piece, ~piece_same, pair, catalog)

def same_ceiling(+left: U32, +right: U32, same: Window.ColumnSame<left,right>,
  within: {Nat.is_le(Game.height(left), 20n) == True{} : Bool}) ->
  {Cells.cell(left, 19n) == Cells.cell(right, 19n) : Bool}:
  Window.Same{height, upper} = same
  Slice.same_at(left, right, Bounds.cut(left), 19n, upper,
    A.le_trans(Bounds.cut(left), 15n, 19n, Band.sub_fixed(5n, Game.height(left), 20n, within), {==}))

def row_cons(+a: Bool, +b: Bool, +left: +List<Bool>, +right: +List<Bool>, h: {a == b : Bool}, t: {left == right : +List<Bool>}) ->
  {Con{a,left} == Con{b,right} : +List<Bool>}:
  Equal.trans(+List<Bool>, Con{a,left}, Con{b,left}, Con{b,right},
    Equal.cong(Bool, +List<Bool>, bit => Con{bit,left}, a, b, h),
    Equal.cong(+List<Bool>, +List<Bool>, rest => Con{b,rest}, left, right, t))

def ceiling_row(+left: Game.Board, +right: Game.Board,
  summaries: Laws.BoardSame<left,right>, heights: Place.Heights(left)) ->
  {Cells.row_observation(left, 19n) == Cells.row_observation(right, 19n) : +List<Bool>}:
  match left right:
    case Game.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} Game.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y}:
      Laws.SameBoard{ap,bq,cr,ds,et,fu,gv,hw,ix,jy} = summaries
      (ha,hb,hc,hd,he,hf,hg,hh,hi,hj) = heights
      row_cons(Cells.cell(a, 19n), Cells.cell(p, 19n), [Cells.cell(b, 19n), Cells.cell(c, 19n), Cells.cell(d, 19n), Cells.cell(e, 19n), Cells.cell(f, 19n), Cells.cell(g, 19n), Cells.cell(h, 19n), Cells.cell(i, 19n), Cells.cell(j, 19n)], [Cells.cell(q, 19n), Cells.cell(r, 19n), Cells.cell(s, 19n), Cells.cell(t, 19n), Cells.cell(u, 19n), Cells.cell(v, 19n), Cells.cell(w, 19n), Cells.cell(x, 19n), Cells.cell(y, 19n)],
        same_ceiling(a, p, ap, ha),
        row_cons(Cells.cell(b, 19n), Cells.cell(q, 19n), [Cells.cell(c, 19n), Cells.cell(d, 19n), Cells.cell(e, 19n), Cells.cell(f, 19n), Cells.cell(g, 19n), Cells.cell(h, 19n), Cells.cell(i, 19n), Cells.cell(j, 19n)], [Cells.cell(r, 19n), Cells.cell(s, 19n), Cells.cell(t, 19n), Cells.cell(u, 19n), Cells.cell(v, 19n), Cells.cell(w, 19n), Cells.cell(x, 19n), Cells.cell(y, 19n)],
          same_ceiling(b, q, bq, hb),
          row_cons(Cells.cell(c, 19n), Cells.cell(r, 19n), [Cells.cell(d, 19n), Cells.cell(e, 19n), Cells.cell(f, 19n), Cells.cell(g, 19n), Cells.cell(h, 19n), Cells.cell(i, 19n), Cells.cell(j, 19n)], [Cells.cell(s, 19n), Cells.cell(t, 19n), Cells.cell(u, 19n), Cells.cell(v, 19n), Cells.cell(w, 19n), Cells.cell(x, 19n), Cells.cell(y, 19n)],
            same_ceiling(c, r, cr, hc),
            row_cons(Cells.cell(d, 19n), Cells.cell(s, 19n), [Cells.cell(e, 19n), Cells.cell(f, 19n), Cells.cell(g, 19n), Cells.cell(h, 19n), Cells.cell(i, 19n), Cells.cell(j, 19n)], [Cells.cell(t, 19n), Cells.cell(u, 19n), Cells.cell(v, 19n), Cells.cell(w, 19n), Cells.cell(x, 19n), Cells.cell(y, 19n)],
              same_ceiling(d, s, ds, hd),
              row_cons(Cells.cell(e, 19n), Cells.cell(t, 19n), [Cells.cell(f, 19n), Cells.cell(g, 19n), Cells.cell(h, 19n), Cells.cell(i, 19n), Cells.cell(j, 19n)], [Cells.cell(u, 19n), Cells.cell(v, 19n), Cells.cell(w, 19n), Cells.cell(x, 19n), Cells.cell(y, 19n)],
                same_ceiling(e, t, et, he),
                row_cons(Cells.cell(f, 19n), Cells.cell(u, 19n), [Cells.cell(g, 19n), Cells.cell(h, 19n), Cells.cell(i, 19n), Cells.cell(j, 19n)], [Cells.cell(v, 19n), Cells.cell(w, 19n), Cells.cell(x, 19n), Cells.cell(y, 19n)],
                  same_ceiling(f, u, fu, hf),
                  row_cons(Cells.cell(g, 19n), Cells.cell(v, 19n), [Cells.cell(h, 19n), Cells.cell(i, 19n), Cells.cell(j, 19n)], [Cells.cell(w, 19n), Cells.cell(x, 19n), Cells.cell(y, 19n)],
                    same_ceiling(g, v, gv, hg),
                    row_cons(Cells.cell(h, 19n), Cells.cell(w, 19n), [Cells.cell(i, 19n), Cells.cell(j, 19n)], [Cells.cell(x, 19n), Cells.cell(y, 19n)],
                      same_ceiling(h, w, hw, hh),
                      row_cons(Cells.cell(i, 19n), Cells.cell(x, 19n), [Cells.cell(j, 19n)], [Cells.cell(y, 19n)],
                        same_ceiling(i, x, ix, hi),
                        row_cons(Cells.cell(j, 19n), Cells.cell(y, 19n), [], [],
                          same_ceiling(j, y, jy, hj),
                          {==}))))))))))

def excluded_in_same(+left: Game.Board,+right: Game.Board,+live: {Game.is_lost(left) == False{} : Bool},
  +same: Laws.BoardSame<left,right>,+catalog: +List<Game.Piece>) ->
  {Bool.and(Roof.gapped(left),Bool.not(scan(left,catalog))) == Bool.and(Roof.gapped(right),Bool.not(scan(right,catalog))) : Bool}:
  +lg = Roof.gapped(left)
  +rg = Roof.gapped(right)
  +lm = scan(left,catalog)
  +rm = scan(right,catalog)
  WindowProof.and_same(lg,Bool.not(lm),rg,Bool.not(rm),
    Equal.cong(+List<Bool>,Bool,row => Bool.not(Cells.row_at_most_one_run(row)),Cells.row_observation(left,19n),
      Cells.row_observation(right,19n),ceiling_row(left,right,same,Limits.of_board(left,live))),
    Equal.cong(Bool,Bool,Bool.not,lm,rm,moves_same(BoardInputs{left,right,live,same},catalog)))

def Laws.codec_roof_five_cell_board(left,right,live,same):
  excluded_in_same(left,right,live,same,Game.pieces())
