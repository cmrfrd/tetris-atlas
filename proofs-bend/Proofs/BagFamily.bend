import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as Cells
import ../Tetris/Placement.bend as Place
import ./BagFamilyLaws.bend as Laws
import ./Equality.bend as Eq
import ./Policy.bend as Logic
import ./Arithmetic.bend as A

def distances(+shape: U32, +left: U32, +right: U32, +zero: Bool,
  heights: {G.height(left) == G.height(right) : Nat}) ->
  {G.distance_if(shape, left, zero) == G.distance_if(shape, right, zero) : Nat}:
  match zero:
    case True{}: {==}
    case False{}:
      Equal.cong(Nat, Nat, h => Nat.sub(28n+G.bottom(shape), h), G.height(left), G.height(right), heights)

def distance_equal(+shape: U32, +left: U32, +right: U32, heights: {G.height(left) == G.height(right) : Nat}) ->
  {G.distance(shape, left) == G.distance(shape, right) : Nat}:
  distances(shape, left, right, U32.is_zero(shape), heights)

def landing_equal(+left: G.Window4, +right: G.Window4, +shape: G.Shape, heights: Laws.SameHeights(left, right)) ->
  {Place.landing_shift(left, shape) == Place.landing_shift(right, shape) : Nat}:
  match left right shape:
    case G.Window4{+a,+b,+c,+d} G.Window4{+e,+f,+g,+h} G.Shape{+p,+q,+r,+s,width}:
      (ae, bf, cg, dh) = heights
      %distance_equal(p, a, e, ae) :
        {Nat.min(Nat.min(G.distance(p,a),G.distance(q,b)),Nat.min(G.distance(r,c),G.distance(s,d))) ==
          Nat.min(Nat.min(_,G.distance(q,f)),Nat.min(G.distance(r,g),G.distance(s,h))) : Nat}
      %distance_equal(q, b, f, bf) :
        {Nat.min(Nat.min(G.distance(p,a),G.distance(q,b)),Nat.min(G.distance(r,c),G.distance(s,d))) ==
          Nat.min(Nat.min(G.distance(p,a),_),Nat.min(G.distance(r,g),G.distance(s,h))) : Nat}
      %distance_equal(r, c, g, cg) :
        {Nat.min(Nat.min(G.distance(p,a),G.distance(q,b)),Nat.min(G.distance(r,c),G.distance(s,d))) ==
          Nat.min(Nat.min(G.distance(p,a),G.distance(q,b)),Nat.min(_,G.distance(s,h))) : Nat}
      %distance_equal(s, d, h, dh) :
        {Nat.min(Nat.min(G.distance(p,a),G.distance(q,b)),Nat.min(G.distance(r,c),G.distance(s,d))) ==
          Nat.min(Nat.min(G.distance(p,a),G.distance(q,b)),Nat.min(G.distance(r,c),_)) : Nat}
      {==}

def Laws.equal_skylines_land_same_sprite(left, right, shape, heights):
  Equal.cong(Nat, G.Window4, shift => Place.sprite_window(shape, shift), Place.landing_shift(left, shape),
    Place.landing_shift(right, shape), landing_equal(left, right, shape, heights))


def either_intro(+left: Bool, +right: Bool, chosen: Bool,
  choice: {Laws.selected(Laws.Options{left,right},chosen) == True{} : Bool}) ->
  {Bool.or(left,right) == True{} : Bool}:
  match left chosen:
    case True{} False{}: {==}
    case False{} False{}: Empty.absurd({right == True{} : Bool}, A.false_true(choice))
    case True{} True{}: {==}
    case False{} True{}: choice

def either_pick(+first: Bool, +second: Bool, any: {Bool.or(first,second) == True{} : Bool}) ->
  Sigma<&2, &2, Bool, b => {Laws.selected(Laws.Options{first,second},b) == True{} : Bool}>:
  match first second:
    case True{} _: (False{}, {==})
    case False{} _: (True{}, any)

def forced_from(+options: +List<Laws.CellOptions>, +all: {Laws.every_full(options) == True{} : Bool}) -> Laws.AllFull(options):
  match options:
    case Nil{}: Unit{}
    case Con{Laws.Options{+a,+b}, +tail}:
      +head = Eq.and_left(Bool.and(a,b), Laws.every_full(tail), all)
      ((Eq.and_left(a,b,head), Eq.and_right(a,b,head)),
        forced_from(tail, Eq.and_right(Bool.and(a,b), Laws.every_full(tail), all)))

def forced_to(+options: +List<Laws.CellOptions>, all: Laws.AllFull(options)) -> {Laws.every_full(options) == True{} : Bool}:
  match options:
    case Nil{}: {==}
    case Con{Laws.Options{+a,+b}, +tail}:
      (both, rest) = all
      (first, second) = both
      Logic.and_intro(Bool.and(a,b), Laws.every_full(tail),
        Logic.and_intro(a,b,first,second), forced_to(tail,rest))

def add_choice(+a: Bool, +b: Bool, +tail: +List<Laws.CellOptions>,
  picked: Sigma<&2, &2, Bool, chosen => {Laws.selected(Laws.Options{a,b},chosen) == True{} : Bool}>,
  rest: Laws.FullChoice(tail)) -> Laws.FullChoice(Con{Laws.Options{a,b},tail}):
  (chosen, proof) = picked
  (chosen, (proof, rest))

def possible_from(+options: +List<Laws.CellOptions>, +any: {Laws.some_full(options) == True{} : Bool}) -> Laws.FullChoice(options):
  match options:
    case Nil{}: Unit{}
    case Con{Laws.Options{+a,+b}, +tail}:
      add_choice(a,b,tail,either_pick(a,b,Eq.and_left(Bool.or(a,b),Laws.some_full(tail),any)),
        possible_from(tail,Eq.and_right(Bool.or(a,b),Laws.some_full(tail),any)))

def possible_to(+options: +List<Laws.CellOptions>, any: Laws.FullChoice(options)) -> {Laws.some_full(options) == True{} : Bool}:
  match options:
    case Nil{}: {==}
    case Con{Laws.Options{+a,+b}, +tail}:
      (chosen, found) = any
      (proof, later) = found
      Logic.and_intro(Bool.or(a,b), Laws.some_full(tail), either_intro(a,b,chosen,proof), possible_to(tail,later))

def Laws.independently_forced_row(options):
  (proof => forced_from(options,proof), proof => forced_to(options,proof))

def Laws.independently_possible_row(options):
  (proof => possible_from(options,proof), proof => possible_to(options,proof))

def selected_agrees(+a: Bool, +b: Bool, +choice: Bool,
  first: {a == True{} : Bool}, second: {b == True{} : Bool}) ->
  {Laws.selected(Laws.Options{a,b},choice) == True{} : Bool}:
  match choice:
    case False{}: first
    case True{}: second

def every_assignment(+options: +List<Laws.CellOptions>, +choice: Laws.RowChoices(options),
  all: Laws.AllFull(options)) -> {Laws.fills(options,choice) == True{} : Bool}:
  match options:
    case Nil{}: {==}
    case Con{Laws.Options{+a,+b}, +tail}:
      (+chosen, +later) = choice
      (both, more) = all
      (first, second) = both
      Logic.and_intro(Laws.selected(Laws.Options{a,b},chosen), Laws.fills(tail,later),
        selected_agrees(a,b,chosen,first,second), every_assignment(tail,later,more))

def Laws.forced_row_covers_every_assignment(options, choice, forced):
  every_assignment(options,choice,forced_from(options,forced))

def pack_filling(+a: Bool, +b: Bool, +tail: +List<Laws.CellOptions>, +chosen: Bool,
  matched: {Laws.selected(Laws.Options{a,b},chosen) == True{} : Bool},
  witness: Sigma<&2, &2, Laws.RowChoices(tail), choice => {Laws.fills(tail,choice) == True{} : Bool}>) ->
  Sigma<&2, &2, Laws.RowChoices(Con{Laws.Options{a,b},tail}),
    choice => {Laws.fills(Con{Laws.Options{a,b},tail},choice) == True{} : Bool}>:
  (+continuation, filled) = witness
  ((chosen, continuation), Logic.and_intro(Laws.selected(Laws.Options{a,b},chosen),
    Laws.fills(tail,continuation),matched,filled))

def filling_assignment(+options: +List<Laws.CellOptions>, witness: Laws.FullChoice(options)) ->
  Sigma<&2, &2, Laws.RowChoices(options), chosen => {Laws.fills(options,chosen) == True{} : Bool}>:
  match options:
    case Nil{}: (Unit{}, {==})
    case Con{Laws.Options{a,b}, +tail}:
      (chosen, stock) = witness
      (matched, rest) = stock
      pack_filling(a,b,tail,chosen,matched,filling_assignment(tail,rest))

def Laws.possible_row_has_filling_assignment(options, possible):
  filling_assignment(options,possible_from(options,possible))


def clear_selected(+cleared: U32, +first: U32, +second: U32, +landed: U32, +choice: Bool) ->
  {Bool.pick(U32,choice,Cells.filter_column(U32.or(second,landed),cleared),
    Cells.filter_column(U32.or(first,landed),cleared)) ==
   Cells.filter_column(U32.or(Bool.pick(U32,choice,second,first),landed),cleared) : U32}:
  match choice:
    case False{}: {==}
    case True{}: {==}

def Laws.shared_masks_preserve_column_product(cleared, options, selected):
  match options:
    case Nil{}: {==}
    case Con{Laws.Columns{+first,+second,+landed},+rest}:
      (+choice,+tail) = selected
      +after = Cells.filter_column(U32.or(Bool.pick(U32,choice,second,first),landed),cleared)
      %clear_selected(cleared,first,second,landed,choice) :
        {Laws.read_columns(Laws.apply_masks(cleared,Con{Laws.Columns{first,second,landed},rest}),
          Laws.rebind(cleared,Con{Laws.Columns{first,second,landed},rest},(choice,tail))) ==
            Con{_,Laws.choose_after_masks(cleared,rest,tail)} : +List<U32>}
      %Laws.shared_masks_preserve_column_product(cleared,rest,tail) :
        {Laws.read_columns(Laws.apply_masks(cleared,Con{Laws.Columns{first,second,landed},rest}),
          Laws.rebind(cleared,Con{Laws.Columns{first,second,landed},rest},(choice,tail))) ==
            Con{Bool.pick(U32,choice,Cells.filter_column(U32.or(second,landed),cleared),
              Cells.filter_column(U32.or(first,landed),cleared)),_} : +List<U32>}
      {==}
