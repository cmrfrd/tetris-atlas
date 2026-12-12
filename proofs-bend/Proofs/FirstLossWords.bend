import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A

# A leaf represents exactly one complete first-failing input prefix.
# A choice consumes its labelled reveal on the left, or tries the remaining
# labels without consuming input on the right. A dead branch contains no word.
type LossLanguage is Data:
  NoLossWord{}
  EndLossWord{}
  RevealLossWord{piece: G.Piece, after: LossLanguage, alternatives: LossLanguage}

def cardinal(tree: LossLanguage) -> Nat:
  match tree:
    case NoLossWord{}: 0n
    case EndLossWord{}: 1n
    case RevealLossWord{p,child,rest}: Nat.add(cardinal(child),cardinal(rest))

def failing(n: Nat) -> LossLanguage:
  match n:
    case 0n: EndLossWord{}
    case 1n+k: NoLossWord{}

def onward(n: Nat, child: G.State -> LossLanguage, out: Maybe<&2,G.Outcome>) -> LossLanguage:
  match out:
    case None{}: NoLossWord{}
    case Some{G.Invalid{}}: failing(n)
    case Some{G.TopOut{}}: failing(n)
    case Some{G.Played{x,lines}}: child(x)

# If a reveal fails before the specified final draw, its entire branch is
# empty. A surviving last placement cannot be a first loss on this draw.
def language(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +n: Nat, pieces: +List<G.Piece>, +x: G.State) -> LossLanguage:
  match n pieces:
    case _ Nil{}: NoLossWord{}
    case 0n Con{+p,+rest}:
      RevealLossWord{p,onward(0n,y => NoLossWord{},V.step(~D,~choose,ctx,G.draw(x,p))),language(~D,~choose,ctx,0n,rest,x)}
    case 1n++k Con{+p,+rest}:
      RevealLossWord{p,onward(1n+k,y => language(~D,~choose,ctx,k,G.pieces(),y),V.step(~D,~choose,ctx,G.draw(x,p))),
        language(~D,~choose,ctx,1n+k,rest,x)}

# Read the children of a generated seven-way choice in G.pieces order.
# This representation gives each piece one slot, including inactive slots.
def at(tree: LossLanguage, index: Nat) -> LossLanguage:
  match tree index:
    case RevealLossWord{p,child,rest} 0n: child
    case RevealLossWord{p,child,rest} 1n+i: at(rest,i)
    case _ _: NoLossWord{}

def index(p: G.Piece) -> Nat:
  match p:
    case G.O{}: 0n
    case G.I{}: 1n
    case G.S{}: 2n
    case G.Z{}: 3n
    case G.T{}: 4n
    case G.L{}: 5n
    case G.J{}: 6n

def terminal(tree: LossLanguage) -> Bool:
  match tree:
    case EndLossWord{}: True{}
    case _: False{}

def accepts(word: +List<G.Piece>, tree: LossLanguage) -> Bool:
  match word:
    case Nil{}: terminal(tree)
    case Con{p,ps}: accepts(ps,at(tree,index(p)))

def ends_here(out: Maybe<&2,G.Outcome>) -> Bool:
  match out:
    case None{}: False{}
    case Some{G.Invalid{}}: True{}
    case Some{G.TopOut{}}: True{}
    case Some{G.Played{x,lines}}: False{}

def follow(child: G.State -> Bool, out: Maybe<&2,G.Outcome>) -> Bool:
  match out:
    case Some{G.Played{x,lines}}: child(x)
    case _: False{}

def first_fails(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, word: +List<G.Piece>, +x: G.State) -> Bool:
  match word:
    case Nil{}: False{}
    case Con{+p,Nil{}}: ends_here(V.step(~D,~choose,ctx,G.draw(x,p)))
    case Con{+p,Con{+q,+qs}}:
      follow(y => first_fails(~D,~choose,ctx,Con{q,qs},y),V.step(~D,~choose,ctx,G.draw(x,p)))

def branch(failed: Nat, next: G.State -> Nat, step: Maybe<&2,G.Outcome>) -> Nat:
  match step:
    case None{}: 0n
    case Some{G.Invalid{}}: failed
    case Some{G.TopOut{}}: failed
    case Some{G.Played{state,lines}}: next(state)

# A live continuation that always contributes zero yields zero on every
# outcome when a failed move also has zero weight.
def branch_zero(~h: G.State -> Nat,~zero: @+y: G.State -> {h(y) == 0n : Nat},step: Maybe<&2,G.Outcome>) ->
  {branch(0n,h,step) == 0n : Nat}:
  match step:
    case Some{G.Played{+y,lines}}: zero(y)
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}

# Prefix counting need never materialize the language. The summand for a
# rejected reveal is zero, and the denominator still counts the input words.
def mass(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +n: Nat, pieces: +List<G.Piece>, +x: G.State) -> Nat:
  match n pieces:
    case _ Nil{}: 0n
    case 0n Con{+p,+rest}:
      Nat.add(branch(1n,y => 0n,V.step(~D,~choose,ctx,G.draw(x,p))),mass(~D,~choose,ctx,0n,rest,x))
    case 1n++k Con{+p,+rest}:
      Nat.add(branch(0n,y => mass(~D,~choose,ctx,k,G.pieces(),y),V.step(~D,~choose,ctx,G.draw(x,p))),
        mass(~D,~choose,ctx,1n+k,rest,x))

def last_card(out: Maybe<&2,G.Outcome>) -> {cardinal(onward(0n,y => NoLossWord{},out)) == branch(1n,y => 0n,out) : Nat}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{x,lines}}: {==}

def next_card(+n: Nat, tree: G.State -> LossLanguage, count: G.State -> Nat, +out: Maybe<&2,G.Outcome>,
  ih: @+x: G.State -> {cardinal(tree(x)) == count(x) : Nat}) ->
  {cardinal(onward(1n+n,tree,out)) == branch(0n,count,out) : Nat}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{+x,lines}}: ih(x)

# Guarantees: the natural first-loss recurrence is exactly the number of
# leaves of the labelled language at that horizon, with distinct draw branches.
law first_loss_language_card:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +n: Nat
  for +pieces: +List<G.Piece>
  for +x: G.State
  {cardinal(language(~D,~choose,ctx,n,pieces,x)) == mass(~D,~choose,ctx,n,pieces,x) : Nat}
def first_loss_language_card(D,choose,ctx,n,pieces,x):
  match n pieces:
    case _ Nil{}: {==}
    case 0n Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      +tail = language(~D,~choose,ctx,0n,rest,x)
      A.add_equal(cardinal(onward(0n,y => NoLossWord{},out)),branch(1n,y => 0n,out),cardinal(tail),
        mass(~D,~choose,ctx,0n,rest,x),last_card(out),first_loss_language_card(~D,~choose,ctx,0n,rest,x))
    case 1n++k Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      +tail = language(~D,~choose,ctx,1n+k,rest,x)
      A.add_equal(cardinal(onward(1n+k,y => language(~D,~choose,ctx,k,G.pieces(),y),out)),
        branch(0n,y => mass(~D,~choose,ctx,k,G.pieces(),y),out),cardinal(tail),mass(~D,~choose,ctx,1n+k,rest,x),
        next_card(k,y => language(~D,~choose,ctx,k,G.pieces(),y),y => mass(~D,~choose,ctx,k,G.pieces(),y),out,
          y => first_loss_language_card(~D,~choose,ctx,k,G.pieces(),y)),
        first_loss_language_card(~D,~choose,ctx,1n+k,rest,x))

def no_word(+word: +List<G.Piece>) -> {accepts(word,NoLossWord{}) == False{} : Bool}:
  match word:
    case Nil{}: {==}
    case Con{p,+ps}: no_word(ps)

def empty_word(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, n: Nat, +x: G.State) ->
  {accepts([],language(~D,~choose,ctx,n,G.pieces(),x)) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

# Splitting by the seven constructors checks the canonical slot/label order.
# Each generated choice contains the actual Game.draw for this exact piece.
def slot(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +n: Nat, +p: G.Piece, +x: G.State) ->
  {at(language(~D,~choose,ctx,1n+n,G.pieces(),x),index(p)) ==
    onward(1n+n,y => language(~D,~choose,ctx,n,G.pieces(),y),V.step(~D,~choose,ctx,G.draw(x,p))) : LossLanguage}:
  match p:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

def last_slot(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +p: G.Piece, +x: G.State) ->
  {at(language(~D,~choose,ctx,0n,G.pieces(),x),index(p)) ==
    onward(0n,y => NoLossWord{},V.step(~D,~choose,ctx,G.draw(x,p))) : LossLanguage}:
  match p:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

def last_accept(+out: Maybe<&2,G.Outcome>) -> {accepts([],onward(0n,y => NoLossWord{},out)) == ends_here(out) : Bool}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{x,lines}}: {==}

def continue_accept(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +k: Nat, +q: G.Piece, +qs: +List<G.Piece>,
  +out: Maybe<&2,G.Outcome>, ih: @+y: G.State -> {accepts(Con{q,qs},language(~D,~choose,ctx,k,G.pieces(),y)) ==
    first_fails(~D,~choose,ctx,Con{q,qs},y) : Bool}) ->
  {accepts(Con{q,qs},onward(1n+k,y => language(~D,~choose,ctx,k,G.pieces(),y),out)) ==
    follow(y => first_fails(~D,~choose,ctx,Con{q,qs},y),out) : Bool}:
  match out:
    case Some{G.Played{+y,lines}}: ih(y)
    case None{}: no_word(Con{q,qs})
    case Some{G.Invalid{}}: no_word(Con{q,qs})
    case Some{G.TopOut{}}: no_word(Con{q,qs})

# Guarantees: for every nonempty word the corresponding leaf exists exactly
# when all earlier reveals play successfully and its final legal reveal fails.
# An unavailable reveal contributes no leaf, regardless of where it occurs.
law first_loss_word_membership:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +rest: +List<G.Piece>
  for +p: G.Piece
  for +x: G.State
  {accepts(Con{p,rest},language(~D,~choose,ctx,List.length(&2,G.Piece,rest),G.pieces(),x)) ==
    first_fails(~D,~choose,ctx,Con{p,rest},x) : Bool}
def first_loss_word_membership(D,choose,ctx,rest,p,x):
  match rest:
    case Nil{}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      %Equal.sym(LossLanguage,at(language(~D,~choose,ctx,0n,G.pieces(),x),index(p)),onward(0n,y => NoLossWord{},out),
        last_slot(~D,~choose,ctx,p,x)) : {accepts([],_) == ends_here(out) : Bool}
      last_accept(out)
    case Con{+q,+qs}:
      +k = List.length(&2,G.Piece,qs)
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      %Equal.sym(LossLanguage,at(language(~D,~choose,ctx,1n+k,G.pieces(),x),index(p)),
        onward(1n+k,y => language(~D,~choose,ctx,k,G.pieces(),y),out),slot(~D,~choose,ctx,k,p,x)) :
        {accepts(Con{q,qs},_) == follow(y => first_fails(~D,~choose,ctx,Con{q,qs},y),out) : Bool}
      continue_accept(~D,~choose,ctx,k,q,qs,out,y => first_loss_word_membership(~D,~choose,ctx,qs,q,y))

# Every generated trie has exactly one slot for each piece named by its input
# list. At a full branching level each path therefore has a unique spelling.
# At a fixed depth its leaves stand in one-to-one correspondence with the
# accepted words, as witnessed by the following rank/select-free count.
def bit(b: Bool) -> Nat:
  match b:
    case False{}: 0n
    case True{}: 1n

# Count words of *exactly* this length recognized by an arbitrary trie.
# Every piece occurs once at each level, independent of the compiler for a policy.
def accepted(n: Nat, +tree: LossLanguage, pieces: +List<G.Piece>) -> Nat:
  match n pieces:
    case 0n _: bit(terminal(tree))
    case 1n+k Nil{}: 0n
    case 1n++k Con{+p,+rest}:
      Nat.add(accepted(k,at(tree,index(p)),G.pieces()),accepted(1n+k,tree,rest))

def no_accept(+n: Nat, +pieces: +List<G.Piece>) -> {accepted(n,NoLossWord{},pieces) == 0n : Nat}:
  match n pieces:
    case 0n _: {==}
    case 1n+k Nil{}: {==}
    case 1n++k Con{+p,+rest}:
      A.add_equal(accepted(k,NoLossWord{},G.pieces()),0n,accepted(1n+k,NoLossWord{},rest),0n,
        no_accept(k,G.pieces()),no_accept(1n+k,rest))

def base_accepted(+out: Maybe<&2,G.Outcome>) ->
  {accepted(0n,onward(0n,y => NoLossWord{},out),G.pieces()) == branch(1n,y => 0n,out) : Nat}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{x,lines}}: {==}

def later_accepted(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +k: Nat, +out: Maybe<&2,G.Outcome>,
  ih: @+y: G.State -> {accepted(1n+k,language(~D,~choose,ctx,k,G.pieces(),y),G.pieces()) == mass(~D,~choose,ctx,k,G.pieces(),y) : Nat}) ->
  {accepted(1n+k,onward(1n+k,y => language(~D,~choose,ctx,k,G.pieces(),y),out),G.pieces()) ==
    branch(0n,y => mass(~D,~choose,ctx,k,G.pieces(),y),out) : Nat}:
  match out:
    case Some{G.Played{+y,lines}}: ih(y)
    case None{}: no_accept(1n+k,G.pieces())
    case Some{G.Invalid{}}: no_accept(1n+k,G.pieces())
    case Some{G.TopOut{}}: no_accept(1n+k,G.pieces())

# Guarantees: summing the distinct recognized words of the target length
# yields the actual FirstLossSeries numerator. Early or unavailable failures
# do not acquire weight from arbitrary continuations.
law first_loss_distinct_words:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +n: Nat
  for +pieces: +List<G.Piece>
  for +x: G.State
  {accepted(1n+n,language(~D,~choose,ctx,n,G.pieces(),x),pieces) == mass(~D,~choose,ctx,n,pieces,x) : Nat}
def first_loss_distinct_words(D,choose,ctx,n,pieces,x):
  match n pieces:
    case _ Nil{}: {==}
    case 0n Con{+p,+rest}:
      +tree = language(~D,~choose,ctx,0n,G.pieces(),x)
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      %Equal.sym(LossLanguage,at(tree,index(p)),onward(0n,y => NoLossWord{},out),last_slot(~D,~choose,ctx,p,x)) :
        {Nat.add(accepted(0n,_,G.pieces()),accepted(1n,tree,rest)) ==
          Nat.add(branch(1n,y => 0n,out),mass(~D,~choose,ctx,0n,rest,x)) : Nat}
      A.add_equal(accepted(0n,onward(0n,y => NoLossWord{},out),G.pieces()),branch(1n,y => 0n,out),
        accepted(1n,tree,rest),mass(~D,~choose,ctx,0n,rest,x),base_accepted(out),first_loss_distinct_words(~D,~choose,ctx,0n,rest,x))
    case 1n++k Con{+p,+rest}:
      +tree = language(~D,~choose,ctx,1n+k,G.pieces(),x)
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      +sub = onward(1n+k,y => language(~D,~choose,ctx,k,G.pieces(),y),out)
      +v = branch(0n,y => mass(~D,~choose,ctx,k,G.pieces(),y),out)
      %Equal.sym(LossLanguage,at(tree,index(p)),sub,slot(~D,~choose,ctx,k,p,x)) :
        {Nat.add(accepted(1n+k,_,G.pieces()),accepted(2n+k,tree,rest)) == Nat.add(v,mass(~D,~choose,ctx,1n+k,rest,x)) : Nat}
      A.add_equal(accepted(1n+k,sub,G.pieces()),v,accepted(2n+k,tree,rest),mass(~D,~choose,ctx,1n+k,rest,x),
        later_accepted(~D,~choose,ctx,k,out,y => first_loss_distinct_words(~D,~choose,ctx,k,G.pieces(),y)),
        first_loss_distinct_words(~D,~choose,ctx,1n+k,rest,x))
