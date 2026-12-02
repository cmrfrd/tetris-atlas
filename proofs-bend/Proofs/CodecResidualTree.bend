import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./BoardCodecLaws.bend as Table
import ./CodecOptimization.bend as Optimization
import ./CodecOptimizationLaws.bend as Compare
import ./CodecResidual.bend as Reference
import ./CodecMass.bend as Mass
import ./CodecResidualLeaf.bend as LeafProof
import ./CodecResidualLeafLaws.bend as Leaf
import ./CodecResidualTreeLaws.bend as Laws
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWordPopulationLaws.bend as Words

def child_label(+n: Nat,bit: Bool,+root: Codec.Table<1n+n>,+tail: Word(n)) ->
  {Codec.accepted(n,Route.select_child(n,bit,root),tail) == Codec.accepted(1n+n,root,WCon{bit,tail}) : Bool}:
  match bit root:
    case False{} Codec.Table{_,Codec.Fork{_,_}}: {==}
    case True{} Codec.Table{_,Codec.Fork{_,_}}: {==}

def subtree_label(+route: Words.Route,+n: Nat,+root: Codec.Table<Words.full_size(route,n)>,+tail: Word(n)) ->
  {Codec.accepted(n,Route.subtree(route,n,root),tail) ==
    Codec.accepted(Words.full_size(route,n),root,Words.fill(route,n,tail)) : Bool}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{+bit,+parent}:
      +next : Word(1n+n) = WCon{bit,tail}
      Equal.trans(Bool,Codec.accepted(n,Route.subtree(route,n,root),tail),
        Codec.accepted(1n+n,Route.subtree(parent,1n+n,root),next),
        Codec.accepted(Words.full_size(route,n),root,Words.fill(route,n,tail)),
        child_label(n,bit,Route.subtree(parent,1n+n,root),tail),subtree_label(parent,1n+n,root,next))

def streaming(n: Nat,+key: Catalog.Key) -> Codec.Table<n>:
  Residual.reference(n,Residual.rules(key),Residual.initial(key))

def original(n: Nat,key: Catalog.Key) -> Codec.Table<n>:
  Codec.build(~Catalog.Key,~Catalog.structural,n,key,[])

def catalog_labels(+key: Catalog.Key,+n: Nat,width: {Catalog.width(key) == n : Nat},
  valid: {Catalog.valid(key) == True{} : Bool}) ->
  @+word: Word(n) -> {Codec.accepted(n,streaming(n,key),word) == Codec.accepted(n,original(n,key),word) : Bool}:
  %width : @+word: Word(_) -> {Codec.accepted(_,streaming(_,key),word) == Codec.accepted(_,original(_,key),word) : Bool}
  +word =>
    +size = Catalog.width(key)
    +rules = Residual.rules(key)
    +state = Residual.initial(key)
    +catalog = Catalog.structural(key,Codec.collect(size,[],word))
    Equal.trans(Bool,Codec.accepted(size,streaming(size,key),word),Residual.evaluate(size,rules,state,word),
      Codec.accepted(size,original(size,key),word),Reference.reference_language(size,rules,state,word),
      Equal.trans(Bool,Residual.evaluate(size,rules,state,word),catalog,Codec.accepted(size,original(size,key),word),
        Leaf.codec_residual_catalog_structural_exact(key,word,valid),
        Equal.sym(Bool,Codec.accepted(size,original(size,key),word),catalog,
          Table.board_codec_build_domain(~Catalog.Key,~Catalog.structural,size,key,[],word))))

def same_bit(+a: Bool,+b: Bool,equal: {a == b : Bool}) -> {Compare.same_bit(a,b) == True{} : Bool}:
  match a:
    case False{}:
      %equal : {Compare.same_bit(False{},_) == True{} : Bool}
      {==}
    case True{}:
      %equal : {Compare.same_bit(True{},_) == True{} : Bool}
      {==}

def leaf_bit(+a: Codec.Table<0n>,+b: Codec.Table<0n>,equal: {Codec.accepted(0n,a,WNil{}) == Codec.accepted(0n,b,WNil{}) : Bool}) ->
  {Compare.same_leaves(0n,a,b) == True{} : Bool}:
  match a b:
    case Codec.Table{_,+first} Codec.Table{_,+second}: same_bit(first,second,equal)

def both_children(+n: Nat,+a: Codec.Table<1n+n>,+b: Codec.Table<1n+n>,
  zero: {Compare.same_leaves(n,Route.select_child(n,False{},a),Route.select_child(n,False{},b)) == True{} : Bool},
  one: {Compare.same_leaves(n,Route.select_child(n,True{},a),Route.select_child(n,True{},b)) == True{} : Bool}) ->
  {Compare.same_leaves(1n+n,a,b) == True{} : Bool}:
  match a b:
    case Codec.Table{_,Codec.Fork{+az,+ao}} Codec.Table{_,Codec.Fork{+bz,+bo}}:
      %Equal.sym(Bool,Compare.same_leaves(n,az,bz),True{},zero) :
        {Bool.and(_,Compare.same_leaves(n,ao,bo)) == True{} : Bool}
      one

def same_subtrees(+n: Nat,+route: Words.Route,+key: Catalog.Key,+width: {Catalog.width(key) == Words.full_size(route,n) : Nat},
  +valid: {Catalog.valid(key) == True{} : Bool}) ->
  {Compare.same_leaves(n,Route.subtree(route,n,streaming(Words.full_size(route,n),key)),
    Route.subtree(route,n,original(Words.full_size(route,n),key))) == True{} : Bool}:
  match n:
    case 0n:
      +size = Words.full_size(route,0n)
      +left = streaming(size,key)
      +right = original(size,key)
      +a = Route.subtree(route,0n,left)
      +b = Route.subtree(route,0n,right)
      +word = Words.fill(route,0n,WNil{})
      +la = Codec.accepted(size,left,word)
      +lb = Codec.accepted(size,right,word)
      +rb = Codec.accepted(0n,b,WNil{})
      leaf_bit(a,b,Equal.trans(Bool,Codec.accepted(0n,a,WNil{}),la,rb,subtree_label(route,0n,left,WNil{}),
        Equal.trans(Bool,la,lb,rb,catalog_labels(key,size,width,valid)(word),
          Equal.sym(Bool,rb,lb,subtree_label(route,0n,right,WNil{})))))
    case 1n+k:
      +size = Words.full_size(route,1n+k)
      +a = Route.subtree(route,1n+k,streaming(size,key))
      +b = Route.subtree(route,1n+k,original(size,key))
      both_children(k,a,b,same_subtrees(k,Words.Branch{False{},route},key,width,valid),
        same_subtrees(k,Words.Branch{True{},route},key,width,valid))

def Laws.codec_residual_catalog_tree_exact(key,valid):
  +n = Catalog.width(key)
  Compare.codec_counted_language_unique(n,streaming(n,key),original(n,key),
    Reference.reference_counted(n,Residual.rules(key),Residual.initial(key)),
    Table.board_codec_build_counted(~Catalog.Key,~Catalog.structural,n,key,[]),
    same_subtrees(n,Words.Root{},key,{==},valid))


def mass_at(+left: Nat,cursor: Sweep.Cursor) ->
  {Laws.reference_mass(left,cursor) == Codec.count(left,Laws.reference_at(left,cursor)) : Nat}:
  Sweep.Cursor{rules,state} = cursor
  Mass.scalar_exact(left,rules,state)

def child_is_step(+left: Nat,bit: Bool,+rules: Residual.Rules,+state: Residual.State) ->
  {Route.select_child(left,bit,Codec.fork(left,Residual.reference(left,rules,Residual.step(rules,left,state,False{})),
      Residual.reference(left,rules,Residual.step(rules,left,state,True{})))) ==
    Residual.reference(left,rules,Residual.step(rules,left,state,bit)) : Codec.Table<left>}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def reference_child(+left: Nat,bit: Bool,+cursor: Sweep.Cursor) ->
  {Route.select_child(left,bit,Laws.reference_at(1n+left,cursor)) == Laws.reference_at(left,Sweep.step(left,cursor,bit)) : Codec.Table<left>}:
  Sweep.Cursor{+rules,+state} = cursor
  +a = Residual.reference(left,rules,Residual.step(rules,left,state,False{}))
  +b = Residual.reference(left,rules,Residual.step(rules,left,state,True{}))
  %Equal.sym(Codec.Table<1n+left>,Laws.reference_at(1n+left,cursor),Codec.fork(left,a,b),Mass.reference_fork(left,rules,state)) :
    {Route.select_child(left,bit,_) == Laws.reference_at(left,Sweep.step(left,cursor,bit)) : Codec.Table<left>}
  child_is_step(left,bit,rules,state)

def residual_prefix(+route: Words.Route,+left: Nat,+cursor: Sweep.Cursor) ->
  {Laws.reference_at(left,Route.state(route,left,cursor)) ==
    Route.subtree(route,left,Laws.reference_at(Words.full_size(route,left),cursor)) : Codec.Table<left>}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{+bit,+parent}:
      +next = Route.state(parent,1n+left,cursor)
      +branch = Laws.reference_at(1n+left,next)
      +parent_root = Route.subtree(parent,1n+left,Laws.reference_at(Words.full_size(parent,1n+left),cursor))
      Equal.trans(Codec.Table<left>,Laws.reference_at(left,Sweep.step(left,next,bit)),Route.select_child(left,bit,branch),
        Route.select_child(left,bit,parent_root),
        Equal.sym(Codec.Table<left>,Route.select_child(left,bit,branch),Laws.reference_at(left,Sweep.step(left,next,bit)),
          reference_child(left,bit,next)),
        Equal.cong(Codec.Table<1n+left>,Codec.Table<left>,tree => Route.select_child(left,bit,tree),branch,parent_root,
          residual_prefix(parent,1n+left,cursor)))

def tree_at_width(+key: Catalog.Key,+size: Nat,width: {Catalog.width(key) == size : Nat},
  valid: {Catalog.valid(key) == True{} : Bool}) -> {streaming(size,key) == original(size,key) : Codec.Table<size>}:
  %width : {streaming(_,key) == original(_,key) : Codec.Table<_>}
  Laws.codec_residual_catalog_tree_exact(key,valid)

def Laws.codec_residual_catalog_prefix_tree(key,route,left,width,valid):
  +size = Words.full_size(route,left)
  +cursor : Sweep.Cursor = Sweep.Cursor{Residual.rules(key),Residual.initial(key)}
  +current = Route.state(route,left,cursor)
  +reference = Laws.reference_at(left,current)
  +residual = Route.subtree(route,left,streaming(size,key))
  +catalog = Route.subtree(route,left,original(size,key))
  Equal.trans(Codec.Table<left>,reference,residual,catalog,residual_prefix(route,left,cursor),
    Equal.cong(Codec.Table<size>,Codec.Table<left>,tree => Route.subtree(route,left,tree),streaming(size,key),original(size,key),
      tree_at_width(key,size,width,valid)))

def Laws.codec_residual_catalog_prefix_mass(key,route,left,width,valid):
  +size = Words.full_size(route,left)
  +cursor : Sweep.Cursor = Sweep.Cursor{Residual.rules(key),Residual.initial(key)}
  +current = Route.state(route,left,cursor)
  +reference = Laws.reference_at(left,current)
  +catalog = Route.subtree(route,left,original(size,key))
  Equal.trans(Nat,Laws.reference_mass(left,current),Codec.count(left,reference),Codec.count(left,catalog),mass_at(left,current),
    Equal.cong(Codec.Table<left>,Nat,tree => Codec.count(left,tree),reference,catalog,
      Laws.codec_residual_catalog_prefix_tree(key,route,left,width,valid)))
