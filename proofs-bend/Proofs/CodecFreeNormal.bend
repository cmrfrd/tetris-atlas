import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecFreeNormalLaws.bend as Laws

def Lanes(~D: Data,~ok: D -> Data,lanes: Free.Bins<D>) -> Data:
  Free.Bins{a,b,c,d} = lanes
  Sigma<&2,&2,ok(a),_ => Sigma<&2,&2,ok(b),_ => Sigma<&2,&2,ok(c),_ => ok(d)>>>

def Totals(~D: Data,~ok: D -> Data,state: Free.Totals<D>) -> Data:
  Free.Totals{_,lanes} = state
  Lanes(~D,~ok,lanes)

def lane(~D: Data,~ok: D -> Data,at: Nat,values: Free.Bins<D>,ready: Lanes(~D,~ok,values)) ->
  ok(Free.bin(~D,at,values)):
  match at values:
    case 0n Free.Bins{_,_,_,_}:
      (a,_) = ready
      a
    case 1n Free.Bins{_,_,_,_}:
      (_,(b,_)) = ready
      b
    case 2n Free.Bins{_,_,_,_}:
      (_,(_,(c,_))) = ready
      c
    case 3n+k Free.Bins{_,_,_,_}:
      (_,(_,(_,d))) = ready
      d

def all_weights(~allowed: Nat -> Data,+weights: Free.Bins<Nat>,a: allowed(Free.bin(~Nat,0n,weights)),
  b: allowed(Free.bin(~Nat,1n,weights)),c: allowed(Free.bin(~Nat,2n,weights)),d: allowed(Free.bin(~Nat,3n,weights))) ->
  Lanes(~Nat,~allowed,weights):
  match weights:
    case Free.Bins{_,_,_,_}: (a,(b,(c,d)))

def two(~D: Data,~ok: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~D,~ok,~add),~allowed: Nat -> Data,~scale_ok: Laws.ScaleClosed(~D,~ok,~scale,~allowed),
  +a: Nat,+b: Nat,+x: D,+y: D,
  small_a: allowed(a),small_b: allowed(b),
  x_ok: ok(x),y_ok: ok(y)) -> ok(add(scale(a,x),scale(b,y))):
  add_ok(scale(a,x),scale(b,y),scale_ok(a,x,small_a,x_ok),scale_ok(b,y,small_b,y_ok))

def dot(~D: Data,~ok: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~D,~ok,~add),~allowed: Nat -> Data,~scale_ok: Laws.ScaleClosed(~D,~ok,~scale,~allowed),
  lanes: Free.Bins<D>,+weights: Free.Bins<Nat>,+a: Nat,+b: Nat,+c: Nat,+d: Nat,
  +bounded: Lanes(~Nat,~allowed,weights),ready: Lanes(~D,~ok,lanes)) ->
  ok(Free.dot_four(~D,~add,~scale,lanes,Free.bin(~Nat,a,weights),Free.bin(~Nat,b,weights),Free.bin(~Nat,c,weights),Free.bin(~Nat,d,weights))):
  Free.Bins{+x,+y,+z,+w} = lanes
  (x_ok,(y_ok,(z_ok,w_ok))) = ready
  +u = Free.bin(~Nat,a,weights)
  +v = Free.bin(~Nat,b,weights)
  +s = Free.bin(~Nat,c,weights)
  +t = Free.bin(~Nat,d,weights)
  add_ok(add(scale(u,x),scale(v,y)),add(scale(s,z),scale(t,w)),
    two(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,u,v,x,y,lane(~Nat,~allowed,a,weights,bounded),lane(~Nat,~allowed,b,weights,bounded),x_ok,y_ok),
    two(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,s,t,z,w,lane(~Nat,~allowed,c,weights,bounded),lane(~Nat,~allowed,d,weights,bounded),z_ok,w_ok))

def Four(~D: Data,~ok: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,+lanes: Free.Bins<D>,+weights: Free.Bins<Nat>) -> Data:
  +a = Free.bin(~Nat,0n,weights)
  +b = Free.bin(~Nat,1n,weights)
  +c = Free.bin(~Nat,2n,weights)
  +d = Free.bin(~Nat,3n,weights)
  Lanes(~D,~ok,Free.Bins{
    Free.dot_four(~D,~add,~scale,lanes,a,d,c,b),Free.dot_four(~D,~add,~scale,lanes,b,a,d,c),
    Free.dot_four(~D,~add,~scale,lanes,c,b,a,d),Free.dot_four(~D,~add,~scale,lanes,d,c,b,a)})

def four(~D: Data,~ok: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~D,~ok,~add),~allowed: Nat -> Data,~scale_ok: Laws.ScaleClosed(~D,~ok,~scale,~allowed),
  +lanes: Free.Bins<D>,+weights: Free.Bins<Nat>,+bounded: Lanes(~Nat,~allowed,weights),+ready: Lanes(~D,~ok,lanes)) ->
  Four(~D,~ok,~add,~scale,lanes,weights):
  (dot(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,lanes,weights,0n,3n,2n,1n,bounded,ready),
    (dot(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,lanes,weights,1n,0n,3n,2n,bounded,ready),
      (dot(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,lanes,weights,2n,1n,0n,3n,bounded,ready),
        dot(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,lanes,weights,3n,2n,1n,0n,bounded,ready))))

def convolve(~D: Data,~ok: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~D,~ok,~add),~allowed: Nat -> Data,~scale_ok: Laws.ScaleClosed(~D,~ok,~scale,~allowed),
  modulus: Nat,+lanes: Free.Bins<D>,+weights: Free.Bins<Nat>,+zero: D,+bounded: Lanes(~Nat,~allowed,weights),
  ready: Lanes(~D,~ok,lanes),+zero_ok: ok(zero)) ->
  Lanes(~D,~ok,Free.convolve(~D,~add,~scale,modulus,lanes,weights,zero)):
  match modulus lanes weights:
    case 1n Free.Bins{+a,_,_,_} Free.Bins{+u,_,_,_}:
      (a_ok,_) = ready
      (scale_ok(u,a,lane(~Nat,~allowed,0n,weights,bounded),a_ok),(zero_ok,(zero_ok,zero_ok)))
    case 2n Free.Bins{+a,+b,_,_} Free.Bins{+u,+v,_,_}:
      (+a_ok,(+b_ok,_)) = ready
      +first = lane(~Nat,~allowed,0n,weights,bounded)
      +second = lane(~Nat,~allowed,1n,weights,bounded)
      (two(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,u,v,a,b,first,second,a_ok,b_ok),
        (two(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,v,u,a,b,second,first,a_ok,b_ok),(zero_ok,zero_ok)))
    case 0n _ Free.Bins{+a,+b,+c,+d}:
      four(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,lanes,Free.Bins{a,b,c,d},bounded,ready)
    case 3n+k _ Free.Bins{+a,+b,+c,+d}:
      four(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,lanes,Free.Bins{a,b,c,d},bounded,ready)

def admit(~D: Data,~ok: D -> Data,~add: D -> D -> D,~add_ok: Laws.AddClosed(~D,~ok,~add),
  leading: Bool,+lanes: Free.Bins<D>,+one: D,ready: Lanes(~D,~ok,lanes),one_ok: ok(one)) ->
  Lanes(~D,~ok,Free.admit_leading(~D,~add,leading,lanes,one)):
  match leading lanes:
    case False{} _: ready
    case True{} Free.Bins{+a,_,_,_}:
      (a_ok,other) = ready
      (add_ok(a,one,a_ok,one_ok),other)

def advance(~D: Data,~ok: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~D,~ok,~add),~allowed: Nat -> Data,~scale_ok: Laws.ScaleClosed(~D,~ok,~scale,~allowed),~weights_ok: Laws.WeightsClosed(~allowed),
  +suffix: Nat,+modulus: Nat,+row: Free.Row,+state: Free.Totals<D>,+zero: D,+one: D,
  +width: {Nat.is_le(suffix,13n) == True{} : Bool},ready: Totals(~D,~ok,state),zero_ok: ok(zero),one_ok: ok(one)) ->
  Totals(~D,~ok,Free.advance(~D,~add,~scale,suffix,modulus,row,state,zero,one)):
  Free.Totals{+leading,+lanes} = state
  +weights = Free.coefficients(suffix,0n,1n,1n+suffix,modulus,row,Free.zero_bins(~Nat,0n))
  +source = Free.admit_leading(~D,~add,leading,lanes,one)
  convolve(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,modulus,source,weights,zero,
    all_weights(~allowed,weights,weights_ok(suffix,modulus,row,0n,width),weights_ok(suffix,modulus,row,1n,width),
      weights_ok(suffix,modulus,row,2n,width),weights_ok(suffix,modulus,row,3n,width)),
    admit(~D,~ok,~add,~add_ok,leading,lanes,one,ready,one_ok),zero_ok)

def scan(~D: Data,~ok: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~D,~ok,~add),~allowed: Nat -> Data,~scale_ok: Laws.ScaleClosed(~D,~ok,~scale,~allowed),~weights_ok: Laws.WeightsClosed(~allowed),
  rows: Nat,+suffix: Nat,+modulus: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,
  +state: Free.Totals<D>,+zero: D,+one: D,+width: {Nat.is_le(suffix,13n) == True{} : Bool},
  ready: Totals(~D,~ok,state),+zero_ok: ok(zero),+one_ok: ok(one)) ->
  Totals(~D,~ok,Free.scan(~D,~add,~scale,rows,suffix,modulus,ones,zeros,common,occupied,state,zero,one)):
  match rows:
    case 0n: ready
    case 1n++k:
      +row = Free.row_masks(k,ones,zeros,common,occupied)
      +next = Free.advance(~D,~add,~scale,suffix,modulus,row,state,zero,one)
      scan(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,~weights_ok,k,suffix,modulus,ones,zeros,common,occupied,next,zero,one,width,
        advance(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,~weights_ok,suffix,modulus,row,state,zero,one,width,ready,zero_ok,one_ok),zero_ok,one_ok)

def finish(~D: Data,~ok: D -> Data,~add: D -> D -> D,~add_ok: Laws.AddClosed(~D,~ok,~add),
  +need: Nat,state: Free.Totals<D>,+one: D,ready: Totals(~D,~ok,state),one_ok: ok(one)) ->
  ok(Free.finish(~D,~add,need,state,one)):
  Free.Totals{+leading,+lanes} = state
  lane(~D,~ok,need,Free.admit_leading(~D,~add,leading,lanes,one),admit(~D,~ok,~add,~add_ok,leading,lanes,one,ready,one_ok))

def Laws.codec_free_row_count_closed(D,ok,add,scale,lift,add_ok,allowed,scale_ok,weights_ok,rows,suffix,modulus,need,ones,zeros,common,occupied,width,zero,one):
  +z = lift(0n)
  +u = lift(1n)
  +initial : Free.Totals<D> = Free.Totals{True{},Free.zero_bins(~D,z)}
  +result = Free.scan(~D,~add,~scale,rows,suffix,modulus,ones,zeros,common,occupied,initial,z,u)
  finish(~D,~ok,~add,~add_ok,need,result,u,
    scan(~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,~weights_ok,rows,suffix,modulus,ones,zeros,common,occupied,initial,z,u,width,
      (zero,(zero,(zero,zero))),zero,one),one)
