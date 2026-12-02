import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecFreeNormalLaws.bend as Laws

def Lanes(~E: Data,~D: Data,~ok: E -> D -> Data,+env: E,lanes: Free.Bins<D>) -> Data:
  Free.Bins{a,b,c,d} = lanes
  Sigma<&2,&2,ok(env,a),_ => Sigma<&2,&2,ok(env,b),_ => Sigma<&2,&2,ok(env,c),_ => ok(env,d)>>>

def Totals(~E: Data,~D: Data,~ok: E -> D -> Data,+env: E,state: Free.Totals<D>) -> Data:
  Free.Totals{_,lanes} = state
  Lanes(~E,~D,~ok,env,lanes)

def lane(~E: Data,~D: Data,~ok: E -> D -> Data,+env: E,at: Nat,values: Free.Bins<D>,ready: Lanes(~E,~D,~ok,env,values)) ->
  ok(env,Free.bin(~D,at,values)):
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

def all_weights(~E: Data,~allowed: E -> Nat -> Data,+env: E,+weights: Free.Bins<Nat>,a: allowed(env,Free.bin(~Nat,0n,weights)),
  b: allowed(env,Free.bin(~Nat,1n,weights)),c: allowed(env,Free.bin(~Nat,2n,weights)),d: allowed(env,Free.bin(~Nat,3n,weights))) ->
  Lanes(~E,~Nat,~allowed,env,weights):
  match weights:
    case Free.Bins{_,_,_,_}: (a,(b,(c,d)))

def two(~E: Data,~D: Data,~ok: E -> D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~E,~D,~ok,~add),~allowed: E -> Nat -> Data,~scale_ok: Laws.ScaleClosed(~E,~D,~ok,~scale,~allowed),
  +env: E,+a: Nat,+b: Nat,+x: D,+y: D,
  small_a: allowed(env,a),small_b: allowed(env,b),
  x_ok: ok(env,x),y_ok: ok(env,y)) -> ok(env,add(scale(a,x),scale(b,y))):
  add_ok(env,scale(a,x),scale(b,y),scale_ok(env,a,x,small_a,x_ok),scale_ok(env,b,y,small_b,y_ok))

def dot(~E: Data,~D: Data,~ok: E -> D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~E,~D,~ok,~add),~allowed: E -> Nat -> Data,~scale_ok: Laws.ScaleClosed(~E,~D,~ok,~scale,~allowed),
  +env: E,lanes: Free.Bins<D>,+weights: Free.Bins<Nat>,+a: Nat,+b: Nat,+c: Nat,+d: Nat,
  +bounded: Lanes(~E,~Nat,~allowed,env,weights),ready: Lanes(~E,~D,~ok,env,lanes)) ->
  ok(env,Free.dot_four(~D,~add,~scale,lanes,Free.bin(~Nat,a,weights),Free.bin(~Nat,b,weights),Free.bin(~Nat,c,weights),Free.bin(~Nat,d,weights))):
  Free.Bins{+x,+y,+z,+w} = lanes
  (x_ok,(y_ok,(z_ok,w_ok))) = ready
  +u = Free.bin(~Nat,a,weights)
  +v = Free.bin(~Nat,b,weights)
  +s = Free.bin(~Nat,c,weights)
  +t = Free.bin(~Nat,d,weights)
  add_ok(env,add(scale(u,x),scale(v,y)),add(scale(s,z),scale(t,w)),
    two(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,u,v,x,y,lane(~E,~Nat,~allowed,env,a,weights,bounded),lane(~E,~Nat,~allowed,env,b,weights,bounded),x_ok,y_ok),
    two(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,s,t,z,w,lane(~E,~Nat,~allowed,env,c,weights,bounded),lane(~E,~Nat,~allowed,env,d,weights,bounded),z_ok,w_ok))

def Four(~E: Data,~D: Data,~ok: E -> D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,+env: E,+lanes: Free.Bins<D>,+weights: Free.Bins<Nat>) -> Data:
  +a = Free.bin(~Nat,0n,weights)
  +b = Free.bin(~Nat,1n,weights)
  +c = Free.bin(~Nat,2n,weights)
  +d = Free.bin(~Nat,3n,weights)
  Lanes(~E,~D,~ok,env,Free.Bins{
    Free.dot_four(~D,~add,~scale,lanes,a,d,c,b),Free.dot_four(~D,~add,~scale,lanes,b,a,d,c),
    Free.dot_four(~D,~add,~scale,lanes,c,b,a,d),Free.dot_four(~D,~add,~scale,lanes,d,c,b,a)})

def four(~E: Data,~D: Data,~ok: E -> D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~E,~D,~ok,~add),~allowed: E -> Nat -> Data,~scale_ok: Laws.ScaleClosed(~E,~D,~ok,~scale,~allowed),
  +env: E,+lanes: Free.Bins<D>,+weights: Free.Bins<Nat>,+bounded: Lanes(~E,~Nat,~allowed,env,weights),+ready: Lanes(~E,~D,~ok,env,lanes)) ->
  Four(~E,~D,~ok,~add,~scale,env,lanes,weights):
  (dot(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,lanes,weights,0n,3n,2n,1n,bounded,ready),
    (dot(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,lanes,weights,1n,0n,3n,2n,bounded,ready),
      (dot(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,lanes,weights,2n,1n,0n,3n,bounded,ready),
        dot(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,lanes,weights,3n,2n,1n,0n,bounded,ready))))

def convolve(~E: Data,~D: Data,~ok: E -> D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~E,~D,~ok,~add),~allowed: E -> Nat -> Data,~scale_ok: Laws.ScaleClosed(~E,~D,~ok,~scale,~allowed),
  +env: E,modulus: Nat,+lanes: Free.Bins<D>,+weights: Free.Bins<Nat>,+zero: D,+bounded: Lanes(~E,~Nat,~allowed,env,weights),
  ready: Lanes(~E,~D,~ok,env,lanes),+zero_ok: ok(env,zero)) ->
  Lanes(~E,~D,~ok,env,Free.convolve(~D,~add,~scale,modulus,lanes,weights,zero)):
  match modulus lanes weights:
    case 1n Free.Bins{+a,_,_,_} Free.Bins{+u,_,_,_}:
      (a_ok,_) = ready
      (scale_ok(env,u,a,lane(~E,~Nat,~allowed,env,0n,weights,bounded),a_ok),(zero_ok,(zero_ok,zero_ok)))
    case 2n Free.Bins{+a,+b,_,_} Free.Bins{+u,+v,_,_}:
      (+a_ok,(+b_ok,_)) = ready
      +first = lane(~E,~Nat,~allowed,env,0n,weights,bounded)
      +second = lane(~E,~Nat,~allowed,env,1n,weights,bounded)
      (two(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,u,v,a,b,first,second,a_ok,b_ok),
        (two(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,v,u,a,b,second,first,a_ok,b_ok),(zero_ok,zero_ok)))
    case 0n _ Free.Bins{+a,+b,+c,+d}:
      four(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,lanes,Free.Bins{a,b,c,d},bounded,ready)
    case 3n+k _ Free.Bins{+a,+b,+c,+d}:
      four(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,lanes,Free.Bins{a,b,c,d},bounded,ready)

def admit(~E: Data,~D: Data,~ok: E -> D -> Data,~add: D -> D -> D,~add_ok: Laws.AddClosed(~E,~D,~ok,~add),
  +env: E,leading: Bool,+lanes: Free.Bins<D>,+one: D,ready: Lanes(~E,~D,~ok,env,lanes),one_ok: ok(env,one)) ->
  Lanes(~E,~D,~ok,env,Free.admit_leading(~D,~add,leading,lanes,one)):
  match leading lanes:
    case False{} _: ready
    case True{} Free.Bins{+a,_,_,_}:
      (a_ok,other) = ready
      (add_ok(env,a,one,a_ok,one_ok),other)

def advance(~E: Data,~D: Data,~ok: E -> D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~E,~D,~ok,~add),~allowed: E -> Nat -> Data,~scale_ok: Laws.ScaleClosed(~E,~D,~ok,~scale,~allowed),~weights_ok: Laws.WeightsClosed(~E,~allowed),
  +env: E,+suffix: Nat,+modulus: Nat,+row: Free.Row,+state: Free.Totals<D>,+zero: D,+one: D,
  +width: {Nat.is_le(suffix,13n) == True{} : Bool},ready: Totals(~E,~D,~ok,env,state),zero_ok: ok(env,zero),one_ok: ok(env,one)) ->
  Totals(~E,~D,~ok,env,Free.advance(~D,~add,~scale,suffix,modulus,row,state,zero,one)):
  Free.Totals{+leading,+lanes} = state
  +weights = Free.coefficients(suffix,0n,1n,1n+suffix,modulus,row,Free.zero_bins(~Nat,0n))
  +source = Free.admit_leading(~D,~add,leading,lanes,one)
  convolve(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,env,modulus,source,weights,zero,
    all_weights(~E,~allowed,env,weights,weights_ok(env,suffix,modulus,row,0n,width),weights_ok(env,suffix,modulus,row,1n,width),
      weights_ok(env,suffix,modulus,row,2n,width),weights_ok(env,suffix,modulus,row,3n,width)),
    admit(~E,~D,~ok,~add,~add_ok,env,leading,lanes,one,ready,one_ok),zero_ok)

def scan(~E: Data,~D: Data,~ok: E -> D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~add_ok: Laws.AddClosed(~E,~D,~ok,~add),~allowed: E -> Nat -> Data,~scale_ok: Laws.ScaleClosed(~E,~D,~ok,~scale,~allowed),~weights_ok: Laws.WeightsClosed(~E,~allowed),
  +env: E,rows: Nat,+suffix: Nat,+modulus: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,
  +state: Free.Totals<D>,+zero: D,+one: D,+width: {Nat.is_le(suffix,13n) == True{} : Bool},
  ready: Totals(~E,~D,~ok,env,state),+zero_ok: ok(env,zero),+one_ok: ok(env,one)) ->
  Totals(~E,~D,~ok,env,Free.scan(~D,~add,~scale,rows,suffix,modulus,ones,zeros,common,occupied,state,zero,one)):
  match rows:
    case 0n: ready
    case 1n++k:
      +row = Free.row_masks(k,ones,zeros,common,occupied)
      +next = Free.advance(~D,~add,~scale,suffix,modulus,row,state,zero,one)
      scan(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,~weights_ok,env,k,suffix,modulus,ones,zeros,common,occupied,next,zero,one,width,
        advance(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,~weights_ok,env,suffix,modulus,row,state,zero,one,width,ready,zero_ok,one_ok),zero_ok,one_ok)

def finish(~E: Data,~D: Data,~ok: E -> D -> Data,~add: D -> D -> D,~add_ok: Laws.AddClosed(~E,~D,~ok,~add),
  +env: E,+need: Nat,state: Free.Totals<D>,+one: D,ready: Totals(~E,~D,~ok,env,state),one_ok: ok(env,one)) ->
  ok(env,Free.finish(~D,~add,need,state,one)):
  Free.Totals{+leading,+lanes} = state
  lane(~E,~D,~ok,env,need,Free.admit_leading(~D,~add,leading,lanes,one),admit(~E,~D,~ok,~add,~add_ok,env,leading,lanes,one,ready,one_ok))

def Laws.codec_free_row_count_closed(E,D,ok,add,scale,lift,add_ok,allowed,scale_ok,weights_ok,env,rows,suffix,modulus,need,ones,zeros,common,occupied,width,zero,one):
  +z = lift(0n)
  +u = lift(1n)
  +initial : Free.Totals<D> = Free.Totals{True{},Free.zero_bins(~D,z)}
  +result = Free.scan(~D,~add,~scale,rows,suffix,modulus,ones,zeros,common,occupied,initial,z,u)
  finish(~E,~D,~ok,~add,~add_ok,env,need,result,u,
    scan(~E,~D,~ok,~add,~scale,~add_ok,~allowed,~scale_ok,~weights_ok,env,rows,suffix,modulus,ones,zeros,common,occupied,initial,z,u,width,
      (zero,(zero,(zero,zero))),zero,one),one)
