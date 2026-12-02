import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecFiniteSumLaws.bend as Sum
import ./CodecFreeArithmetic.bend as Arithmetic
import ./CodecFreeConvolution.bend as ConvProof
import ./CodecFreeConvolutionLaws.bend as Conv
import ./CodecFreeHistoryLaws.bend as Laws
import ./CodecFreePhysicalLaws.bend as Physical
import ./CodecQuery.bend as Eq
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecWeightedPascalLaws.bend as Pascal
import ./CodecWide.bend as Wide

def attached(+n: Nat,+row: Word(1n+n),layouts: Laws.Histories(n),+tail: Laws.Histories(n)) ->
  {Laws.size(n,Laws.attach(n,row,layouts,tail)) == Nat.add(Laws.size(n,layouts),Laws.size(n,tail)) : Nat}:
  match layouts:
    case Nil{}: {==}
    case Con{_,+rest}:
      Equal.cong(Nat,Nat,x => 1n+x,Laws.size(n,Laws.attach(n,row,rest,tail)),
        Nat.add(Laws.size(n,rest),Laws.size(n,tail)),attached(n,row,rest,tail))

def recorded(+n: Nat,+allowed: Bool,+row: Word(1n+n),+layouts: Laws.Histories(n),+tail: Laws.Histories(n)) ->
  {Laws.size(n,Laws.record(n,allowed,row,layouts,tail)) ==
    Nat.add(Nat.mul(Free.flag(allowed),Laws.size(n,layouts)),Laws.size(n,tail)) : Nat}:
  match allowed:
    case False{}: {==}
    case True{}:
      +mass = Laws.size(n,layouts)
      +rest = Laws.size(n,tail)
      Equal.trans(Nat,Laws.size(n,Laws.attach(n,row,layouts,tail)),Nat.add(mass,rest),Nat.add(Nat.add(mass,0n),rest),
        attached(n,row,layouts,tail),
        Equal.cong(Nat,Nat,norm => Nat.add(norm,rest),mass,Nat.add(mass,0n),ConvProof.trailing_zero(mass)))

def combine(+a: Nat,+b: Nat,+size: Nat,+rest: Nat) ->
  {Nat.add(Nat.mul(a,size),Nat.add(Nat.mul(b,size),rest)) == Nat.add(Nat.mul(Nat.add(a,b),size),rest) : Nat}:
  +left = Nat.mul(a,size)
  +right = Nat.mul(b,size)
  +both = Nat.add(left,right)
  +weighted = Nat.mul(Nat.add(a,b),size)
  Equal.trans(Nat,Nat.add(left,Nat.add(right,rest)),Nat.add(both,rest),Nat.add(weighted,rest),
    Equal.sym(Nat,Nat.add(both,rest),Nat.add(left,Nat.add(right,rest)),A.add_assoc(left,right,rest)),
    Equal.cong(Nat,Nat,v => Nat.add(v,rest),both,weighted,Equal.sym(Nat,weighted,both,Wide.mul_left_sum(a,b,size))))

def score_position(+n: Nat,+query: Physical.Query) -> Pascal.Position<Physical.Query>:
  Pascal.Position{n,0n,query}

def sum_rows(+n: Nat,modulus: Nat,need: Nat,row: Free.Row,words: +List<Words.Bits()>) -> Nat:
  Sum.sum(~Words.Bits(),~Pascal.Position<Physical.Query>,~Pascal.score(~Physical.Query,~(q => filled => Physical.choices(q,filled))),
    words,score_position(n,Physical.Query{1n+n,modulus,need,row}))

def expanded(+n: Nat,+modulus: Nat,+need: Nat,+row: Free.Row,+layouts: Laws.Histories(n),
  words: +List<Words.Bits()>,+tail: Laws.Histories(n)) ->
  {Laws.size(n,Laws.expand(n,modulus,need,row,layouts,words,tail)) ==
    Nat.add(Nat.mul(sum_rows(n,modulus,need,row,words),Laws.size(n,layouts)),Laws.size(n,tail)) : Nat}:
  match row words:
    case _ Nil{}: {==}
    case Free.Row{+zero,+one,+full,+occupied,above} Con{+bits,+rest}:
      +row : Free.Row = Free.Row{zero,one,full,occupied,above}
      +cells = Words.read(n,bits)
      +filled = Cells.count(n,cells)
      +a = Physical.allowed_row(1n+n,modulus,need,zero,full,occupied,filled)
      +b = Physical.allowed_row(1n+n,modulus,need,one,full,occupied,1n+filled)
      +earlier = Laws.expand(n,modulus,need,row,layouts,rest,tail)
      +inner = Laws.record(n,b,WCon{True{},cells},layouts,earlier)
      +outer = Laws.record(n,a,WCon{False{},cells},layouts,inner)
      +mass = Laws.size(n,layouts)
      +remain = sum_rows(n,modulus,need,row,rest)
      +last = Laws.size(n,tail)
      +x = Free.flag(a)
      +y = Free.flag(b)
      +one_count = Nat.mul(y,mass)
      +zero_count = Nat.mul(x,mass)
      +rest_count = Nat.mul(remain,mass)
      +inner_total = Nat.add(one_count,Nat.add(rest_count,last))
      +outer_total = Nat.add(zero_count,inner_total)
      +ready = Nat.add(Nat.add(x,y),remain)
      +query : Physical.Query = Physical.Query{1n+n,modulus,need,row}
      +target = Nat.add(Nat.mul(Nat.add(Physical.choices(query,Nat.add(filled,0n)),remain),mass),last)
      +inner_exact = Equal.trans(Nat,Laws.size(n,inner),Nat.add(one_count,Laws.size(n,earlier)),inner_total,
        recorded(n,b,WCon{True{},cells},layouts,earlier),
        Equal.cong(Nat,Nat,Nat.add(one_count),Laws.size(n,earlier),Nat.add(rest_count,last),
          expanded(n,modulus,need,row,layouts,rest,tail)))
      +coalesced = Equal.trans(Nat,outer_total,Nat.add(zero_count,Nat.add(Nat.mul(Nat.add(y,remain),mass),last)),
        Nat.add(Nat.mul(ready,mass),last),
        Equal.cong(Nat,Nat,Nat.add(zero_count),inner_total,Nat.add(Nat.mul(Nat.add(y,remain),mass),last),
          combine(y,remain,mass,last)),
        Equal.trans(Nat,Nat.add(zero_count,Nat.add(Nat.mul(Nat.add(y,remain),mass),last)),
          Nat.add(Nat.mul(Nat.add(x,Nat.add(y,remain)),mass),last),Nat.add(Nat.mul(ready,mass),last),
          combine(x,Nat.add(y,remain),mass,last),
          Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(k,mass),last),Nat.add(x,Nat.add(y,remain)),ready,
            Equal.sym(Nat,ready,Nat.add(x,Nat.add(y,remain)),A.add_assoc(x,y,remain)))))
      Equal.trans(Nat,Laws.size(n,outer),Nat.add(zero_count,Laws.size(n,inner)),target,
        recorded(n,a,WCon{False{},cells},layouts,inner),
        Equal.trans(Nat,Nat.add(zero_count,Laws.size(n,inner)),outer_total,target,
          Equal.cong(Nat,Nat,Nat.add(zero_count),Laws.size(n,inner),inner_total,inner_exact),
          Equal.trans(Nat,outer_total,Nat.add(Nat.mul(ready,mass),last),target,coalesced,
            Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(Nat.add(Physical.choices(query,k),remain),mass),last),
              filled,Nat.add(filled,0n),ConvProof.trailing_zero(filled)))))

def lane_size(+n: Nat,+need: Nat,+bins: Free.Bins<Laws.Histories(n)>) ->
  {Laws.size(n,Laws.history_bin(n,need,bins)) == Free.bin(~Nat,need,Laws.sizes(n,bins)) : Nat}:
  match need bins:
    case 0n Free.Bins{_,_,_,_}: {==}
    case 1n Free.Bins{_,_,_,_}: {==}
    case 2n Free.Bins{_,_,_,_}: {==}
    case 3n+k Free.Bins{_,_,_,_}: {==}

def output_size(+n: Nat,+modulus: Nat,+target: Nat,+row: Free.Row,+bins: Free.Bins<Laws.Histories(n)>,lanes: +List<Nat>) ->
  {Laws.size(n,Laws.outputs(n,modulus,target,row,bins,lanes)) ==
    Sum.sum(~Nat,~Conv.Rows,~(inputs => lane => Conv.labelled(inputs,lane)),lanes,
      Conv.Rows{n,modulus,target,Laws.sizes(n,bins),row}) : Nat}:
  match lanes:
    case Nil{}: {==}
    case Con{+prior,+rest}:
      +need = Conv.row_residue(modulus,target,prior)
      +history = Laws.history_bin(n,prior,bins)
      +tail = Laws.outputs(n,modulus,target,row,bins,rest)
      +words = Words.words(n)
      +coefficient = sum_rows(n,modulus,need,row,words)
      +group = Nat.mul(coefficient,Laws.size(n,history))
      +terms : Conv.Rows = Conv.Rows{n,modulus,target,Laws.sizes(n,bins),row}
      +head = Conv.labelled(terms,prior)
      +sum = Sum.sum(~Nat,~Conv.Rows,~(inputs => lane => Conv.labelled(inputs,lane)),rest,terms)
      Equal.trans(Nat,Laws.size(n,Laws.outputs(n,modulus,target,row,bins,Con{prior,rest})),
        Nat.add(group,Laws.size(n,tail)),Nat.add(head,sum),expanded(n,modulus,need,row,history,words,tail),
        Eq.sum_exact(group,Laws.size(n,tail),head,sum,
          Equal.cong(Nat,Nat,m => Nat.mul(coefficient,m),Laws.size(n,history),Free.bin(~Nat,prior,Laws.sizes(n,bins)),lane_size(n,prior,bins)),
          output_size(n,modulus,target,row,bins,rest)))

def effective_sizes(+n: Nat,+depth: Nat,+leading: Bool,+bins: Free.Bins<Laws.Histories(n)>) ->
  {Laws.sizes(n,Laws.effective(n,depth,leading,bins)) ==
    Free.admit_leading(~Nat,~Sweep.scalar_add,leading,Laws.sizes(n,bins),1n) : Free.Bins<Nat>}:
  match leading bins:
    case False{} _: {==}
    case True{} Free.Bins{+a,b,c,d}:
      +size = Laws.size(n,a)
      Equal.cong(Nat,Free.Bins<Nat>,k => Free.Bins{k,Laws.size(n,b),Laws.size(n,c),Laws.size(n,d)},
        1n+size,Nat.add(size,1n),Equal.sym(Nat,Nat.add(size,1n),1n+size,
          Equal.trans(Nat,Nat.add(size,1n),1n+Nat.add(size,0n),1n+size,A.add_succ(size,0n),
            Equal.cong(Nat,Nat,k => 1n+k,Nat.add(size,0n),size,A.add_zero(size)))))

def native_weights(+n: Nat,modulus: Nat,row: Free.Row) -> Free.Bins<Nat>:
  Free.coefficients(n,0n,1n,1n+n,modulus,row,Free.zero_bins(~Nat,0n))

def convolve(modulus: Nat,bins: Free.Bins<Nat>,weights: Free.Bins<Nat>) -> Free.Bins<Nat>:
  Free.convolve(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,modulus,bins,weights,0n)

def lane_output(+n: Nat,+radix: Residue.Radix,+target: Nat,+row: Free.Row,+bins: Free.Bins<Laws.Histories(n)>,
  valid: {Nat.is_le(target,Residue.quota(radix)) == True{} : Bool}) ->
  {Free.bin(~Nat,target,convolve(1n+Residue.quota(radix),Laws.sizes(n,bins),native_weights(n,1n+Residue.quota(radix),row))) ==
    Laws.size(n,Laws.outputs(n,1n+Residue.quota(radix),target,row,bins,Conv.lanes(radix))) : Nat}:
  +modulus = {1n+Residue.quota(radix) : Nat}
  +sum = Sum.sum(~Nat,~Conv.Rows,~(inputs => lane => Conv.labelled(inputs,lane)),Conv.lanes(radix),
    Conv.Rows{n,modulus,target,Laws.sizes(n,bins),row})
  +physical = Laws.size(n,Laws.outputs(n,modulus,target,row,bins,Conv.lanes(radix)))
  Equal.trans(Nat,Free.bin(~Nat,target,convolve(modulus,Laws.sizes(n,bins),native_weights(n,modulus,row))),sum,physical,
    Conv.codec_free_advance_physical_lanes(radix,target,n,row,False{},Laws.sizes(n,bins),valid),
    Equal.sym(Nat,physical,sum,output_size(n,modulus,target,row,bins,Conv.lanes(radix))))

def zero_lane_one(+target: Nat,+bins: Free.Bins<Nat>,weights: Free.Bins<Nat>,
  fits: {Nat.is_le(1n,target) == True{} : Bool}) ->
  {Free.bin(~Nat,target,convolve(1n,bins,weights)) == 0n : Nat}:
  match target weights:
    case 0n _: Empty.absurd({Free.bin(~Nat,0n,convolve(1n,bins,weights)) == 0n : Nat},A.false_true(fits))
    case 1n Free.Bins{_,_,_,_}: {==}
    case 2n Free.Bins{_,_,_,_}: {==}
    case 3n+k Free.Bins{_,_,_,_}: {==}

def zero_lane_two(+target: Nat,+bins: Free.Bins<Nat>,weights: Free.Bins<Nat>,
  fits: {Nat.is_le(2n,target) == True{} : Bool}) ->
  {Free.bin(~Nat,target,convolve(2n,bins,weights)) == 0n : Nat}:
  match target weights:
    case 0n _: Empty.absurd({Free.bin(~Nat,0n,convolve(2n,bins,weights)) == 0n : Nat},A.false_true(fits))
    case 1n _: Empty.absurd({Free.bin(~Nat,1n,convolve(2n,bins,weights)) == 0n : Nat},A.false_true(fits))
    case 2n Free.Bins{_,_,_,_}: {==}
    case 3n+k Free.Bins{_,_,_,_}: {==}

def same_bins(+actual: Free.Bins<Nat>,+reference: Free.Bins<Nat>,
  a: {Free.bin(~Nat,0n,actual) == Free.bin(~Nat,0n,reference) : Nat},
  b: {Free.bin(~Nat,1n,actual) == Free.bin(~Nat,1n,reference) : Nat},
  c: {Free.bin(~Nat,2n,actual) == Free.bin(~Nat,2n,reference) : Nat},
  d: {Free.bin(~Nat,3n,actual) == Free.bin(~Nat,3n,reference) : Nat}) ->
  {actual == reference : Free.Bins<Nat>}:
  match actual reference:
    case Free.Bins{w,x,y,z} Free.Bins{p,q,r,s}:
      Arithmetic.bins_exact(w,x,y,z,p,q,r,s,a,b,c,d)

def transfer_sizes(+n: Nat,radix: Residue.Radix,+row: Free.Row,+bins: Free.Bins<Laws.Histories(n)>) ->
  {convolve(1n+Residue.quota(radix),Laws.sizes(n,bins),native_weights(n,1n+Residue.quota(radix),row)) ==
    Laws.sizes(n,Laws.extend_bins(n,radix,row,bins)) : Free.Bins<Nat>}:
  match radix:
    case Residue.Mod1{}:
      +source = Laws.sizes(n,bins)
      +weights = native_weights(n,1n,row)
      same_bins(convolve(1n,source,weights),Laws.sizes(n,Laws.extend_bins(n,Residue.Mod1{},row,bins)),
        lane_output(n,Residue.Mod1{},0n,row,bins,{==}),
        zero_lane_one(1n,source,weights,{==}),zero_lane_one(2n,source,weights,{==}),zero_lane_one(3n,source,weights,{==}))
    case Residue.Mod2{}:
      +source = Laws.sizes(n,bins)
      +weights = native_weights(n,2n,row)
      same_bins(convolve(2n,source,weights),Laws.sizes(n,Laws.extend_bins(n,Residue.Mod2{},row,bins)),
        lane_output(n,Residue.Mod2{},0n,row,bins,{==}),lane_output(n,Residue.Mod2{},1n,row,bins,{==}),
        zero_lane_two(2n,source,weights,{==}),zero_lane_two(3n,source,weights,{==}))
    case Residue.Mod4{}:
      same_bins(convolve(4n,Laws.sizes(n,bins),native_weights(n,4n,row)),Laws.sizes(n,Laws.extend_bins(n,Residue.Mod4{},row,bins)),
        lane_output(n,Residue.Mod4{},0n,row,bins,{==}),lane_output(n,Residue.Mod4{},1n,row,bins,{==}),
        lane_output(n,Residue.Mod4{},2n,row,bins,{==}),lane_output(n,Residue.Mod4{},3n,row,bins,{==}))

def Laws.codec_free_history_advance(n,depth,radix,row,population):
  Laws.Population{+leading,+bins} = population
  +modulus = {1n+Residue.quota(radix) : Nat}
  +grown = Laws.effective(n,depth,leading,bins)
  +start = Laws.sizes(n,grown)
  +native_start = Free.admit_leading(~Nat,~Sweep.scalar_add,leading,Laws.sizes(n,bins),1n)
  +weights = native_weights(n,modulus,row)
  +actual = convolve(modulus,native_start,weights)
  +middle = convolve(modulus,start,weights)
  +reference = Laws.sizes(n,Laws.extend_bins(n,radix,row,grown))
  +empty = Bool.and(leading,Free.may_be_empty(row))
  Equal.cong(Free.Bins<Nat>,Free.Totals<Nat>,v => Free.Totals{empty,v},actual,reference,
    Equal.trans(Free.Bins<Nat>,actual,middle,reference,
      Equal.cong(Free.Bins<Nat>,Free.Bins<Nat>,v => convolve(modulus,v,weights),native_start,start,
        Equal.sym(Free.Bins<Nat>,start,native_start,effective_sizes(n,depth,leading,bins))),
      transfer_sizes(n,radix,row,grown)))

def scan_exact(+n: Nat,+left: Nat,+depth: Nat,+radix: Residue.Radix,+context: Trace.Context,+population: Laws.Population<n>) ->
  {Laws.scalar_scan(n,left,radix,context,Laws.counts(n,population)) ==
    Laws.counts(n,Laws.run(n,left,depth,radix,context,population)) : Free.Totals<Nat>}:
  match left context:
    case 0n Trace.Context{_,_,_,_,_,_}: {==}
    case 1n++k Trace.Context{cap,quota,ones,zeros,common,occupied}:
      +context : Trace.Context = Trace.Context{cap,quota,ones,zeros,common,occupied}
      +row = Trace.row(context,k)
      +step = Laws.advance(n,depth,radix,row,population)
      +native = Free.advance(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,n,1n+Residue.quota(radix),row,Laws.counts(n,population),0n,1n)
      +projected = Laws.counts(n,step)
      +result = Laws.counts(n,Laws.run(n,k,1n+depth,radix,context,step))
      Equal.trans(Free.Totals<Nat>,Laws.scalar_scan(n,k,radix,context,native),Laws.scalar_scan(n,k,radix,context,projected),result,
        Equal.cong(Free.Totals<Nat>,Free.Totals<Nat>,s => Laws.scalar_scan(n,k,radix,context,s),native,projected,
          Laws.codec_free_history_advance(n,depth,radix,row,population)),
        scan_exact(n,k,1n+depth,radix,context,step))

def finish_size(+n: Nat,+rows: Nat,+need: Nat,population: Laws.Population<n>) ->
  {Free.finish(~Nat,~Sweep.scalar_add,need,Laws.counts(n,population),1n) ==
    Laws.size(n,Laws.readout(n,rows,need,population)) : Nat}:
  Laws.Population{+leading,+bins} = population
  +grown = Laws.effective(n,rows,leading,bins)
  +a = Laws.sizes(n,grown)
  +b = Free.admit_leading(~Nat,~Sweep.scalar_add,leading,Laws.sizes(n,bins),1n)
  +result = Laws.size(n,Laws.history_bin(n,need,grown))
  Equal.trans(Nat,Free.bin(~Nat,need,b),Free.bin(~Nat,need,a),result,
    Equal.cong(Free.Bins<Nat>,Nat,v => Free.bin(~Nat,need,v),b,a,
      Equal.sym(Free.Bins<Nat>,a,b,effective_sizes(n,rows,leading,bins))),
    Equal.sym(Nat,result,Free.bin(~Nat,need,a),lane_size(n,need,grown)))

def Laws.codec_free_history_count(n,rows,radix,need,ones,zeros,common,occupied):
  +context : Trace.Context = Trace.Context{0n,Residue.quota(radix),ones,zeros,common,occupied}
  +seed : Laws.Population<n> = Laws.Population{True{},Free.Bins{[],[],[],[]}}
  +history = Laws.run(n,rows,0n,radix,context,seed)
  +actual = Laws.scalar_scan(n,rows,radix,context,Laws.counts(n,seed))
  +model = Laws.counts(n,history)
  Equal.trans(Nat,Free.finish(~Nat,~Sweep.scalar_add,need,actual,1n),Free.finish(~Nat,~Sweep.scalar_add,need,model,1n),
    Laws.size(n,Laws.readout(n,rows,need,history)),
    Equal.cong(Free.Totals<Nat>,Nat,s => Free.finish(~Nat,~Sweep.scalar_add,need,s,1n),actual,model,scan_exact(n,rows,0n,radix,context,seed)),
    finish_size(n,rows,need,history))
