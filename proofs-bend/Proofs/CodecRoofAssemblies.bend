import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ./CodecRoofWeightedPolynomial.bend as JoinProof
import ./CodecRoofWeightedPolynomialLaws.bend as Join
import ./BoardCodec.bend as BoardProof
import ./Arithmetic.bend as A
import ./BoardCodecLaws.bend as Tables
import ./CodecQuery.bend as Query
import ./CodecRoofLowerAddressLaws.bend as Address
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofPhysicalRow.bend as RowProof
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecRoofAssembliesLaws.bend as Laws

def append_length(~D: Data,+a: +List<D>,+b: +List<D>) ->
  {List.length(&2,D,List.append(&2,D,a,b)) == Nat.add(List.length(&2,D,a),List.length(&2,D,b)) : Nat}:
  match a:
    case Nil{}: {==}
    case Con{_,+rest}:
      +left = List.length(&2,D,List.append(&2,D,rest,b))
      +right = Nat.add(List.length(&2,D,rest),List.length(&2,D,b))
      Equal.cong(Nat,Nat,n => 1n+n,left,right,append_length(~D,rest,b))

def prefix_length(+bit: Bool,+rows: Laws.BitRows()) ->
  {List.length(&2,+List<Bool>,Laws.prefix(bit,rows)) == List.length(&2,+List<Bool>,rows) : Nat}:
  match rows:
    case Nil{}: {==}
    case Con{_,+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,+List<Bool>,Laws.prefix(bit,rest)),List.length(&2,+List<Bool>,rest),
        prefix_length(bit,rest))

def emit_leaf(+total: Nat,bit: Bool,same: {total == Board.size(bit) : Nat}) ->
  {List.length(&2,+List<Bool>,Laws.leaf(bit)) == total : Nat}:
  match bit:
    case False{}: Equal.sym(Nat,total,0n,same)
    case True{}: Equal.sym(Nat,total,1n,same)

def emit_branch(+n: Nat,+total: Nat,+zero: Board.Table<n>,+one: Board.Table<n>,
  same: {total == Nat.add(Board.count(n,zero),Board.count(n,one)) : Nat},
  z: {List.length(&2,+List<Bool>,Laws.words(n,zero)) == Board.count(n,zero) : Nat},
  o: {List.length(&2,+List<Bool>,Laws.words(n,one)) == Board.count(n,one) : Nat}) ->
  {List.length(&2,+List<Bool>,Laws.words(1n+n,Board.Table{total,Board.Fork{zero,one}})) == total : Nat}:
  +z_words = Laws.words(n,zero)
  +o_words = Laws.words(n,one)
  +a = Laws.prefix(False{},z_words)
  +b = Laws.prefix(True{},o_words)
  +az = List.length(&2,+List<Bool>,a)
  +bo = List.length(&2,+List<Bool>,b)
  +zc = Board.count(n,zero)
  +oc = Board.count(n,one)
  Equal.trans(Nat,List.length(&2,+List<Bool>,List.append(&2,+List<Bool>,a,b)),Nat.add(az,bo),total,
    append_length(~(+List<Bool>),a,b),
    Equal.trans(Nat,Nat.add(az,bo),Nat.add(zc,oc),total,
      Query.sum_exact(az,bo,zc,oc,
        Equal.trans(Nat,az,List.length(&2,+List<Bool>,z_words),zc,prefix_length(False{},z_words),z),
        Equal.trans(Nat,bo,List.length(&2,+List<Bool>,o_words),oc,prefix_length(True{},o_words),o)),
      Equal.sym(Nat,total,Nat.add(zc,oc),same)))

def emit_counted(+n: Nat,+total: Nat,+zero: Board.Table<n>,+one: Board.Table<n>,
  checked: Tables.Counted(1n+n,Board.Table{total,Board.Fork{zero,one}}),
  count_zero: Tables.Counted(n,zero) -> {List.length(&2,+List<Bool>,Laws.words(n,zero)) == Board.count(n,zero) : Nat},
  count_one: Tables.Counted(n,one) -> {List.length(&2,+List<Bool>,Laws.words(n,one)) == Board.count(n,one) : Nat}) ->
  {List.length(&2,+List<Bool>,Laws.words(1n+n,Board.Table{total,Board.Fork{zero,one}})) == total : Nat}:
  (same,(z,o)) = checked
  emit_branch(n,total,zero,one,same,count_zero(z),count_one(o))

def Laws.codec_roof_assembly_row_words_count(n,table,checked):
  match n table:
    case 0n Board.Table{total,bit}: emit_leaf(total,bit,checked)
    case 1n++k Board.Table{total,Board.Fork{+zero,+one}}:
      emit_counted(k,total,zero,one,checked,
        proof => Laws.codec_roof_assembly_row_words_count(k,zero,proof),
        proof => Laws.codec_roof_assembly_row_words_count(k,one,proof))

def copies_appended(+word: +List<Bool>,+a: Laws.BitRows(),+b: Laws.BitRows()) ->
  {Laws.copies(word,List.append(&2,+List<Bool>,a,b)) == Nat.add(Laws.copies(word,a),Laws.copies(word,b)) : Nat}:
  match a:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +hit = Board.size(Laws.same_word(word,head))
      +tail = Laws.copies(word,rest)
      +more = Laws.copies(word,b)
      +merged = Laws.copies(word,List.append(&2,+List<Bool>,rest,b))
      Equal.trans(Nat,Nat.add(hit,merged),Nat.add(hit,Nat.add(tail,more)),Nat.add(Nat.add(hit,tail),more),
        Equal.cong(Nat,Nat,n => Nat.add(hit,n),merged,Nat.add(tail,more),copies_appended(word,rest,b)),
        Equal.sym(Nat,Nat.add(Nat.add(hit,tail),more),Nat.add(hit,Nat.add(tail,more)),A.add_assoc(hit,tail,more)))

def zeroes_copies(+word: +List<Bool>,+rows: Laws.BitRows()) ->
  {Laws.copies(Con{False{},word},Laws.prefix(False{},rows)) == Laws.copies(word,rows) : Nat}:
  match rows:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +hit = Board.size(Laws.same_word(word,head))
      Equal.cong(Nat,Nat,c => Nat.add(hit,c),Laws.copies(Con{False{},word},Laws.prefix(False{},rest)),Laws.copies(word,rest),
        zeroes_copies(word,rest))

def ones_copies(+word: +List<Bool>,+rows: Laws.BitRows()) ->
  {Laws.copies(Con{True{},word},Laws.prefix(True{},rows)) == Laws.copies(word,rows) : Nat}:
  match rows:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +hit = Board.size(Laws.same_word(word,head))
      Equal.cong(Nat,Nat,c => Nat.add(hit,c),Laws.copies(Con{True{},word},Laws.prefix(True{},rest)),Laws.copies(word,rest),
        ones_copies(word,rest))

def zero_not_one(+word: +List<Bool>,+rows: Laws.BitRows()) ->
  {Laws.copies(Con{False{},word},Laws.prefix(True{},rows)) == 0n : Nat}:
  match rows:
    case Nil{}: {==}
    case Con{_,rest}: zero_not_one(word,rest)

def one_not_zero(+word: +List<Bool>,+rows: Laws.BitRows()) ->
  {Laws.copies(Con{True{},word},Laws.prefix(False{},rows)) == 0n : Nat}:
  match rows:
    case Nil{}: {==}
    case Con{_,rest}: one_not_zero(word,rest)

def blank_copies(bit: Bool) -> {Laws.copies([],Laws.leaf(bit)) == Board.size(bit) : Nat}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def Laws.codec_roof_assembly_row_word_copies(n,table,word):
  match n table word:
    case 0n Board.Table{_,accepts} WNil{}: blank_copies(accepts)
    case 1n++k Board.Table{_,Board.Fork{+zero,+one}} WCon{False{},+tail}:
      +bits = Laws.bits(k,tail)
      +z = Laws.words(k,zero)
      +o = Laws.words(k,one)
      +a = Laws.prefix(False{},z)
      +b = Laws.prefix(True{},o)
      +word : +List<Bool> = Con{False{},bits}
      +left = Laws.copies(word,a)
      +right = Laws.copies(word,b)
      +prior = Laws.copies(bits,z)
      +expected = Board.size(Board.accepted(k,zero,tail))
      Equal.trans(Nat,Laws.copies(word,List.append(&2,+List<Bool>,a,b)),Nat.add(left,right),expected,copies_appended(word,a,b),
        Equal.trans(Nat,Nat.add(left,right),Nat.add(prior,0n),expected,
          Query.sum_exact(left,right,prior,0n,zeroes_copies(bits,z),zero_not_one(bits,o)),
          Equal.trans(Nat,Nat.add(prior,0n),prior,expected,A.add_zero(prior),Laws.codec_roof_assembly_row_word_copies(k,zero,tail))))
    case 1n++k Board.Table{_,Board.Fork{+zero,+one}} WCon{True{},+tail}:
      +bits = Laws.bits(k,tail)
      +z = Laws.words(k,zero)
      +o = Laws.words(k,one)
      +a = Laws.prefix(False{},z)
      +b = Laws.prefix(True{},o)
      +word : +List<Bool> = Con{True{},bits}
      +left = Laws.copies(word,a)
      +right = Laws.copies(word,b)
      +prior = Laws.copies(bits,o)
      +expected = Board.size(Board.accepted(k,one,tail))
      Equal.trans(Nat,Laws.copies(word,List.append(&2,+List<Bool>,a,b)),Nat.add(left,right),expected,copies_appended(word,a,b),
        Equal.trans(Nat,Nat.add(left,right),prior,expected,
          Query.sum_exact(left,right,0n,prior,one_not_zero(bits,z),ones_copies(bits,o)),
          Laws.codec_roof_assembly_row_word_copies(k,one,tail)))

def deny_counted(n: Nat) -> Tables.Counted(n,Row.deny(n)):
  match n:
    case 0n: {==}
    case 1n++k:
      +checked = deny_counted(k)
      ({==},(checked,checked))

def row_counted(+cells: +List<Row.Cell>,+picked: Nat) -> Tables.Counted(Row.width(cells),Row.table(cells,picked)):
  match cells picked:
    case Nil{} 0n: {==}
    case Nil{} 1n+k: {==}
    case Con{Row.Conflict{},rest} _: deny_counted(1n+Row.width(rest))
    case Con{Row.Vacant{},+rest} k: ({==},(row_counted(rest,k),deny_counted(Row.width(rest))))
    case Con{Row.Filled{},+rest} k: ({==},(deny_counted(Row.width(rest)),row_counted(rest,k)))
    case Con{Row.Free{},+rest} 0n: ({==},(row_counted(rest,0n),deny_counted(Row.width(rest))))
    case Con{Row.Free{},+rest} 1n++k: ({==},(row_counted(rest,1n+k),row_counted(rest,k)))

def selected_length(yes: Bool,+rows: Laws.BitRows(),+count: Nat,
  proof: {List.length(&2,+List<Bool>,rows) == count : Nat}) ->
  {List.length(&2,+List<Bool>,Laws.eligible(yes,rows)) == Count.keep_weight(yes,count) : Nat}:
  match yes:
    case False{}: {==}
    case True{}: proof

def group_exact(+limit: Nat,+masks: +List<Row.Cell>,+picked: Nat) ->
  {Laws.weight(Laws.group(limit,masks,picked)) == Row.physical_term(limit,masks,picked) : Count.Term}:
  +cells = Nat.add(Row.forced_count(masks),picked)
  +n = Row.width(masks)
  +table = Row.table(masks,picked)
  +accepts = Bool.and(Nat.is_lt(0n,cells),Nat.is_lt(cells,limit))
  +rows = Laws.words(n,table)
  +count = Row.completions(masks,picked)
  Equal.cong(Nat,Count.Term,w => Count.Term{cells,w},List.length(&2,+List<Bool>,Laws.eligible(accepts,rows)),Count.keep_weight(accepts,count),
    selected_length(accepts,rows,count,Laws.codec_roof_assembly_row_words_count(n,table,row_counted(masks,picked))))

def groups_exact(+limit: Nat,+masks: +List<Row.Cell>,spare: Nat,+picked: Nat,+prior: +List<Laws.Group>) ->
  {Laws.weights(Laws.row_groups(limit,masks,spare,picked,prior)) ==
    Row.enumerate(limit,masks,spare,picked,Laws.weights(prior)) : +List<Count.Term>}:
  match spare:
    case 0n: Equal.cong(Count.Term,+List<Count.Term>,t => Con{t,Laws.weights(prior)},
      Laws.weight(Laws.group(limit,masks,picked)),Row.physical_term(limit,masks,picked),group_exact(limit,masks,picked))
    case 1n++k:
      +head = Laws.group(limit,masks,picked)
      +a = Laws.weight(head)
      +b = Row.physical_term(limit,masks,picked)
      +tail = Laws.weights(prior)
      Equal.trans(+List<Count.Term>,Laws.weights(Laws.row_groups(limit,masks,k,1n+picked,Con{head,prior})),
        Row.enumerate(limit,masks,k,1n+picked,Con{a,tail}),Row.enumerate(limit,masks,k,1n+picked,Con{b,tail}),
        groups_exact(limit,masks,k,1n+picked,Con{head,prior}),
        Equal.cong(Count.Term,+List<Count.Term>,t => Row.enumerate(limit,masks,k,1n+picked,Con{t,tail}),a,b,group_exact(limit,masks,picked)))

def Laws.codec_roof_assembly_row_groups_exact(limit,masks):
  groups_exact(limit,masks,Row.free_count(masks),0n,[])

def attached_length(+row: +List<Bool>,+before: +List<Laws.Layout>) ->
  {List.length(&2,Laws.Layout,Laws.attach(row,before)) == List.length(&2,Laws.Layout,before) : Nat}:
  match before:
    case Nil{}: {==}
    case Con{_,+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Laws.Layout,Laws.attach(row,rest)),List.length(&2,Laws.Layout,rest),
        attached_length(row,rest))

def extended_length(+rows: Laws.BitRows(),+before: +List<Laws.Layout>) ->
  {List.length(&2,Laws.Layout,Laws.extend(rows,before)) ==
    Nat.mul(List.length(&2,+List<Bool>,rows),List.length(&2,Laws.Layout,before)) : Nat}:
  match rows:
    case Nil{}: {==}
    case Con{+row,+rest}:
      +a = Laws.attach(row,before)
      +b = Laws.extend(rest,before)
      +left = List.length(&2,Laws.Layout,a)
      +right = List.length(&2,Laws.Layout,b)
      +n = List.length(&2,Laws.Layout,before)
      Equal.trans(Nat,List.length(&2,Laws.Layout,List.append(&2,Laws.Layout,a,b)),Nat.add(left,right),
        Nat.add(n,Nat.mul(List.length(&2,+List<Bool>,rest),n)),append_length(~Laws.Layout,a,b),
        Query.sum_exact(left,right,n,Nat.mul(List.length(&2,+List<Bool>,rest),n),attached_length(row,before),extended_length(rest,before)))

def pair_length(yes: Bool,+rows: Laws.BitRows(),+before: +List<Laws.Layout>) ->
  {List.length(&2,Laws.Layout,Laws.pair_if(yes,rows,before)) ==
    Bool.pick(Nat,yes,Nat.mul(List.length(&2,+List<Bool>,rows),List.length(&2,Laws.Layout,before)),0n) : Nat}:
  match yes:
    case False{}: {==}
    case True{}: extended_length(rows,before)

def row_length(+wanted: Nat,+index: Nat,+before: +List<Laws.Layout>,+groups: +List<Laws.Group>) ->
  {List.length(&2,Laws.Layout,Laws.finish_row(wanted,index,before,groups)) ==
    Address.count(wanted,index,List.length(&2,Laws.Layout,before),Laws.weights(groups)) : Nat}:
  match groups:
    case Nil{}: {==}
    case Con{Laws.Group{+cells,+rows},+rest}:
      +yes = Nat.is_eq(Nat.add(index,cells),wanted)
      +a = Laws.pair_if(yes,rows,before)
      +b = Laws.finish_row(wanted,index,before,rest)
      +left = List.length(&2,Laws.Layout,a)
      +right = List.length(&2,Laws.Layout,b)
      +prior = List.length(&2,Laws.Layout,before)
      +term = Address.term(wanted,index,cells,List.length(&2,+List<Bool>,rows),prior)
      +tail = Address.count(wanted,index,prior,Laws.weights(rest))
      Equal.trans(Nat,List.length(&2,Laws.Layout,List.append(&2,Laws.Layout,a,b)),Nat.add(left,right),Nat.add(term,tail),
        append_length(~Laws.Layout,a,b),Query.sum_exact(left,right,term,tail,pair_length(yes,rows,before),row_length(wanted,index,before,rest)))

def at_length(index: Nat,+values: +List<+List<Laws.Layout>>) ->
  {List.length(&2,Laws.Layout,Laws.at(index,values)) == Polynomial.at(index,Laws.lengths(values)) : Nat}:
  match index values:
    case _ Nil{}: {==}
    case 0n Con{_,_}: {==}
    case 1n+k Con{_,rest}: at_length(k,rest)

def bucket_length(+before: Laws.Bins,+index: Nat) ->
  {List.length(&2,Laws.Layout,Laws.bucket(before,index)) == Polynomial.coefficient(Laws.sizes(before),index) : Nat}:
  match before index:
    case Laws.Seed{} 0n: {==}
    case Laws.Seed{} 1n+k: {==}
    case Laws.Bins{values} k: at_length(k,values)

def source_exact(+wanted: Nat,+index: Nat,+before: Laws.Bins,+groups: +List<Laws.Group>) ->
  {List.length(&2,Laws.Layout,Laws.finish_row(wanted,index,Laws.bucket(before,index),groups)) ==
    Address.count(wanted,index,Polynomial.coefficient(Laws.sizes(before),index),Laws.weights(groups)) : Nat}:
  +layouts = Laws.bucket(before,index)
  +terms = Laws.weights(groups)
  +a = List.length(&2,Laws.Layout,layouts)
  +b = Polynomial.coefficient(Laws.sizes(before),index)
  Equal.trans(Nat,List.length(&2,Laws.Layout,Laws.finish_row(wanted,index,layouts,groups)),
    Address.count(wanted,index,a,terms),Address.count(wanted,index,b,terms),row_length(wanted,index,layouts,groups),
    Equal.cong(Nat,Nat,n => Address.count(wanted,index,n,terms),a,b,bucket_length(before,index)))

def combined_length(+wanted: Nat,left: Nat,+index: Nat,+before: Laws.Bins,+groups: +List<Laws.Group>) ->
  {List.length(&2,Laws.Layout,Laws.combine(wanted,left,index,before,groups)) ==
    Polynomial.convolve(wanted,left,index,Laws.sizes(before),Laws.weights(groups)) : Nat}:
  match left:
    case 0n: {==}
    case 1n++k:
      +a = Laws.finish_row(wanted,index,Laws.bucket(before,index),groups)
      +b = Laws.combine(wanted,k,1n+index,before,groups)
      +left_size = List.length(&2,Laws.Layout,a)
      +right_size = List.length(&2,Laws.Layout,b)
      +table = Laws.sizes(before)
      +terms = Laws.weights(groups)
      +head = Address.count(wanted,index,Polynomial.coefficient(table,index),terms)
      +tail = Polynomial.convolve(wanted,k,1n+index,table,terms)
      Equal.trans(Nat,List.length(&2,Laws.Layout,List.append(&2,Laws.Layout,a,b)),Nat.add(left_size,right_size),Nat.add(head,tail),
        append_length(~Laws.Layout,a,b),Query.sum_exact(left_size,right_size,head,tail,source_exact(wanted,index,before,groups),
          combined_length(wanted,k,1n+index,before,groups)))

def tabulated_length(+slots: Nat,left: Nat,+index: Nat,+before: Laws.Bins,+groups: +List<Laws.Group>) ->
  {Laws.lengths(Laws.tabulate(slots,left,index,before,groups)) ==
    Polynomial.row_coefficients(slots,left,index,Laws.sizes(before),Laws.weights(groups)) : +List<Nat>}:
  match left:
    case 0n: {==}
    case 1n++k:
      +a = List.length(&2,Laws.Layout,Laws.combine(index,slots,0n,before,groups))
      +b = Laws.lengths(Laws.tabulate(slots,k,1n+index,before,groups))
      +table = Laws.sizes(before)
      +terms = Laws.weights(groups)
      +c = Polynomial.convolve(index,slots,0n,table,terms)
      +d = Polynomial.row_coefficients(slots,k,1n+index,table,terms)
      Equal.trans(+List<Nat>,Con{a,b},Con{c,b},Con{c,d},
        Equal.cong(Nat,+List<Nat>,n => Con{n,b},a,c,combined_length(index,slots,0n,before,groups)),
        Equal.cong(+List<Nat>,+List<Nat>,n => Con{c,n},b,d,tabulated_length(slots,k,1n+index,before,groups)))

def assembled_step(+slots: Nat,+limit: Nat,+before: Laws.Bins,+masks: +List<Row.Cell>) ->
  {Laws.sizes(Laws.Bins{Laws.tabulate(slots,slots,0n,before,Laws.options(limit,masks))}) ==
    Polynomial.append_row(slots,Laws.sizes(before),Row.factor(limit,masks)) : Polynomial.Polynomial}:
  +groups = Laws.options(limit,masks)
  +table = Laws.sizes(before)
  +a = Laws.lengths(Laws.tabulate(slots,slots,0n,before,groups))
  +b = Polynomial.row_coefficients(slots,slots,0n,table,Laws.weights(groups))
  +c = Polynomial.row_coefficients(slots,slots,0n,table,Row.factor(limit,masks))
  Equal.trans(Polynomial.Polynomial,Polynomial.Coefficients{a},Polynomial.Coefficients{b},Polynomial.Coefficients{c},
    Equal.cong(+List<Nat>,Polynomial.Polynomial,l => Polynomial.Coefficients{l},a,b,tabulated_length(slots,slots,0n,before,groups)),
    Equal.cong(+List<Count.Term>,Polynomial.Polynomial,t => Polynomial.append_row(slots,table,t),
      Laws.weights(groups),Row.factor(limit,masks),Laws.codec_roof_assembly_row_groups_exact(limit,masks)))

def assembled_length(rows: Nat,+limit: Nat,+slots: Nat,+fixed: +List<Count.Fixed>,+before: Laws.Bins) ->
  {Laws.sizes(Laws.assemble(rows,limit,slots,fixed,before)) ==
    Row.product(rows,limit,slots,fixed,Laws.sizes(before)) : Polynomial.Polynomial}:
  match rows:
    case 0n: {==}
    case 1n++k:
      +masks = Row.constraints(k,fixed)
      +bins : Laws.Bins = Laws.Bins{Laws.tabulate(slots,slots,0n,before,Laws.options(limit,masks))}
      +a = Laws.sizes(bins)
      +b = Polynomial.append_row(slots,Laws.sizes(before),Row.factor(limit,masks))
      Equal.trans(Polynomial.Polynomial,Laws.sizes(Laws.assemble(k,limit,slots,fixed,bins)),
        Row.product(k,limit,slots,fixed,a),Row.product(k,limit,slots,fixed,b),
        assembled_length(k,limit,slots,fixed,bins),
        Equal.cong(Polynomial.Polynomial,Polynomial.Polynomial,p => Row.product(k,limit,slots,fixed,p),a,b,
          assembled_step(slots,limit,before,masks)))

def Laws.codec_roof_assembly_coefficients_exact(rows,limit,slots,fixed,wanted):
  +layouts = Laws.assemble(rows,limit,slots,fixed,Laws.Seed{})
  +a = Laws.sizes(layouts)
  +b = Row.product(rows,limit,slots,fixed,Polynomial.EmptyBand{})
  Equal.trans(Nat,List.length(&2,Laws.Layout,Laws.bucket(layouts,wanted)),Polynomial.coefficient(a,wanted),Polynomial.coefficient(b,wanted),
    bucket_length(layouts,wanted),Equal.cong(Polynomial.Polynomial,Nat,p => Polynomial.coefficient(p,wanted),a,b,
      assembled_length(rows,limit,slots,fixed,Laws.Seed{})))

def Laws.codec_roof_join_assembly_buckets_exact(mass,add,scale,deposit,combine,rows,width,cap,fixed,spectrum,fuel,scope,slots_fit,room,valid,zero,one):
  +area = Join.area(rows,width)
  +physical = Join.physical_lower(rows,width,fixed)
  +enumerated = Laws.assembled_model(rows,width,fixed)
  -report = Merge.join_count(spectrum,Join.prepared(rows,width,cap,fixed),fuel)
  JoinProof.joined_count(~mass,physical,enumerated,area,cap,Join.modulus(width),fuel,spectrum,report,
    Equal.sym(Polynomial.Polynomial,enumerated,physical,assembled_length(rows,width,1n+area,fixed,Laws.Seed{})),
    Join.codec_roof_join_physical_rows(~mass,~add,~scale,~deposit,~combine,rows,width,cap,fixed,spectrum,fuel,
      scope,slots_fit,room,valid,zero,one))
