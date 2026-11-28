# Render an offline catalog as Bend literals, one named slot per exact key.
import Base
import ./BoardCodec.bend as Board
import ./CodecCatalog.bend as C

# The source parser's direct Nat literals are limited to U32. Use decimal
# digit expressions above the short-literal threshold.
def digits_literal(digits: String, prefix: String) -> String:
  match digits:
    case SNil{}: prefix
    case SCon{digit, rest}:
      digits_literal(rest, String.concat(["Nat.add(Nat.mul(10n, ", prefix, "), ", String.from_list([digit]), "n)"]))

def decimal_literal(long: Bool, digits: String) -> String:
  match long:
    case False{}: String.append(digits, "n")
    case True{}: digits_literal(digits, "0n")

def nat_literal(value: Nat) -> String:
  +digits = Nat.show(value)
  decimal_literal(Nat.is_lt(9n, String.length(digits)), digits)

def bit_literal(bit: Bool) -> String:
  match bit:
    case False{}: "False{}"
    case True{}: "True{}"

def table_literal(+length: Nat, table: Board.Table<length>) -> String:
  match length table:
    case 0n Board.Table{count, bit}:
      String.concat(["B.Table{", nat_literal(count), ", ", bit_literal(bit), "}"])
    case 1n+n Board.Table{count, Board.Fork{zero, one}}:
      String.concat(["B.Table{", nat_literal(count), ", B.Fork{",
        table_literal(n, zero), ", ", table_literal(n, one), "}}"])

def key_literal(key: C.Key) -> String:
  C.CodecKey{C.Dimensions{cols, playable}, rows, holes} = key
  String.concat(["C.CodecKey{C.Dimensions{", nat_literal(cols), ", ", nat_literal(playable),
    "}, ", nat_literal(rows), ", ", nat_literal(holes), "}"])

def key_suffix(key: C.Key) -> String:
  C.CodecKey{C.Dimensions{cols, playable}, rows, holes} = key
  String.concat(["c", Nat.show(cols), "_p", Nat.show(playable), "_r", Nat.show(rows), "_h", Nat.show(holes)])

def slot_literal(entry: C.Entry) -> String:
  C.Entry{+key, table} = entry
  +suffix = key_suffix(key)
  String.concat(["def key_", suffix, "() -> C.Key:\n  ", key_literal(key),
    "\n\ndef slot_", suffix, "() -> Maybe<&2, C.Selection<key_", suffix, "()>>:\n",
    "  Some{C.Found{C.Entry{key_", suffix, "(), ", table_literal(C.width(key), table), "}, {==}}}\n\n"])

def render_next(already_seen: Bool, entry: C.Entry, next: Unit -> String) -> String:
  match already_seen:
    case True{}: next(Unit{})
    case False{}: String.append(slot_literal(entry), next(Unit{}))

def slots(entries: +List<C.Entry>, +earlier: +List<C.Entry>) -> String:
  match entries:
    case Nil{}: ""
    case Con{+entry, rest}:
      +key = C.entry_key(entry)
      render_next(C.present(key, C.lookup(key, earlier)), entry, unit => slots(rest, Con{entry, earlier}))

# Place the generated module where import_prefix resolves to proofs-bend/.
def module_source(+import_prefix: String, entries: +List<C.Entry>) -> String:
  String.concat(["import Base\nimport ", import_prefix, "Tetris/BoardCodec.bend as B\n",
    "import ", import_prefix, "Tetris/CodecCatalog.bend as C\n\n", slots(entries, [])])
