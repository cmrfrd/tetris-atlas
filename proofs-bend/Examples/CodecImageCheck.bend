import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecImageCheck.bend as V
import ../Tetris/CodecPacked.bend as P
import ../Tetris/CodecPackedSnapshot.bend as Snapshot

def key() -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{1n, 20n}, 2n, 0n}

def image(root: Nat, lower: P.Slot, upper: P.Slot, count: Nat, used: Nat) -> P.Codec<key()>:
  +blank = {P.Slot{0n, 0n} : P.Slot}
  slots = Array.set(P.Slot, Array.set(P.Slot, Array.new(P.Slot, 2n, blank), 2, lower), 3, upper)
  P.Codec{slots, root, count, used}

def primary(root: Nat, count: Nat, used: Nat) -> P.Codec<key()>:
  image(root, P.Slot{1n, 1n}, P.Slot{1n, 2n}, count, used)

def checked(-key: Catalog.Key, result: Maybe<&1, V.Verified<key>>) -> Bool:
  match result:
    case None{}: False{}
    case Some{verified}: True{}

def passes(credits: Nat, codec: P.Codec<key()>) -> Bool:
  checked(key(), V.verify(key(), codec, credits))

# The one-column board admits exactly the empty word.
law codec_image_fixture_accepts:
  {passes(16n, primary(3n, 1n, 2n)) == True{} : Bool}

def codec_image_fixture_accepts():
  {==}

law codec_image_fixture_rejects:
  {passes(16n, image(3n, P.Slot{1n, 1n}, P.Slot{0n, 2n}, 1n, 2n)) == False{} : Bool} &
  {passes(16n, primary(0n, 0n, 2n)) == False{} : Bool} &
  {passes(16n, primary(7n, 1n, 2n)) == False{} : Bool} &
  {passes(16n, primary(3n, 2n, 2n)) == False{} : Bool} &
  {passes(16n, primary(3n, 1n, 3n)) == False{} : Bool} &
  {passes(1n, primary(3n, 1n, 2n)) == False{} : Bool}

def codec_image_fixture_rejects():
  ({==}, {==}, {==}, {==}, {==}, {==})

def rows() -> List<P.Slot>:
  [P.Slot{1n, 1n}, P.Slot{1n, 2n}]

def load(raw: Snapshot.Snapshot, limit: Nat) -> Bool:
  checked(key(), Snapshot.load(key(), raw, limit, 16n))

law codec_image_fixture_snapshot:
  {load(Snapshot.freeze(key(), primary(3n, 1n, 2n)), 2n) == True{} : Bool} &
  {load(Snapshot.Snapshot{2n, key(), 3n, 1n, 2n, rows()}, 2n) == False{} : Bool} &
  {load(Snapshot.Snapshot{1n, Catalog.CodecKey{Catalog.Dimensions{1n, 21n}, 2n, 0n}, 3n, 1n, 2n, rows()}, 2n) == False{} : Bool} &
  {load(Snapshot.Snapshot{1n, key(), 3n, 1n, 1n, rows()}, 2n) == False{} : Bool} &
  {load(Snapshot.Snapshot{1n, key(), 3n, 1n, 3n, rows()}, 3n) == False{} : Bool} &
  {load(Snapshot.Snapshot{1n, key(), 3n, 1n, 2n, rows()}, 1n) == False{} : Bool}

def codec_image_fixture_snapshot():
  ({==}, {==}, {==}, {==}, {==}, {==})
