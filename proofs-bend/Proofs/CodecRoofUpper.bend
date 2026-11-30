import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofUpperLaws.bend as Laws

def Laws.codec_roof_upper_choices_split(domain, shapes, suffix, first, second, cursor, cap, border, counts):
  match first:
    case Nil{}: {==}
    case Con{head, tail}:
      Laws.codec_roof_upper_choices_split(domain, shapes, suffix, tail, second, cursor, cap, border,
        Upper.continue_if(Frontier.possible(Upper.window(cursor, head), shapes), counts,
          table => Upper.count_words(suffix, Upper.head_options(suffix), Upper.join(cursor, head), cap, border, table)))

# The remainder accumulator does not depend on the already-completed quotient.
def same_remainder(+n: Nat, +room: Nat, +first: Nat, +second: Nat, +r: Nat) ->
  {Nat.mod.go(Nat.divmod.go(n, room, first, r)) == Nat.mod.go(Nat.divmod.go(n, room, second, r)) : Nat}:
  match n room:
    case 0n _: {==}
    case 1n+k 0n: same_remainder(k, r, 1n+first, 1n+second, 0n)
    case 1n+k 1n+p: same_remainder(k, p, first, second, 1n+r)

def parity_pair(n: Nat) -> {Nat.mod(2n+n, 2n) == Nat.mod(n, 2n) : Nat}:
  same_remainder(n, 1n, 1n, 0n, 0n)

def Laws.codec_roof_upper_parity_step(prior, added):
  match prior:
    case 0n: {==}
    case 1n: {==}
    case 2n+k:
      +reduced = Nat.mod(Nat.add(Nat.mod(k, 2n), added), 2n)
      +same = Nat.mod(Nat.add(k, added), 2n)
      Equal.trans(Nat, Nat.mod(Nat.add(Nat.mod(2n+k, 2n), added), 2n), reduced, Nat.mod(2n+Nat.add(k, added), 2n),
        Equal.cong(Nat, Nat, cells => Nat.mod(Nat.add(cells, added), 2n), Nat.mod(2n+k, 2n), Nat.mod(k, 2n), parity_pair(k)),
        Equal.trans(Nat, reduced, same, Nat.mod(2n+Nat.add(k, added), 2n), Laws.codec_roof_upper_parity_step(k, added),
          Equal.sym(Nat, Nat.mod(2n+Nat.add(k, added), 2n), same, parity_pair(Nat.add(k, added)))))
