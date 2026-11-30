import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofUpperLaws.bend as Laws

def Laws.codec_roof_upper_choices_split(domain, suffix, first, second, cursor, cap, counts):
  match first:
    case Nil{}: {==}
    case Con{head, tail}:
      Laws.codec_roof_upper_choices_split(domain, suffix, tail, second, cursor, cap,
        Upper.count_words(suffix, Upper.head_options(suffix), Upper.join(cursor, head), cap, counts))
