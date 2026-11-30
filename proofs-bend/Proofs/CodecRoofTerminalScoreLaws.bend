import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofTerminalBin.bend as Terminal
import ./CodecRoofTerminalObservation.bend as TerminalObservation

# 163. The terminal indicator and the selected histogram bin

# Guarantees: choosing the terminal indicator as the score retrieves the exact admitted histogram coefficient.
# Why it matters: the weighted intermediate equations share the same last-stage observation as the native histogram.
law codec_roof_terminal_bin_observation:
  for ~mass: Digits.Number -> Nat
  for +key: Merge.Key
  for +cap: Nat
  for +border: Frontier.Border
  for +holes: Nat
  for +odd: Bool
  for +bins: +List<Weights.Bin>
  {Label.measure(~Terminal.Bin,~mass,~Terminal.score,Terminal.Bin{cap,border,holes,odd},key,bins) ==
    TerminalObservation.measure(~mass,Terminal.Bin{cap,border,holes,odd},key,bins) : Nat}
