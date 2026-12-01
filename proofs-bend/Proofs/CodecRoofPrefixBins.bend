import Base
import ./Arithmetic.bend as A
import ./CodecRoofLayoutWeight.bend as LayoutProof
import ./CodecRoofForwardSelector.bend as SelectorProof
import ./CodecRoofForwardSelectorLaws.bend as Selector
import ./CodecRoofNativeKey.bend as KeyProof
import ./CodecRoofNativeKeyLaws.bend as Key
import ./CodecRoofNativeReference.bend as ReferenceProof
import ./CodecRoofNativeReferenceLaws.bend as Reference
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofPrefixBinsLaws.bend as Laws

def Laws.codec_roof_prefix_reference_counts(prefix,cap):
  holes => odd => within =>
    Reference.codec_roof_prefix_reference_native_score(~(byte => Selector.codec_roof_backward_native_selector(byte)),prefix,cap,holes,odd,
      A.le_trans(holes,Terms.max_holes(cap),70n,within,A.min_le_l(70n,cap)),
      A.le_trans(holes,Terms.max_holes(cap),cap,within,A.min_le_r(70n,cap)))

def Laws.codec_roof_prefix_packed_counts(mass,add,merge_add,prefix,depth,allowance,cap,fuel,scope,zero,one):
  holes => odd => within =>
    Key.codec_roof_native_key_exact(~mass,~add,~merge_add,prefix,depth,allowance,cap,holes,odd,fuel,scope,
      A.le_trans(holes,Terms.max_holes(cap),70n,within,A.min_le_l(70n,cap)),
      A.le_trans(holes,Terms.max_holes(cap),cap,within,A.min_le_r(70n,cap)),zero,one)
