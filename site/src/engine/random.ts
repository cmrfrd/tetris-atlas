const WORD_RANGE = 2 ** 32;

/** Draw one index uniformly. Discard the short final interval before taking a remainder. */
export function randomIndex(count: number): number {
  if (!Number.isInteger(count) || count < 1 || count > WORD_RANGE)
    throw new RangeError('Invalid sample size');
  const limit = WORD_RANGE - (WORD_RANGE % count);
  const word = new Uint32Array(1);
  do {
    crypto.getRandomValues(word);
  } while (word[0]! >= limit);
  return word[0]! % count;
}
