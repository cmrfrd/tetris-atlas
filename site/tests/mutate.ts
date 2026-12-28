// One Bun process per mutation. The loader edits the selected module in
// memory so a failed or interrupted test never touches the working tree.
const mutants = [
  ['board', 'move.column > COLUMNS - width', 'move.column >= COLUMNS - width'],
  ['board', 'if (distance < shift)', 'if (distance + 1 < shift)'],
  ['board', 'const full = fullRows(landed)', 'const full = 0'],
  ['board', 'if (isLost(board))', 'if (isLost(landed))'],
  ['board', 'mask & ~bit', 'mask | bit'],
  ['network', 'remaining || FULL_BAG', 'remaining || 1'],
  ['network', '4 * draws', '2 * draws'],
  ['state-id', 'state.remaining || FULL_BAG', 'FULL_BAG'],
] as const;

const index = Bun.env.ATLAS_MUTANT;
const file = './tests/fuzz.test.ts';

if (index !== undefined) {
  const [name, original, replacement] = mutants[Number(index)]!;
  Bun.plugin({
    name: 'atlas-mutation',
    setup(build) {
      build.onLoad({ filter: new RegExp('/src/engine/' + name + '\\.ts$') }, async ({ path }) => {
        const source = await Bun.file(path).text();
        if (source.split(original).length !== 2)
          throw new Error('Mutation must match exactly once: ' + original);
        console.info('Applied mutant ' + index);
        return { contents: source.replace(original, replacement), loader: 'ts' };
      });
    },
  });
} else {
  const baseline = Bun.spawnSync(['bun', 'test', file], { stdout: 'inherit', stderr: 'inherit' });
  if (baseline.exitCode !== 0) throw new Error('Baseline failed');
  let caught = 0;
  for (const [i, [name, original, replacement]] of mutants.entries()) {
    const run = Bun.spawnSync(['bun', 'test', '--preload', import.meta.path, '--bail=1', file], {
      env: { PATH: Bun.env.PATH, ATLAS_MUTANT: String(i), NO_COLOR: '1' },
      timeout: 10000,
    });
    const output = run.stdout.toString() + run.stderr.toString();
    const applied = output.includes('Applied mutant ' + i);
    const detected =
      applied &&
      run.exitCode === 1 &&
      output.includes('(fail)') &&
      output.includes('error: expect(');
    const status = detected
      ? 'caught'
      : run.signalCode
        ? 'interrupted'
        : applied && run.exitCode === 0
          ? 'missed'
          : 'invalid';
    console.info(`${status}  ${name}  ${original} → ${replacement}`);
    if (detected) caught++;
    else console.error(output);
  }
  if (caught !== mutants.length)
    throw new Error(`Only ${caught}/${mutants.length} mutations caught`);
}
