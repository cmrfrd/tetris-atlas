// Resolve paths from the project, regardless of the caller's working directory.
const project = new URL('../', import.meta.url);
export const SITE_ROOT = Bun.fileURLToPath(project);
export const ARTIFACTS = Bun.fileURLToPath(new URL('../artifacts/explorer/', project));
