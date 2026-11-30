// ============================================================
// graphGPU - browser tests: the bundles
// ============================================================
// Builds the single-file bundles (npm run bundle) and puts them
// where the fixture serves them as they are, untransformed
// (public/bundle), for the projects that run the tests on them.
// ============================================================

import { execFileSync } from 'node:child_process';
import { cpSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

export default function bundles(): void {
    const root = join(import.meta.dirname, '..');
    execFileSync(process.execPath, ['scripts/bundle.mjs'], { cwd: root, stdio: 'inherit' });
    const into = join(root, 'e2e/fixture/public/bundle');
    mkdirSync(into, { recursive: true });
    for (const file of readdirSync(join(root, 'dist'))) {
        if (/^graphgpu\..*\.js$/.test(file)) cpSync(join(root, 'dist', file), join(into, file));
    }
}
