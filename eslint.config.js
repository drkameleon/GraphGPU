// ============================================================
// graphGPU - lint rules
// ============================================================

import js from '@eslint/js';
import tseslint from 'typescript-eslint';

export default tseslint.config(
    { ignores: ['dist/', 'demo/', 'node_modules/', 'e2e/test-results/', 'e2e/fixture/public/', 'playwright-report/'] },
    js.configs.recommended,
    ...tseslint.configs.recommended,
    {
        rules: {
            // Unused arguments named _x are intentional (interfaces, overrides)
            '@typescript-eslint/no-unused-vars': ['error', { argsIgnorePattern: '^_', varsIgnorePattern: '^_' }],
        },
    },
);
