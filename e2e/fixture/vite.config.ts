// ============================================================
// graphGPU - e2e fixture server
// ============================================================
// ?coi=1 pages (and what they load) are served cross-origin
// isolated (COOP + COEP), so they can share memory with workers
// (SharedArrayBuffer): the shared-memory worker layout's tests.
// ============================================================

import type { Plugin } from 'vite';

function crossOriginIsolation(): Plugin {
    return {
        name: 'cross-origin-isolation',
        configureServer(server) {
            server.middlewares.use((req, res, next) => {
                const isolated = (url?: string) => url !== undefined && /[?&]coi=1\b/.test(url);
                if (isolated(req.url) || isolated(req.headers.referer)) {
                    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
                    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
                }
                next();
            });
        },
    };
}

export default {
    plugins: [crossOriginIsolation()],
};
