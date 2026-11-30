import { defineConfig, type Plugin } from 'vite';
import { resolve, dirname, isAbsolute } from 'path';
import { existsSync } from 'fs';

/**
 * The library's sources import each other (and their layout worker)
 * as `./file.js`, as the published dist has it; the demo builds from
 * the .ts sources, so a .js that isn't there means the .ts next to it
 */
function tsSources(): Plugin {
    return {
        name: 'ts-sources',
        enforce: 'pre',
        resolveId(source, importer) {
            const [path, query] = source.split('?');
            if (!path.endsWith('.js') || !(path.startsWith('.') || isAbsolute(path))) return null;
            const file = isAbsolute(path) ? path : resolve(importer ? dirname(importer) : process.cwd(), path);
            const ts = file.slice(0, -3) + '.ts';
            if (existsSync(file) || !existsSync(ts)) return null;
            return query ? `${ts}?${query}` : ts;
        },
    };
}

export default defineConfig({
    plugins: [tsSources()],
    // The layout worker is bundled on its own, with these
    worker: {
        format: 'es',
        plugins: () => [tsSources()],
    },
    resolve: {
        alias: {
            'graphgpu': resolve(__dirname, '../src'),
        },
    },
    css: {
        preprocessorOptions: {
            scss: {
                api: 'modern-compiler',
            },
        },
    },
});
