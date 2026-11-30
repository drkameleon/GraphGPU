// ============================================================
// graphGPU - single-file bundles
// ============================================================
// dist/graphgpu.standalone(.min).js   IIFE, global `GraphGPU`
//                                     (a <script> tag, no bundler)
// dist/graphgpu.esm(.min).js          one ES module
//
// Usage:
//   npm run bundle
// ============================================================

import { build } from 'esbuild';
import { statSync } from 'node:fs';

const common = {
    entryPoints: ['src/index.ts'],
    bundle: true,
    target: 'es2022',
    logLevel: 'warning',
};

const outputs = [
    {
        format: 'iife',
        globalName: 'GraphGPU',
        footer: { js: "if(typeof module!=='undefined')module.exports=GraphGPU;" },
        outfile: 'dist/graphgpu.standalone.js',
    },
    { format: 'esm', outfile: 'dist/graphgpu.esm.js' },
];

for (const output of outputs) {
    for (const minify of [false, true]) {
        const outfile = minify ? output.outfile.replace(/\.js$/, '.min.js') : output.outfile;
        await build({ ...common, ...output, minify, outfile });
        console.log(`${outfile}  ${(statSync(outfile).size / 1024).toFixed(1)} KB`);
    }
}
