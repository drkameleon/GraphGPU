// ============================================================
// graphGPU - browser (e2e) tests
// ============================================================
// Runs the fixture page in Chromium with WebGPU enabled. On CI
// (no GPU) WebGPU runs on SwiftShader, Chromium's software
// Vulkan implementation, headed under xvfb (E2E_HEADED=1).
//
// Usage:
//   npm run test:e2e
//   PW_CHANNEL=chrome npm run test:e2e   # with the installed Chrome
//   E2E_DEBUG=1 npm run test:e2e         # browser console + adapter
// ============================================================

import { defineConfig } from '@playwright/test';

const PORT = 5199;

/** Playwright's Chromium by default; PW_CHANNEL=chrome uses the installed Chrome */
const channel = process.env.PW_CHANNEL ?? 'chromium';

const webgpuArgs = [
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    ...(process.platform === 'linux'
        ? [
            '--enable-features=Vulkan',
            '--use-vulkan=swiftshader',
            '--use-angle=swiftshader',
            '--use-webgpu-adapter=swiftshader',
            '--disable-vulkan-surface',
            '--enable-unsafe-swiftshader',
        ]
        : []),
];

export default defineConfig<{ backend: 'webgpu' | 'webgl'; build: string | null }>({
    testDir: '.',
    // The bundles the 'min' / 'esm' projects run on
    globalSetup: './bundles.ts',
    outputDir: 'test-results',
    timeout: 30_000,
    retries: process.env.CI ? 1 : 0,
    reporter: process.env.CI ? [['list'], ['github']] : 'list',
    use: {
        baseURL: `http://localhost:${PORT}`,
        viewport: { width: 1000, height: 700 },
        screenshot: 'only-on-failure',
    },
    projects: [
        {
            name: 'webgpu',
            testIgnore: /no-webgpu/,
            // Headed (under xvfb on CI): headless doesn't present
            // WebGPU canvases on SwiftShader
            use: { browserName: 'chromium', channel, headless: !process.env.E2E_HEADED, launchOptions: { args: webgpuArgs } },
        },
        {
            // The same tests on the WebGL2 backend (see graph.spec.ts)
            name: 'webgl',
            testMatch: /graph\.spec/,
            use: { browserName: 'chromium', channel, headless: !process.env.E2E_HEADED, launchOptions: { args: webgpuArgs }, backend: 'webgl' },
        },
        {
            // The same tests on the minified bundles: the standalone
            // script (IIFE, its layout worker included) and the ES module
            name: 'min',
            testMatch: /graph\.spec/,
            use: { browserName: 'chromium', channel, headless: !process.env.E2E_HEADED, launchOptions: { args: webgpuArgs }, build: 'graphgpu.standalone.min.js' },
        },
        {
            name: 'esm-min',
            testMatch: /graph\.spec/,
            use: { browserName: 'chromium', channel, headless: !process.env.E2E_HEADED, launchOptions: { args: webgpuArgs }, build: 'graphgpu.esm.min.js' },
        },
        {
            name: 'no-webgpu',
            testMatch: /no-webgpu/,
            use: { browserName: 'chromium', channel },
        },
    ],
    webServer: {
        command: `npx vite e2e/fixture --port ${PORT} --strictPort`,
        cwd: '..',
        port: PORT,
        reuseExistingServer: !process.env.CI,
    },
});
