// ============================================================
// graphGPU - Device limits
// ============================================================
// Devices get WebGPU's default limits unless more are asked for
// (256 MiB buffers, 128 MiB storage bindings), whatever the GPU
// can do. We ask for what the adapter offers, and check graphs
// against it instead of running into validation errors.
// ============================================================

/** The limits the renderer and the GPU layout depend on */
export interface DeviceLimits {
    maxBufferSize: number;
    maxStorageBufferBindingSize: number;
    maxComputeWorkgroupsPerDimension: number;
}

/** WebGPU's defaults (what a device gets without asking) */
export const DEFAULT_LIMITS: DeviceLimits = {
    maxBufferSize: 256 * 1024 * 1024,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65535,
};

const KEYS = Object.keys(DEFAULT_LIMITS) as (keyof DeviceLimits)[];

/** As much as the adapter supports of each limit we need (for requestDevice) */
export function requiredLimits(adapter: GPUAdapter): Record<string, number> {
    const limits: Record<string, number> = {};
    const offered = adapter.limits as unknown as Partial<DeviceLimits> | undefined;
    for (const key of KEYS) {
        const value = offered?.[key];
        if (typeof value === 'number' && value > DEFAULT_LIMITS[key]) limits[key] = value;
    }
    return limits;
}

/** A device's limits (the defaults, for whatever it doesn't report) */
export function deviceLimits(device: GPUDevice): DeviceLimits {
    const actual = device.limits as unknown as Partial<DeviceLimits> | undefined;
    const limits = { ...DEFAULT_LIMITS };
    for (const key of KEYS) {
        const value = actual?.[key];
        if (typeof value === 'number' && value > 0) limits[key] = value;
    }
    return limits;
}

/** A byte count, human-readable */
export function formatBytes(bytes: number): string {
    if (bytes >= 1 << 30) return `${(bytes / (1 << 30)).toFixed(1)} GiB`;
    if (bytes >= 1 << 20) return `${(bytes / (1 << 20)).toFixed(0)} MiB`;
    return `${(bytes / 1024).toFixed(0)} KiB`;
}
