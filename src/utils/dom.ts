// ============================================================
// graphGPU - DOM helpers
// ============================================================

/**
 * Where an element's padding box sits inside `container`, in CSS
 * pixels, as `position: absolute` children of the container are
 * placed (from its padding edge, scrolled with it). For overlays
 * that must line up with the canvas whatever else is in there
 * (padding, borders, toolbars, a canvas not filling its parent).
 */
export function offsetWithin(element: HTMLElement, container: HTMLElement): [number, number] {
    const e = element.getBoundingClientRect();
    if (container === document.body && getComputedStyle(container).position === 'static') {
        // Placed against the initial containing block: the page
        return [
            e.left + window.scrollX + element.clientLeft,
            e.top + window.scrollY + element.clientTop,
        ];
    }
    const c = container.getBoundingClientRect();
    return [
        e.left - c.left - container.clientLeft + container.scrollLeft + element.clientLeft,
        e.top - c.top - container.clientTop + container.scrollTop + element.clientTop,
    ];
}
