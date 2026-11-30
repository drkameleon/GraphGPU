// ============================================================
// graphGPU - Groups: nodes collapsed into one
// ============================================================
// A group is a node of its own (tag 'group' by default) standing
// in for its members, which are hidden (HIDDEN_IN_GROUP, apart
// from anything the user hid). Groups can hold groups.
//
// The members' edges to the outside are drawn as group edges:
// one per (end, end, tag), between the outermost visible stand-
// ins of each end, with the number of edges merged in it
// (properties.count). They're rebuilt from the original edges
// whenever groups change, so any mix of groups (nested, grouped
// in any order, ungrouped in any order) comes out right; edges
// between members of the same group drop out.
// ============================================================

import type { Graph } from './Graph.js';
import { HIDDEN_IN_GROUP } from './Graph.js';

interface Group {
    /** Member slots */
    members: number[];
    /** Where the group node was put: members move with it on ungroup */
    x: number;
    y: number;
}

export interface GroupOptions {
    /** The group node's tag (default: 'group') */
    tag?: string;
    /** Its label (properties.name; default: "<n> nodes") */
    label?: string;
    key?: string;
    /** More properties for it (it also gets `count`: how many members) */
    properties?: Record<string, unknown>;
    color?: string;
    /** Its size (default: bigger with more members) */
    size?: number;
}

export class Groups {
    /** Group node slot → group */
    private groups = new Map<number, Group>();
    /** Member slot → the group it's in */
    private memberOf = new Map<number, number>();
    /** Group edges (slots), rebuilt whenever groups change */
    private groupEdges = new Set<number>();
    /** Removing group edges ourselves (the removal listener ignores those) */
    private rebuilding = false;
    private rebuildQueued = false;

    constructor(private graph: Graph) {
        graph.onRemove((type, id) => this.removed(type, id));
    }

    get size(): number {
        return this.groups.size;
    }

    isGroup(slot: number): boolean {
        return this.groups.has(slot);
    }

    isGroupEdge(slot: number): boolean {
        return this.groupEdges.has(slot);
    }

    members(slot: number): number[] {
        return this.groups.get(slot)?.members.slice() ?? [];
    }

    /** The group a node is in (-1: none) */
    groupOf(slot: number): number {
        return this.memberOf.get(slot) ?? -1;
    }

    /** Collapse these nodes into a new group node; returns its slot */
    create(slots: number[], options: GroupOptions, defaultSize: number): number {
        const g = this.graph;
        const members = [...new Set(slots)].filter((s) => g.isNodeActive(s));
        if (members.length === 0) throw new RangeError('graphGPU: group() needs at least one existing node');
        for (const s of members) {
            if (this.memberOf.has(s)) throw new RangeError(`graphGPU: node ${g.nodeHandle(s)} is already in a group`);
        }
        // In the middle of its members
        let x = 0, y = 0;
        for (const s of members) {
            x += g.positions[s * 2];
            y += g.positions[s * 2 + 1];
        }
        x /= members.length;
        y /= members.length;
        const count = members.length;
        const slot = g.addNode({
            tag: options.tag ?? 'group',
            key: options.key,
            properties: { name: options.label ?? `${count} nodes`, count, ...options.properties },
            x, y,
            color: options.color,
            size: options.size ?? defaultSize * Math.min(3, 1 + Math.log10(count) / 2),
        });
        this.groups.set(slot, { members, x, y });
        for (const s of members) {
            this.memberOf.set(s, slot);
            g.setNodeHidden(s, true, HIDDEN_IN_GROUP);
        }
        this.rebuild();
        return slot;
    }

    /** Expand a group: its members come back (moved as far as the group was), its node goes */
    dissolve(slot: number): number[] {
        const group = this.groups.get(slot);
        if (!group) return [];
        const g = this.graph;
        const dx = g.positions[slot * 2] - group.x;
        const dy = g.positions[slot * 2 + 1] - group.y;
        this.groups.delete(slot);
        // Inside another group: the members join that one (still collapsed)
        const outer = this.memberOf.get(slot);
        const parent = outer !== undefined ? this.groups.get(outer)! : undefined;
        if (parent) {
            this.memberOf.delete(slot);
            parent.members = parent.members.filter((s) => s !== slot).concat(group.members);
        }
        for (const s of group.members) {
            if (dx !== 0 || dy !== 0) this.moveTree(s, dx, dy);
            if (parent) {
                this.memberOf.set(s, outer!);
            } else {
                this.memberOf.delete(s);
                g.setNodeHidden(s, false, HIDDEN_IN_GROUP);
            }
        }
        if (g.isNodeActive(slot)) g.removeNode(slot);
        this.rebuild();
        return group.members;
    }

    /** Move a node by (dx, dy), and the members of it if it's a group (they move with it) */
    private moveTree(slot: number, dx: number, dy: number): void {
        const g = this.graph;
        g.setNodePosition(slot, g.positions[slot * 2] + dx, g.positions[slot * 2 + 1] + dy);
        const group = this.groups.get(slot);
        if (!group) return;
        group.x += dx;
        group.y += dy;
        for (const s of group.members) this.moveTree(s, dx, dy);
    }

    /** The outermost group holding a node (itself if none) */
    private top(slot: number): number {
        let s = slot;
        for (let up = this.memberOf.get(s); up !== undefined; up = this.memberOf.get(s)) s = up;
        return s;
    }

    /** New edges touched a member: its group edges need redoing */
    linked(source: number, target: number): void {
        if (this.memberOf.has(source) || this.memberOf.has(target)) this.rebuild();
    }

    /** Redo all group edges from the original edges */
    rebuild(): void {
        const g = this.graph;
        this.rebuilding = true;
        for (const e of this.groupEdges) if (g.isEdgeActive(e)) g.removeEdge(e);
        this.rebuilding = false;
        this.groupEdges.clear();
        if (this.memberOf.size === 0) return;

        // The original edges of grouped nodes, merged by (stand-in, stand-in, tag)
        const merged = new Map<string, { source: number; target: number; tag: string; count: number }>();
        const seen = new Set<number>();
        for (const member of this.memberOf.keys()) {
            for (const e of g.getNodeEdgeIds(member)) {
                if (seen.has(e) || this.groupEdges.has(e)) continue;
                seen.add(e);
                const source = this.top(g.edgeIndices[e * 2]);
                const target = this.top(g.edgeIndices[e * 2 + 1]);
                if (source === target) continue; // inside one group
                const tag = g.getEdgeTag(e)!;
                const key = `${source}:${target}:${tag}`;
                const entry = merged.get(key);
                if (entry) entry.count++;
                else merged.set(key, { source, target, tag, count: 1 });
            }
        }
        for (const { source, target, tag, count } of merged.values()) {
            const e = g.addEdge({ tag, source, target, weight: 1 + Math.log2(count), properties: { count } });
            this.groupEdges.add(e);
        }
    }

    /** A node or edge is going (however it's removed) */
    private removed(type: 'node' | 'edge' | 'clear', id: number): void {
        if (type === 'clear') {
            this.groups.clear();
            this.memberOf.clear();
            this.groupEdges.clear();
            return;
        }
        if (type === 'edge') {
            if (!this.rebuilding) this.groupEdges.delete(id);
            return;
        }
        let changed = false;
        const group = this.groups.get(id);
        if (group) {
            // The group node was removed (unput): its members come back
            this.groups.delete(id);
            for (const s of group.members) {
                this.memberOf.delete(s);
                this.graph.setNodeHidden(s, false, HIDDEN_IN_GROUP);
            }
            changed = true;
        }
        const up = this.memberOf.get(id);
        if (up !== undefined) {
            // A member was removed: its group goes on without it
            this.memberOf.delete(id);
            const parent = this.groups.get(up)!;
            parent.members = parent.members.filter((s) => s !== id);
            changed = true;
        }
        // After the removal is done (it's still under way here)
        if (changed && !this.rebuildQueued) {
            this.rebuildQueued = true;
            queueMicrotask(() => {
                this.rebuildQueued = false;
                this.rebuild();
            });
        }
    }
}
