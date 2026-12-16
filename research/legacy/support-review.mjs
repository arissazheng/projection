// Optional frozen graph: a list of { child, parent, state } records.
export function readSupportGraph(rows, ids) {
  const parents = new Map();
  if (!Array.isArray(rows) || new Set(ids).size !== ids.length) return null;
  const known = new Set(ids);
  for (const row of rows) {
    if (!row || !known.has(row.child) || !known.has(row.parent) || parents.has(row.child) ||
        typeof row.state !== 'string' || !row.state || row.state === 'gap') return null;
    parents.set(row.child, row);
  }
  for (const start of parents.keys()) {
    const seen = new Set();
    for (let id = start; parents.has(id); id = parents.get(id).parent) {
      if (seen.has(id)) return null;
      seen.add(id);
    }
  }
  return parents;
}

export function moveMembers(graph, moved, leaveBehind = new Set()) {
  const members = new Set([moved]);
  const review = [];
  for (const parent of members) {
    for (const edge of graph?.values() ?? []) {
      if (edge.parent !== parent) continue;
      const uncertain = edge.state !== 'contact';
      if (uncertain) review.push(edge);
      if (!uncertain || !leaveBehind.has(edge.child)) members.add(edge.child);
    }
  }
  return { members, review };
}
