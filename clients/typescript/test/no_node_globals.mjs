// node --import ./test/no_node_globals.mjs ...: Node's own globals throw when code outside Node reads them, so a run shows
// the client (and the checks) touch none of them. Node's built-in modules still get them: its bundled fetch reads
// `global` and `Buffer` while it starts.
const NODE_ONLY = ["process", "Buffer", "global", "setImmediate", "clearImmediate", "require", "module", "__dirname",
  "__filename"];

function readByNode() {
  const frames = (new Error().stack ?? "").split("\n").slice(3);  // (Error, readByNode, the getter)
  return /\bnode:|\(node:/.test(frames[0] ?? "");
}

export const touched = [];
for (const name of NODE_ONLY) {
  const real = Object.getOwnPropertyDescriptor(globalThis, name);
  Object.defineProperty(globalThis, name, {
    configurable: true,
    get() {
      if (readByNode()) return real && ("value" in real ? real.value : real.get?.call(globalThis));
      touched.push(name);
      throw new ReferenceError(`${name} is a Node-only global`);
    },
  });
}
