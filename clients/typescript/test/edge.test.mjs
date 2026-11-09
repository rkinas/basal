// The client where there is no Node (Cloudflare Workers, Deno, Bun, browsers): dist/ imports only its own modules, and
// the edge checks (edge_checks.mjs, through edge_smoke.mjs) pass in a node whose own globals throw when read, without
// AbortSignal.any and AbortSignal.timeout, without RegExp lookbehind (Safari before 16.4: the client builds no such
// pattern, not even at import), and under deno and bun when they are installed (DENO / BUN: their paths).
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { describe, test } from "node:test";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..");
const dist = path.join(root, "dist");

function run(cmd, args) {
  const r = spawnSync(cmd, args, { cwd: root, encoding: "utf8", timeout: 60000 });
  return { missing: r.error?.code === "ENOENT", out: (r.stdout ?? "") + (r.stderr ?? ""), status: r.status };
}

describe("edge runtimes", () => {
  test("dist imports only its own modules: no node:, no package, no require", () => {
    const files = readdirSync(dist).filter((f) => f.endsWith(".js"));
    assert.ok(files.includes("index.js") && files.length >= 5, files.join(" "));
    for (const f of files) {
      const code = readFileSync(path.join(dist, f), "utf8");
      const specs = [...code.matchAll(/(?:^|\n)\s*(?:import|export)\b[^;]*?\bfrom\s*["']([^"']+)["']/g)].map((m) => m[1]);
      for (const s of specs) assert.match(s, /^\.\/[\w-]+\.js$/, `${f} imports ${s}`);
      assert.doesNotMatch(code, /\brequire\s*\(|\bimport\s*\(/, `${f}: require() or a dynamic import`);
      assert.doesNotMatch(code, /\(\?<[=!]/, `${f}: a RegExp lookbehind (a SyntaxError in Safari before 16.4)`);
    }
    const tsconfig = JSON.parse(readFileSync(path.join(root, "tsconfig.json"), "utf8"));
    assert.deepEqual(tsconfig.compilerOptions.types, []);  // no @types/node in src: Node's globals do not compile
  });

  test("the README installs the package by its npm name, and builds it from source as the alternative", () => {
    const readme = readFileSync(path.join(root, "README.md"), "utf8");
    const pkg = JSON.parse(readFileSync(path.join(root, "package.json"), "utf8"));
    assert.match(readme, new RegExp(`^npm install ${pkg.name}\\b`, "m"));
    assert.doesNotMatch(readme, /not published to npm/i);
  });

  const smoke = path.join("test", "edge_smoke.mjs");
  for (const [name, preload] of [["node without its own globals", ["./test/no_node_globals.mjs"]],
    ["node without AbortSignal.any and AbortSignal.timeout", ["./test/no_abort_helpers.mjs"]],
    ["both", ["./test/no_node_globals.mjs", "./test/no_abort_helpers.mjs"]],
    ["node without RegExp lookbehind", ["./test/no_lookbehind.mjs"]]])
    test(name, () => {
      const r = run(process.execPath, [...preload.flatMap((p) => ["--import", p]), smoke]);
      assert.equal(r.status, 0, r.out);
      assert.match(r.out, /^edge ok \d+$/m);
    });

  for (const [name, cmd, args] of [["deno", process.env.DENO ?? "deno", ["run", "--quiet", "--no-prompt", smoke]],
    ["bun", process.env.BUN ?? "bun", [smoke]]])
    test(name, (t) => {
      const r = run(cmd, args);
      if (r.missing) return t.skip(`${name} is not installed`);
      assert.equal(r.status, 0, r.out);
      assert.match(r.out, /^edge ok \d+$/m);
    });
});
