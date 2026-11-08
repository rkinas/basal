// node / deno / bun: the edge checks (edge_checks.mjs), "edge ok <n>" on stdout; an error (and a failed run) at the first
// that fails. `deno run test/edge_smoke.mjs`, `bun test/edge_smoke.mjs`, `node test/edge_smoke.mjs` after `npm run build`.
import { run } from "./edge_checks.mjs";

// the checks' fetches hold no socket that would keep the runtime alive while they wait: this timer does
const alive = setInterval(() => undefined, 1000);
try {
  console.log(`edge ok ${await run()}`);
} finally {
  clearInterval(alive);
}
