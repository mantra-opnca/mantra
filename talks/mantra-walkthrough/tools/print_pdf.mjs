// Prints a rendered reveal.js deck to PDF with headless Chrome, after reveal.js has laid out its print
// pages. `chrome --print-to-pdf` races that layout and sometimes prints one blank page.
//
//   node tools/print_pdf.mjs index.html mantra-walkthrough.pdf
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const [input, output] = process.argv.slice(2);
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const profile = mkdtempSync(join(tmpdir(), "print-pdf-"));
const port = 9300 + Math.floor(Math.random() * 500);
const proc = spawn(chrome, ["--headless=new", "--disable-gpu", `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let target;
for (let i = 0; i < 100 && !target; i++) {
  try {
    const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
    target = list.find((t) => t.type === "page");
  } catch { await sleep(100); }
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let id = 0;
const pending = new Map();
ws.addEventListener("message", (event) => {
  const msg = JSON.parse(event.data);
  if (pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
});
const send = (method, params = {}) => new Promise((r) => {
  pending.set(++id, r);
  ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expression) =>
  (await send("Runtime.evaluate", { expression, returnByValue: true })).result?.result?.value;

await send("Page.navigate", { url: `file://${resolve(input)}?print-pdf` });
// reveal.js wraps each slide in a .pdf-page once its print layout is done; wait for a stable count.
let last = -1, stable = 0;
for (let i = 0; i < 600 && stable < 10; i++) {
  await sleep(100);
  const n = await evaluate("document.querySelectorAll('.pdf-page').length");
  stable = n > 0 && n === last ? stable + 1 : 0;
  last = n;
}
if (stable < 10) throw new Error("reveal.js print layout did not settle");
await sleep(500);
const pdf = await send("Page.printToPDF", { preferCSSPageSize: true, printBackground: true,
  displayHeaderFooter: false });
writeFileSync(output, Buffer.from(pdf.result.data, "base64"));
console.log(`${last} pages -> ${output}`);
ws.close();
proc.kill();
await sleep(300);
rmSync(profile, { recursive: true, force: true });
