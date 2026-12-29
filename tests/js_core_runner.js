/* Runs the CORE block of tikzscene/studio.html, unmodified, on a batch of jobs.
   stdin:  [{"op": "to" | "from" | "check", "arg": string}, ...]
           ("to" and "check" take JSON *text*, so that JSON.parse is under test too)
   stdout: [{"ok": value} | {"error": class name, "problems"?: [...]}, ...]     */
"use strict";
const fs = require("fs");
const path = require("path");

const html = fs.readFileSync(path.join(__dirname, "..", "tikzscene", "studio.html"), "utf8");
const a = html.indexOf("/* BEGIN CORE */"), b = html.indexOf("/* END CORE */");
if (a < 0 || b < a || html.indexOf("/* BEGIN CORE */", a + 1) >= 0) throw new Error("CORE markers not found exactly once");
const core = new Function('"use strict";\n' + html.slice(a, b)
  + "\nreturn { validate, toTikz, fromTikz, wrapDocument };")();

const run = {
  to: s => core.toTikz(JSON.parse(s)),
  from: s => core.fromTikz(s),
  check: s => { core.validate(JSON.parse(s)); return true; },
  wrap: s => core.wrapDocument(s)
};
const jobs = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(jobs.map(({ op, arg }) => {
  try { return { ok: run[op](arg) }; } catch (e) { return { error: e.name, problems: e.problems }; }
})));
