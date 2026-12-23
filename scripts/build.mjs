/** Build straight into ./dist, the fixed runtime root LearnHarness loads.
 * Only generated dist/ is ever removed; sibling data/ is never touched. */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const root = fileURLToPath(new URL("../", import.meta.url));
const output = path.join(root, "dist");
try {
  if (fs.lstatSync(output).isSymbolicLink()) throw new Error("Refusing to build into a symlinked dist directory.");
  try {
    fs.lstatSync(path.join(output, "data"));
    throw new Error("Refusing to build over dist/data; move plugin data outside dist first.");
  } catch (error) {
    if (error && typeof error === 'object' && 'code' in error && error.code !== "ENOENT") throw error;
  }
} catch (error) {
  if (error && typeof error === 'object' && 'code' in error && error.code !== "ENOENT") throw error;
}
fs.rmSync(output, { recursive: true, force: true });
fs.mkdirSync(path.join(output, "assets"), { recursive: true });
fs.mkdirSync(path.join(output, "assets", "python"), { recursive: true });

const common = { absWorkingDir: root, bundle: true, target: "es2022", minify: true, legalComments: "eof", metafile: true };
const node = { ...common, format: "cjs", platform: "node" };
const results = [
  await build({ ...common, entryPoints: ["src/main.ts"], outfile: path.join(output, "main.js"), format: "esm", platform: "browser" }),
  // Loaded by URL into the audio thread; it must stay a self-contained script.
  await build({ ...common, entryPoints: ["src/assets/pcm-worklet.js"], outfile: path.join(output, "assets/pcm-worklet.js"), format: "iife", platform: "browser" }),
  await build({ ...node, entryPoints: ["src/backend.ts"], outfile: path.join(output, "backend.cjs") }),
];

const bundled = new Set();
for (const result of results) {
  for (const input of Object.keys(result.metafile.inputs)) {
    if (input.startsWith("node_modules/")) {
      const parts = input.split("/");
      const depth = input.startsWith("node_modules/@") ? 3 : 2;
      bundled.add(parts.slice(1, depth).join("/"));
    } else if (!input.startsWith("src/") && !input.startsWith("assets/")) {
      throw new Error(`Unexpected runtime input: ${input}`);
    }
  }
}

// Copy static assets. Catalog installers distribute package-root files and
// everything under assets/ only, so docs live under assets/docs/.
for (const file of ["README.md", "AI_DISCLOSURE.md", "THIRD-PARTY.md", "IMPLEMENTATION_NOTES.md"]) {
  if (fs.existsSync(path.join(root, file))) {
    fs.mkdirSync(path.join(output, "assets", "docs"), { recursive: true });
    fs.copyFileSync(path.join(root, file), path.join(output, "assets", "docs", file));
  }
}
// The manifest must sit at the dist root next to the declared entries.
fs.copyFileSync(path.join(root, "manifest.json"), path.join(output, "manifest.json"));
fs.copyFileSync(path.join(root, "src/styles.css"), path.join(output, "styles.css"));

// Copy Python server script, backends, and the locked project environment
// (pyproject.toml + uv.lock) into assets/ so the worker's `uv run` resolves
// from the lockfile instead of re-resolving packages on every spawn
// (skip __pycache__ noise).
const noCache = (src) => !src.includes("__pycache__") && !src.endsWith(".pyc");
fs.copyFileSync(path.join(root, "python/dictation_server.py"), path.join(output, "assets/python/dictation_server.py"));
fs.cpSync(path.join(root, "python/backends"), path.join(output, "assets/python/backends"), { recursive: true, filter: noCache });
fs.copyFileSync(path.join(root, "python/pyproject.toml"), path.join(output, "assets/python/pyproject.toml"));
fs.copyFileSync(path.join(root, "python/uv.lock"), path.join(output, "assets/python/uv.lock"));

const licenseDir = path.join(output, "assets", "licenses");
if (bundled.size) fs.mkdirSync(licenseDir, { recursive: true });
for (const name of [...bundled].sort()) {
  const directory = path.join(root, "node_modules", name);
  const licenses = fs.readdirSync(directory).filter((file) => /^licen[sc]e/i.test(file));
  if (!licenses.length) throw new Error(`Missing license file for bundled dependency ${name}.`);
  for (const file of licenses) {
    fs.copyFileSync(path.join(directory, file), path.join(licenseDir, `${name.replaceAll("/", "-")}-${file}`));
  }
}

const size = (file) => `${(fs.statSync(path.join(output, file)).size / 1024).toFixed(1)} kB`;
console.log(`Built Universal dictation into ${output}`);
console.log(`main.js ${size("main.js")}, backend.cjs ${size("backend.cjs")}, assets/pcm-worklet.js ${size("assets/pcm-worklet.js")}, assets/python/dictation_server.py ${size("assets/python/dictation_server.py")}`);
console.log(`Bundled dependencies: ${[...bundled].sort().join(", ") || "none"}`);