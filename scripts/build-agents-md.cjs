#!/usr/bin/env node

const { readdirSync, readFileSync, writeFileSync } = require("node:fs");
const { join, resolve } = require("node:path");

const root = resolve(__dirname, "..");
const promptsDir = join(root, ".opencode", "prompts");
const headerName = "AGENTS.md";
const outFile = join(root, "AGENTS.md");

const header = readFileSync(join(promptsDir, headerName), "utf8").trimEnd();
const parts = readdirSync(promptsDir)
  .filter((name) => name.endsWith(".md") && name !== headerName)
  .sort()
  .map((name) => ({
    name,
    text: readFileSync(join(promptsDir, name), "utf8").trimEnd(),
  }));

const banner = [
  "<!-- GENERATED — do not edit directly. -->",
  "<!-- Source: .opencode/prompts/AGENTS.md plus every other -->",
  "<!-- .opencode/prompts/*.md (alphabetical). Rebuild with -->",
  "<!-- `node scripts/build-agents-md.cjs`; the pre-commit hook -->",
  "<!-- rebuilds and stages AGENTS.md automatically. -->",
].join("\n");

const sections = parts.map(
  ({ name, text }) => `---\n\n<!-- source: .opencode/prompts/${name} -->\n\n${text}`
);

const next = `${banner}\n\n${header}\n\n${sections.join("\n\n")}\n`;

let prev = null;
try {
  prev = readFileSync(outFile, "utf8");
} catch {
  prev = null;
}

if (prev === next) {
  console.log(`AGENTS.md up to date (${parts.length} parts).`);
  process.exit(0);
}

writeFileSync(outFile, next);
console.log(
  `AGENTS.md rebuilt from ${headerName} + ${parts.map((p) => p.name).join(", ")}.`
);
