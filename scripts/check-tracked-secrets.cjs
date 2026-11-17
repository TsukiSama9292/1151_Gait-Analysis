#!/usr/bin/env node

const { execFileSync } = require("node:child_process");
const { readFileSync } = require("node:fs");

const trackedFiles = execFileSync("git", ["ls-files", "-z"], { encoding: "utf8" })
  .split("\0")
  .filter(Boolean)
  .map((file) => file.replace(/\\/g, "/"));

const skippedContentFiles = new Set([
  "scripts/check-tracked-secrets.cjs"
]);

const forbiddenNamePatterns = [
  { pattern: /(^|\/)\.env(?:\.|$)/i, reason: "environment file" },
  { pattern: /(^|\/)\.envrc$/i, reason: "direnv file" },
  { pattern: /\.(?:pem|key|p12|pfx|jks|keystore)$/i, reason: "private key or certificate container" },
  { pattern: /(^|\/)\.npmrc$/i, reason: "npm auth token file" },
  { pattern: /(?:service-account|credentials?|secret).+\.json$/i, reason: "credential JSON file" },
  { pattern: /(?:id_rsa|id_dsa|id_ecdsa|id_ed25519)$/i, reason: "SSH private key" }
];

const secretTokenPatterns = [
  { pattern: /-----BEGIN [A-Z ]*PRIVATE KEY-----/g, label: "private key block" },
  { pattern: /\bghp_[A-Za-z0-9_]{30,}\b/g, label: "GitHub token" },
  { pattern: /\bgithub_pat_[A-Za-z0-9_]{40,}\b/g, label: "GitHub fine-grained token" },
  { pattern: /\bAIza[0-9A-Za-z_-]{35}\b/g, label: "Google API key" },
  { pattern: /\bsk_(?:live|test)_[A-Za-z0-9]{16,}\b/g, label: "Stripe secret key" },
  { pattern: /\bsk-[A-Za-z0-9_-]{24,}\b/g, label: "OpenAI-style API key" }
];

const assignmentPattern = /\b([A-Z][A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PRIVATE_KEY|ACCESS_KEY)[A-Z0-9_]*)\s*[:=]\s*["']?([^"'\s#;,]+)/g;
const placeholderPattern = /^(?:replace.*|change-?me|placeholder|example|dev.*|test.*|mock.*|local.*|localhost|admin|password|secret|token)$/i;
const contentExtensions = /\.(?:cjs|js|json|mjs|md|py|toml|lock|ts|tsx|txt|yml|yaml|cfg|ini)$/i;
const issues = [];

for (const file of trackedFiles) {
  if (!isAllowedTrackedSecretFile(file)) {
    const nameMatch = forbiddenNamePatterns.find(({ pattern }) => pattern.test(file));
    if (nameMatch) {
      issues.push(`${file}: tracked ${nameMatch.reason}`);
    }
  }

  if (isAllowedTrackedSecretFile(file) || skippedContentFiles.has(file) || !contentExtensions.test(file)) continue;
  const isTestFile = /(^|\/)(test|tests)\//.test(file) || /\.(?:spec|test)\./.test(file);

  let text = "";
  try {
    text = readFileSync(file, "utf8");
  } catch {
    continue;
  }

  for (const { pattern, label } of secretTokenPatterns) {
    pattern.lastIndex = 0;
    if (pattern.test(text)) {
      issues.push(`${file}: contains ${label}`);
    }
  }

  if (!isTestFile) {
    assignmentPattern.lastIndex = 0;
    for (const match of text.matchAll(assignmentPattern)) {
      const name = match[1];
      const value = match[2].trim();
      // ${VAR} / $VAR references (compose/shell interpolation) are not
      // literal secrets — the real value lives outside the repo.
      if (value.startsWith("$")) continue;
      if (value.length < 16 || placeholderPattern.test(value)) continue;
      issues.push(`${file}: contains secret-like assignment for ${name}`);
    }
  }
}

if (issues.length > 0) {
  console.error("Tracked secret check failed:");
  for (const issue of issues) console.error(`- ${issue}`);
  process.exit(1);
}

console.log("Tracked secret check passed.");

function isAllowedTrackedSecretFile(file) {
  return /(^|\/)\.env(\..+)?\.example$/i.test(file);
}
