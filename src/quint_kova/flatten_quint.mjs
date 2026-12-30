#!/usr/bin/env node
/**
 * Official Quint frontend flattener for quint-kova.
 *
 * Uses the installed @informalsystems/quint compiler pipeline
 * (load -> parse -> typecheck -> compile with flatten=true) to resolve
 * multi-module imports, exports, and parameterized module instances into
 * a single typed FlatModule JSON document without rounding BigInt AST IDs
 * or integer literals through JS Number.
 *
 * Usage:
 *   node flatten_quint.mjs \
 *     --quint-dist=<path/to/@informalsystems/quint/dist/src> \
 *     --input=<path/to/model.qnt> \
 *     --out=<path/to/out.ast.json> \
 *     [--main=<moduleName>] \
 *     [--invariant=<name|auto|a,b>] \
 *     [--observation=<name> ...] \
 *     [--retain-imported-runs]
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";

function parseArgs(argv) {
  const opts = {
    quintDist: "",
    input: "",
    out: "",
    main: undefined,
    invariant: undefined,
    observations: [],
    retainImportedRuns: false,
  };
  for (const arg of argv) {
    if (arg.startsWith("--quint-dist=")) {
      opts.quintDist = arg.slice("--quint-dist=".length);
    } else if (arg.startsWith("--input=")) {
      opts.input = arg.slice("--input=".length);
    } else if (arg.startsWith("--out=")) {
      opts.out = arg.slice("--out=".length);
    } else if (arg.startsWith("--main=")) {
      opts.main = arg.slice("--main=".length) || undefined;
    } else if (arg.startsWith("--invariant=")) {
      opts.invariant = arg.slice("--invariant=".length) || undefined;
    } else if (arg.startsWith("--observation=")) {
      const v = arg.slice("--observation=".length);
      if (v) opts.observations.push(v);
    } else if (arg === "--retain-imported-runs") {
      opts.retainImportedRuns = true;
    } else {
      throw new Error(`unknown argument: ${arg}`);
    }
  }
  if (!opts.quintDist || !opts.input || !opts.out) {
    throw new Error("required arguments: --quint-dist, --input, --out");
  }
  return opts;
}

function unwrap(res, stageName) {
  if (res.isLeft()) {
    const err = res.value;
    const msg = err?.msg || `${stageName} failed`;
    const details = err?.stage?.errors ? JSON.stringify(err.stage.errors) : "";
    throw new Error(`${stageName}: ${msg}${details ? " " + details : ""}`);
  }
  return res.value;
}

function collectIds(node, ids) {
  if (node && typeof node === "object") {
    if (node.id !== undefined) {
      ids.add(node.id);
    }
    if (Array.isArray(node)) {
      for (const item of node) collectIds(item, ids);
    } else {
      for (const val of Object.values(node)) collectIds(val, ids);
    }
  }
}

function moduleHasDef(mod, byName, targetName, visited = new Set()) {
  if (!mod || visited.has(mod.name)) return false;
  visited.add(mod.name);
  for (const d of mod.declarations || []) {
    if (d.kind === "def" && d.name === targetName) return true;
    if ((d.kind === "import" || d.kind === "instance") && !d.qualifiedName) {
      const proto = byName.get(d.protoName);
      if (!proto) continue;
      if (d.kind === "instance" || d.defName === "*" || d.defName === targetName) {
        if (moduleHasDef(proto, byName, targetName, visited)) return true;
      }
    }
  }
  return false;
}

function collectImportedRuns(mod, byName, localRuns, out, isRoot = true, visited = new Set()) {
  if (!mod || visited.has(mod.name)) return;
  visited.add(mod.name);
  for (const decl of mod.declarations || []) {
    if (isRoot) {
      if (decl.kind !== "import" && decl.kind !== "instance" && decl.kind !== "export") continue;
    } else {
      // Transitive private imports are NOT re-exported in Quint; follow only explicit exports.
      if (decl.kind !== "export") continue;
    }
    if (decl.qualifiedName) continue;
    const proto = byName.get(decl.protoName);
    if (!proto) continue;
    const wantAll = decl.kind === "instance" || decl.defName === "*";
    for (const pd of proto.declarations || []) {
      if (pd.kind === "def" && pd.qualifier === "run") {
        if (wantAll || pd.name === decl.defName) {
          if (!localRuns.has(pd.name) && !out.includes(pd.name)) {
            out.push(pd.name);
          }
        }
      }
    }
    if (wantAll) {
      collectImportedRuns(proto, byName, localRuns, out, false, visited);
    }
  }
}

function tokenizeQuint(text) {
  const toks = [];
  const n = text.length;
  let i = 0;
  while (i < n) {
    const ch = text[i];
    const nxt = text[i + 1] || "";
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    if (ch === "/" && nxt === "/") {
      i += 2;
      while (i < n && text[i] !== "\n") i += 1;
      continue;
    }
    if (ch === "/" && nxt === "*") {
      i += 2;
      while (i + 1 < n && !(text[i] === "*" && text[i + 1] === "/")) i += 1;
      i = Math.min(n, i + 2);
      continue;
    }
    if (ch === '"') {
      const start = i;
      i += 1;
      let val = "";
      while (i < n && text[i] !== '"') {
        if (text[i] === "\\" && i + 1 < n) {
          val += text[i + 1];
          i += 2;
        } else {
          val += text[i];
          i += 1;
        }
      }
      if (i < n && text[i] === '"') i += 1;
      toks.push({ kind: "str", val, start, end: i });
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      const start = i;
      i += 1;
      while (i < n && /[A-Za-z0-9_]/.test(text[i])) i += 1;
      toks.push({ kind: "id", val: text.slice(start, i), start, end: i });
      continue;
    }
    toks.push({ kind: "punct", val: ch, start: i, end: i + 1 });
    i += 1;
  }
  return toks;
}

function findModuleOpenBrace(origText, modName) {
  const toks = tokenizeQuint(origText);
  for (let idx = 0; idx + 2 < toks.length; idx += 1) {
    if (
      toks[idx].kind === "id" &&
      toks[idx].val === "module" &&
      toks[idx + 1].kind === "id" &&
      toks[idx + 1].val === modName &&
      toks[idx + 2].kind === "punct" &&
      toks[idx + 2].val === "{"
    ) {
      return toks[idx + 2].end;
    }
  }
  return -1;
}

function extractRelativeImportPaths(text) {
  const toks = tokenizeQuint(text);
  const stopWords = new Set([
    "module", "var", "val", "pure", "def", "action", "run",
    "const", "type", "assume", "invariant", "import", "export", "instance",
  ]);
  const out = [];
  for (let i = 0; i < toks.length; i += 1) {
    if (toks[i].kind === "id" && (toks[i].val === "import" || toks[i].val === "export")) {
      let j = i + 1;
      let pdepth = 0;
      while (j < toks.length) {
        const tk = toks[j];
        if (tk.kind === "punct") {
          if (tk.val === "(") pdepth += 1;
          else if (tk.val === ")" && pdepth > 0) pdepth -= 1;
          else if (pdepth === 0 && (tk.val === "{" || tk.val === "}" || tk.val === ";")) break;
        } else if (pdepth === 0 && tk.kind === "id") {
          if (tk.val === "from" && j + 1 < toks.length && toks[j + 1].kind === "str") {
            out.push(toks[j + 1].val);
            j += 1;
            break;
          }
          if (stopWords.has(tk.val)) {
            j -= 1;
            break;
          }
        }
        j += 1;
      }
      i = j;
    }
  }
  return out;
}

function computeCommonClosureRoot(origPath) {
  const visited = new Set();
  const stack = [path.resolve(origPath)];
  while (stack.length > 0) {
    const cur = stack.pop();
    if (visited.has(cur) || !fs.existsSync(cur)) continue;
    visited.add(cur);
    const txt = fs.readFileSync(cur, "utf8");
    for (const rel of extractRelativeImportPaths(txt)) {
      let cand = path.resolve(path.dirname(cur), rel);
      if (!fs.existsSync(cand) && !cand.endsWith(".qnt")) {
        cand = cand + ".qnt";
      }
      if (fs.existsSync(cand) && !visited.has(cand)) {
        stack.push(cand);
      }
    }
  }
  const dirs = [...visited].map((p) => path.dirname(p));
  let common = dirs[0];
  for (const d of dirs.slice(1)) {
    while (common !== path.dirname(common)) {
      const rel = path.relative(common, d);
      if (rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel))) break;
      common = path.dirname(common);
    }
  }
  return common;
}

function stageModifiedSource(origPath, newContent) {
  const absOrig = path.resolve(origPath);
  const commonRoot = computeCommonClosureRoot(absOrig);
  const relOrig = path.relative(commonRoot, absOrig);
  const relParts = relOrig.split(path.sep);
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "qk-flat-"));
  let curSrc = commonRoot;
  let curDst = tmpDir;
  for (let depth = 0; depth < relParts.length; depth += 1) {
    const skipName = relParts[depth];
    const isLast = depth === relParts.length - 1;
    for (const entry of fs.readdirSync(curSrc)) {
      if (entry === skipName) continue;
      try {
        fs.symlinkSync(path.join(curSrc, entry), path.join(curDst, entry));
      } catch {
        // Ignore races or unsupported entries.
      }
    }
    if (isLast) {
      const wrappedPath = path.join(curDst, skipName);
      fs.writeFileSync(wrappedPath, newContent, "utf8");
      return { tmpDir, wrappedPath };
    }
    curSrc = path.join(curSrc, skipName);
    curDst = path.join(curDst, skipName);
    fs.mkdirSync(curDst, { recursive: true });
  }
  throw new Error(`failed to stage wrapped source for ${origPath}`);
}

/**
 * Find imported `run` definitions reachable via `import <Proto>(...). *` in the
 * selected main module so flattening retains them via simple alias bindings
 * in an ephemeral temporary copy (never mutating the original source file).
 */
function buildRetainedRunsWrapper(origPath, typechecked, mainName) {
  const modules = typechecked.modules || [];
  const mainMod = mainName
    ? modules.find((m) => m.name === mainName)
    : modules[modules.length - 1];
  if (!mainMod) return null;

  const localRuns = new Set(
    (mainMod.declarations || [])
      .filter((d) => d.kind === "def" && d.qualifier === "run")
      .map((d) => d.name),
  );
  const byName = new Map(modules.map((m) => [m.name, m]));
  const importedRuns = [];
  collectImportedRuns(mainMod, byName, localRuns, importedRuns, true);
  if (importedRuns.length === 0) return null;

  const origText = fs.readFileSync(origPath, "utf8");
  const startIdx = findModuleOpenBrace(origText, mainMod.name);
  if (startIdx < 0) return null;

  let depth = 1;
  let i = startIdx;
  let inLine = false;
  let inBlock = false;
  let inStr = false;
  while (i < origText.length && depth > 0) {
    const ch = origText[i];
    const nxt = origText[i + 1];
    if (inLine) {
      if (ch === "\n") inLine = false;
      i += 1;
      continue;
    }
    if (inBlock) {
      if (ch === "*" && nxt === "/") {
        inBlock = false;
        i += 2;
      } else {
        i += 1;
      }
      continue;
    }
    if (inStr) {
      if (ch === "\\" && i + 1 < origText.length) {
        i += 2;
      } else {
        if (ch === '"') inStr = false;
        i += 1;
      }
      continue;
    }
    if (ch === "/" && nxt === "/") {
      inLine = true;
      i += 2;
      continue;
    }
    if (ch === "/" && nxt === "*") {
      inBlock = true;
      i += 2;
      continue;
    }
    if (ch === '"') {
      inStr = true;
      i += 1;
      continue;
    }
    if (ch === "{") depth += 1;
    else if (ch === "}") depth -= 1;
    i += 1;
  }
  if (depth !== 0) return null;

  const closeIdx = i - 1;
  const aliases = importedRuns
    .map((n) => `  run __qk_retain_${n} = ${n}`)
    .join("\n");
  const wrapped =
    origText.slice(0, closeIdx) + "\n" + aliases + "\n" + origText.slice(closeIdx);

  const { tmpDir, wrappedPath } = stageModifiedSource(origPath, wrapped);
  return { tmpDir, wrappedPath, importedRuns };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const require = createRequire(import.meta.url);
  const { load, parse, typecheck, compile } = require(
    path.join(opts.quintDist, "cliCommands.js"),
  );
  const { outputJson } = require(path.join(opts.quintDist, "cliReporting.js"));

  const parseArgsBase = {
    input: path.resolve(opts.input),
    main: opts.main,
    target: "json",
    flatten: true,
    verbosity: 0,
  };

  let l0 = unwrap(await load(parseArgsBase), "load");
  let p0 = unwrap(await parse(l0), "parse");
  let t0 = unwrap(await typecheck(p0), "typecheck");

  const modules0 = t0.modules || [];
  const mainMod0 = opts.main
    ? modules0.find((m) => m.name === opts.main)
    : modules0[modules0.length - 1];
  const byName0 = new Map(modules0.map((m) => [m.name, m]));

  const compileArgs = { ...parseArgsBase };
  const obsList = [...opts.observations];
  if (opts.invariant && opts.invariant !== "auto" && opts.invariant !== "none") {
    const invNames = opts.invariant
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (invNames.length === 1) {
      compileArgs.invariant = invNames[0];
    } else if (invNames.length > 1) {
      compileArgs.invariant = invNames[0];
      for (const extra of invNames.slice(1)) {
        if (!obsList.includes(extra)) obsList.push(extra);
      }
    }
  } else if (opts.invariant === "auto") {
    if (moduleHasDef(mainMod0, byName0, "inv_all")) {
      compileArgs.invariant = "inv_all";
    }
  }
  if (obsList.length > 0) {
    compileArgs.observation = obsList;
  }

  let tmpCleanup = null;
  let tcStage = { ...t0, args: { ...(t0.args || {}), ...compileArgs } };

  if (opts.retainImportedRuns) {
    const wrapped = buildRetainedRunsWrapper(opts.input, t0, opts.main);
    if (wrapped) {
      tmpCleanup = wrapped.tmpDir;
      const wrappedArgs = { ...compileArgs, input: wrapped.wrappedPath };
      const l1 = unwrap(await load(wrappedArgs), "load");
      const p1 = unwrap(await parse(l1), "parse");
      tcStage = unwrap(await typecheck(p1), "typecheck");
    }
  }

  try {
    const c = unwrap(await compile(tcStage), "compile");
    const m = c.mainModule;
    if (!m) {
      throw new Error("flattening produced no mainModule");
    }
    if (opts.main && m.name !== opts.main) {
      throw new Error(`main module mismatch: expected ${opts.main}, got ${m.name}`);
    }
    const ids = new Set();
    collectIds(m, ids);
    const filteredTypes = new Map();
    if (c.types instanceof Map) {
      for (const [k, v] of c.types.entries()) {
        if (ids.has(k)) filteredTypes.set(k, v);
      }
    }
    const jsonText = outputJson({
      ...c,
      modules: [m],
      types: filteredTypes,
      table: new Map(),
    });
    fs.writeFileSync(opts.out, jsonText, "utf8");
  } finally {
    if (tmpCleanup) {
      fs.rmSync(tmpCleanup, { recursive: true, force: true });
    }
  }
}

main().catch((err) => {
  process.stderr.write((err && err.stack ? err.stack : String(err)) + "\n");
  process.exit(2);
});
