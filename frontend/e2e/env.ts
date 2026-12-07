import { mkdirSync, mkdtempSync, realpathSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

// unusual ports so a running dev app on 8000 or 3000 is never hit by mistake
export const API_PORT = 18080;
export const WEB_PORT = 13080;
// the launcher lowers the real 500 MB limit so the limit tests do not need huge files
export const MAX_UPLOAD_MB = 12;

// the runner process creates the directory, workers and both servers inherit it through the environment
process.env.E2E_DIR ??= mkdtempSync(path.join(realpathSync(tmpdir()), "mdr-e2e-"));
export const E2E_DIR = process.env.E2E_DIR;
for (const sub of ["control", "seen", "media", "uploads"]) mkdirSync(path.join(E2E_DIR, sub), { recursive: true });
