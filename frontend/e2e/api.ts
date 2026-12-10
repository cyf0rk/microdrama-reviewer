import { spawn, type ChildProcess } from "node:child_process";
import { API_PORT, E2E_DIR, MAX_UPLOAD_MB } from "./env";

const health = `http://127.0.0.1:${API_PORT}/api/health`;

async function answers(): Promise<boolean> {
  try {
    return (await fetch(health, { signal: AbortSignal.timeout(1000) })).ok;
  } catch {
    return false;
  }
}

// owns the fake-engine API process so a test can take it down and bring it back
export class ApiProcess {
  private child: ChildProcess | null = null;

  get running() {
    return this.child !== null;
  }

  async start(extraEnv: Record<string, string> = {}) {
    if (this.child) return;
    if (await answers()) throw new Error(`port ${API_PORT} is already served, refusing to reuse it`);
    const child = spawn("uv", ["run", "--project", "../backend", "python", "e2e/server.py"], {
      env: {
        ...process.env,
        E2E_DIR,
        E2E_API_PORT: String(API_PORT),
        E2E_MAX_BYTES: String(MAX_UPLOAD_MB * 1024 * 1024),
        ANTHROPIC_API_KEY: "",
        ...extraEnv,
      },
      stdio: process.env.E2E_DEBUG ? "inherit" : "ignore",
      // own process group so the whole tree can be signalled
      detached: true,
    });
    this.child = child;
    child.on("exit", () => {
      if (this.child === child) this.child = null;
    });
    for (let i = 0; i < 300; i++) {
      if (this.child !== child) throw new Error("the API launcher exited during startup");
      if (await answers()) return;
      await new Promise((r) => setTimeout(r, 100));
    }
    throw new Error("the API did not come up");
  }

  async stop() {
    const child = this.child;
    if (!child) return;
    const exited = new Promise<void>((resolve) => child.once("exit", () => resolve()));
    // SIGKILL because a held review thread would keep a graceful shutdown waiting
    process.kill(-child.pid!, "SIGKILL");
    await exited;
    this.child = null;
  }
}
