import { execFileSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { appendFileSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { test as base, expect, type Locator, type Page } from "@playwright/test";
import { ApiProcess } from "./api";
import { E2E_DIR } from "./env";

export type Note = { time: number; category: string; description: string; severity: "critical" | "minor" };
export type Spec = { mode?: "notes" | "fail" | "budget"; hold?: boolean; issues?: Note[] };

export const NOTES: Note[] = [
  { time: 2, category: "pacing", description: "The pause before the reveal drags", severity: "minor" },
  { time: 5.5, category: "character_consistency", description: "Her coat changes colour between shots", severity: "critical" },
  { time: 9, category: "audio", description: "Dialogue is clipped at the cut", severity: "minor" },
];

export class Scenario {
  constructor(readonly id: string) {}

  release() {
    writeFileSync(path.join(E2E_DIR, "control", `${this.id}.release`), "");
  }

  // what the fake engine received, recorded when the review started
  async received(): Promise<{ size: number; sha256: string }> {
    const file = path.join(E2E_DIR, "seen", `${this.id}.json`);
    await expect.poll(() => readdirSync(path.dirname(file)).includes(path.basename(file))).toBe(true);
    return JSON.parse(readFileSync(file, "utf8"));
  }

  // a clip whose title tag routes it to this scenario, built with ffmpeg at test time
  clip(opts: { seconds?: number; fps?: string; padBytes?: number } = {}): string {
    return makeClip(this.id, opts);
  }
}

export function scenario(spec: Spec = {}): Scenario {
  const id = randomUUID();
  writeFileSync(path.join(E2E_DIR, "control", `${id}.json`), JSON.stringify({ mode: "notes", issues: NOTES, ...spec }));
  return new Scenario(id);
}

export function makeClip(title: string, opts: { seconds?: number; fps?: string; padBytes?: number } = {}): string {
  const { seconds = 12, fps = "10", padBytes = 0 } = opts;
  const out = path.join(E2E_DIR, "media", `${randomUUID()}.mp4`);
  execFileSync(
    "ffmpeg",
    [
      "-v", "error", "-y", "-f", "lavfi", "-i", `testsrc=s=160x284:r=${fps}:d=${seconds}`,
      "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-metadata", `title=${title}`, out,
    ],
    { stdio: "pipe" },
  );
  if (padBytes > 0) {
    // a free box at the end is valid mp4 padding, so the file stays a real video of the wanted size
    const box = Buffer.alloc(padBytes);
    box.writeUInt32BE(padBytes, 0);
    box.write("free", 4, "ascii");
    appendFileSync(out, box);
  }
  return out;
}

export function sha256(file: string): string {
  return createHash("sha256").update(readFileSync(file)).digest("hex");
}

export function uploadedFiles(): string[] {
  return readdirSync(path.join(E2E_DIR, "uploads")).sort();
}

export const notes = (page: Page): Locator => page.locator("button.note");

export async function chooseFile(page: Page, file: string | { name: string; mimeType: string; buffer: Buffer }) {
  const chooser = page.waitForEvent("filechooser");
  await page.getByText("Choose a video").click();
  await (await chooser).setFiles(file);
}

// the file is built inside the page and dropped the way a desktop drag would
export async function dropFile(page: Page, name: string, bytes: Buffer, fakeSize?: number) {
  const target = page.locator("section.drop");
  const transfer = await page.evaluateHandle(
    ([fileName, data, size]) => {
      const file = new File([new Uint8Array(data as number[])], fileName as string, { type: "video/mp4" });
      if (size) Object.defineProperty(file, "size", { value: size });
      const dt = new DataTransfer();
      dt.items.add(file);
      return dt;
    },
    [name, [...bytes], fakeSize ?? 0] as const,
  );
  await target.dispatchEvent("dragover", { dataTransfer: transfer });
  await expect(target).toHaveClass(/over/);
  await target.dispatchEvent("drop", { dataTransfer: transfer });
}

export const test = base.extend<{ apiUp: void }, { api: ApiProcess }>({
  api: [
    async ({}, use) => {
      const api = new ApiProcess();
      await api.start();
      await use(api);
      await api.stop();
    },
    { scope: "worker" },
  ],
  // a test that stops the API must not leave the next one without it
  apiUp: [
    async ({ api }, use) => {
      await api.start();
      await use();
      await api.start();
    },
    { auto: true },
  ],
});

export { expect };
