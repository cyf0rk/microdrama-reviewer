import { readFileSync } from "node:fs";
import { chooseFile, dropFile, expect, makeClip, scenario, sha256, test, uploadedFiles } from "./fixtures";
import { MAX_UPLOAD_MB } from "./env";

const MB = 1024 * 1024;

// the server rejects before or after probing, either way no file may be left behind
async function expectNoLeftovers(before: string[]) {
  await expect.poll(() => uploadedFiles()).toEqual(before);
}

async function expectRejected(page: import("@playwright/test").Page, message: string | RegExp) {
  await expect(page.locator("main [role=alert]")).toContainText(message);
  await expect(page).toHaveURL(/\/$/);
  await expect(page.getByText("Drop a video here to review it")).toBeVisible();
}

test.describe("files that must be refused", () => {
  test("wrong extension is refused in the browser without a request", async ({ page }) => {
    const requests: string[] = [];
    page.on("request", (r) => r.url().includes("/api/reviews") && requests.push(r.url()));
    await page.goto("/");
    await chooseFile(page, { name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("hello") });
    await expectRejected(page, "Please choose an mp4, mov, webm or m4v video.");
    expect(requests).toEqual([]);
  });

  test("a text file renamed to .mp4 is refused by the server", async ({ page }) => {
    const before = uploadedFiles();
    await page.goto("/");
    await chooseFile(page, { name: "fake.mp4", mimeType: "video/mp4", buffer: Buffer.from("this is not a video ".repeat(50)) });
    await expectRejected(page, "That file could not be read as a video.");
    await expectNoLeftovers(before);
  });

  test("an empty file is refused", async ({ page }) => {
    const before = uploadedFiles();
    await page.goto("/");
    await chooseFile(page, { name: "empty.mp4", mimeType: "video/mp4", buffer: Buffer.alloc(0) });
    await expectRejected(page, "No file was uploaded.");
    await expectNoLeftovers(before);
  });

  test("a video over 10 minutes is refused", async ({ page }) => {
    const before = uploadedFiles();
    const s = scenario();
    // 14 frames at one per 50 s is a tiny file that reports 11+ minutes
    const clip = s.clip({ seconds: 700, fps: "1/50" });
    await page.goto("/");
    await chooseFile(page, clip);
    await expectRejected(page, "That video is longer than 10 minutes.");
    await expectNoLeftovers(before);
  });

  // the first is cut off while streaming, the second is turned away from the declared length alone
  for (const [name, extra] of [
    ["just over the limit", 0.5],
    ["well over the limit", 3],
  ] as const) {
    test(`a file ${name} is refused with the limit`, async ({ page }) => {
      const before = uploadedFiles();
      const s = scenario();
      const clip = s.clip({ seconds: 2, padBytes: Math.round((MAX_UPLOAD_MB + extra) * MB) });
      await page.goto("/");
      await chooseFile(page, clip);
      await expectRejected(page, `The limit is ${MAX_UPLOAD_MB} MB.`);
      await expectNoLeftovers(before);
    });
  }

  test("a file over the browser's own 500 MB limit never leaves the page", async ({ page }) => {
    const requests: string[] = [];
    page.on("request", (r) => r.url().includes("/api/reviews") && requests.push(r.url()));
    await page.goto("/");
    // sparse size on a tiny file, so no 500 MB is ever allocated
    await dropFile(page, "huge.mp4", Buffer.from("x"), 501 * MB);
    await expectRejected(page, "That file is too large. The limit is 500 MB.");
    expect(requests).toEqual([]);
  });

  test("after a refusal a valid upload still works", async ({ page }) => {
    await page.goto("/");
    await chooseFile(page, { name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("hello") });
    await expect(page.locator("main [role=alert]")).toBeVisible();
    await chooseFile(page, scenario().clip());
    await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();
  });
});

test("an upload over 10 MB through the proxy arrives byte for byte", async ({ page }) => {
  const s = scenario();
  const clip = s.clip({ seconds: 2, padBytes: 11 * MB });
  expect(readFileSync(clip).length).toBeGreaterThan(10 * MB);
  await page.goto("/");
  await chooseFile(page, clip);
  await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();

  const got = await s.received();
  expect(got.size).toBe(readFileSync(clip).length);
  expect(got.sha256).toBe(sha256(clip));
  // the stored video served back is the same file too
  const id = new URL(page.url()).searchParams.get("id");
  const served = await page.request.get(`/api/reviews/${id}/video`);
  expect(served.ok()).toBe(true);
  expect((await served.body()).length).toBe(got.size);
});

test("cancelling a slow upload returns to the start and leaves nothing behind", async ({ page }) => {
  const before = uploadedFiles();
  const s = scenario();
  const clip = s.clip({ seconds: 2, padBytes: 3 * MB });
  await page.goto("/");
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Network.enable");
  await cdp.send("Network.emulateNetworkConditions", {
    offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: 100 * 1024,
  });

  await chooseFile(page, clip);
  const uploading = page.getByText(/Uploading… \d+%/);
  await expect(uploading).toBeVisible();
  await expect(page.getByRole("progressbar", { name: "Upload progress" })).toBeVisible();
  // wait until some bytes have gone so the cancel really interrupts a transfer
  await expect(uploading).not.toHaveText("Uploading… 0%");
  await page.getByRole("button", { name: "Cancel" }).click();

  await expect(page.getByText("Drop a video here to review it")).toBeVisible();
  await expect(page).toHaveURL(/\/$/);
  await expect(page.locator("main [role=alert]")).toHaveCount(0);
  await expectNoLeftovers(before);

  await cdp.send("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 });
  await chooseFile(page, makeClip(scenario().id));
  await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();
});

test.describe("access code", () => {
  test("a wrong code is refused with the server's message, the right one is accepted", async ({ page, api }) => {
    await api.stop();
    await api.start({ ACCESS_CODE: "open-sesame" });
    try {
      const before = uploadedFiles();
      await page.goto("/");
      const s = scenario();
      await page.getByLabel("Access code").fill("nope");
      await chooseFile(page, s.clip());
      await expectRejected(page, "Wrong access code.");
      await expectNoLeftovers(before);

      await page.getByLabel("Access code").fill("open-sesame");
      await chooseFile(page, s.clip());
      await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();

      await page.goto("/");
      await expect(page.getByLabel("Access code")).toHaveValue("open-sesame");
    } finally {
      await api.stop();
      await api.start();
    }
  });
});
