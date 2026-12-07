import { chooseFile, dropFile, expect, NOTES, notes, scenario, test } from "./fixtures";
import { readFileSync } from "node:fs";

const FAILED = "The review failed. Please try again.";
const LIMIT = "The review limit has been reached.";

test("file button upload shows reviewing, then notes and a playable video", async ({ page }) => {
  const s = scenario({ hold: true });
  await page.goto("/");
  await chooseFile(page, s.clip());

  await expect(page.getByRole("status")).toContainText("Reviewing");
  await expect(page).toHaveURL(/\?id=[0-9a-f-]{36}$/);
  s.release();

  await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();
  const first = notes(page).nth(0);
  await expect(first.locator(".time")).toHaveText("0:02.0");
  await expect(first).toContainText("pacing");
  await expect(first.locator(".sev")).toHaveText("minor");
  await expect(first).toContainText("The pause before the reveal drags");
  const second = notes(page).nth(1);
  await expect(second).toContainText("character consistency");
  await expect(second.locator(".sev")).toHaveText("critical");

  const video = page.locator("video");
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1);
  expect(await video.evaluate((v: HTMLVideoElement) => [Math.round(v.duration), v.videoWidth])).toEqual([12, 160]);
  await video.evaluate((v: HTMLVideoElement) => {
    v.muted = true;
    return v.play();
  });
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeGreaterThan(0.3);
});

test("clicking a note seeks and highlights it, and the highlight follows the playhead", async ({ page }) => {
  const s = scenario();
  await page.goto("/");
  await chooseFile(page, s.clip());
  await expect(notes(page)).toHaveCount(3);
  const video = page.locator("video");
  const time = () => video.evaluate((v: HTMLVideoElement) => v.currentTime);
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1);

  await notes(page).nth(1).click();
  await expect.poll(time).toBeCloseTo(5.5, 0);
  await expect(notes(page).nth(1)).toHaveAttribute("aria-current", "true");
  await expect(notes(page).nth(0)).not.toHaveAttribute("aria-current");
  await expect(notes(page).nth(2)).not.toHaveAttribute("aria-current");

  await video.evaluate((v: HTMLVideoElement) => (v.currentTime = 9.8));
  await expect(notes(page).nth(2)).toHaveAttribute("aria-current", "true");
  await video.evaluate((v: HTMLVideoElement) => (v.currentTime = 0.5));
  await expect(notes(page).nth(0)).toHaveAttribute("aria-current", "true");

  // real playback crosses the midpoint between the first two notes
  await video.evaluate((v: HTMLVideoElement) => {
    v.muted = true;
    v.currentTime = 3;
    return v.play();
  });
  await expect(notes(page).nth(1)).toHaveAttribute("aria-current", "true");
  await expect(notes(page).nth(0)).not.toHaveAttribute("aria-current");
});

test("notes can be reached and activated with the keyboard", async ({ page }) => {
  const s = scenario();
  await page.goto("/");
  await chooseFile(page, s.clip());
  await expect(notes(page)).toHaveCount(3);
  await expect.poll(() => page.locator("video").evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1);

  await page.getByRole("button", { name: "Review another" }).focus();
  await page.keyboard.press("Tab");
  await expect(notes(page).nth(0)).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(notes(page).nth(1)).toBeFocused();
  await page.keyboard.press("Enter");

  await expect(notes(page).nth(1)).toHaveAttribute("aria-current", "true");
  await expect.poll(() => page.locator("video").evaluate((v: HTMLVideoElement) => v.currentTime)).toBeCloseTo(5.5, 0);
});

test("drag and drop upload", async ({ page }) => {
  const s = scenario();
  await page.goto("/");
  await dropFile(page, "dropped.mp4", readFileSync(s.clip()));
  await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();
  await expect(notes(page).nth(2)).toContainText("Dialogue is clipped at the cut");
});

test("refresh while the review runs, and on a finished review", async ({ page }) => {
  const s = scenario({ hold: true });
  await page.goto("/");
  await chooseFile(page, s.clip());
  await expect(page.getByRole("status")).toContainText("Reviewing");

  await page.reload();
  await expect(page.getByRole("status")).toContainText("Reviewing");
  s.release();
  await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();

  await page.reload();
  await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();
  await expect(notes(page)).toHaveCount(3);
});

for (const [name, spec, message] of [
  ["a failed review", { mode: "fail" }, FAILED],
  ["a reached spending cap", { mode: "budget" }, LIMIT],
] as const) {
  test(`${name} shows its own friendly message and nothing internal`, async ({ page }) => {
    const s = scenario(spec);
    await page.goto("/");
    await chooseFile(page, s.clip());

    const alert = page.locator("main [role=alert]");
    await expect(alert).toContainText(message);
    const text = (await page.locator("body").innerText()) + (await page.content());
    expect(text).not.toMatch(/secret-internal-detail|Traceback|sk-ant|\.py|ledger/);
    const id = new URL(page.url()).searchParams.get("id");
    const api = await page.request.get(`/api/reviews/${id}`);
    expect(await api.text()).not.toMatch(/secret-internal-detail|Traceback|sk-ant/);
    if (spec.mode === "fail") await expect(alert).not.toContainText(LIMIT);
    else await expect(alert).not.toContainText(FAILED);

    await alert.getByRole("button", { name: "Review another" }).click();
    await expect(page).toHaveURL(/\/$/);
    await expect(page.getByText("Drop a video here to review it")).toBeVisible();

    const next = scenario();
    await chooseFile(page, next.clip());
    await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();
  });
}

test("a review with zero notes says so", async ({ page }) => {
  const s = scenario({ issues: [] });
  await page.goto("/");
  await chooseFile(page, s.clip());
  await expect(page.getByText("No notes for this episode.")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Notes", exact: true })).toBeVisible();
  await expect(notes(page)).toHaveCount(0);
  await expect(page.locator("video")).toBeVisible();
});

test("note text containing HTML renders as plain text", async ({ page }) => {
  const evil = [
    { time: 1, category: "story", description: '<img src=x onerror="window.__pwned=1"> and <b>bold</b>', severity: "minor" as const },
  ];
  const s = scenario({ issues: evil });
  let dialog = false;
  page.on("dialog", (d) => {
    dialog = true;
    void d.dismiss();
  });
  await page.goto("/");
  await chooseFile(page, s.clip());
  await expect(notes(page)).toHaveCount(1);
  await expect(notes(page).first()).toContainText('<img src=x onerror="window.__pwned=1"> and <b>bold</b>');
  await expect(page.locator(".notes img, .notes b")).toHaveCount(0);
  expect(await page.evaluate(() => (window as unknown as { __pwned?: number }).__pwned)).toBeUndefined();
  expect(dialog).toBe(false);
});

test("a filename with spaces, unicode and ../ still works", async ({ page }) => {
  const s = scenario();
  await page.goto("/");
  const buffer = readFileSync(s.clip());
  await chooseFile(page, { name: "../../my épisode 日本語 ünï ../01 final.MP4", mimeType: "video/mp4", buffer });
  await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();
  const { size } = await s.received();
  expect(size).toBe(buffer.length);
});

test("a long unbroken note stays inside a 375 px screen on every view", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 700 });
  const overflow = () =>
    page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth) - window.innerWidth);

  await page.goto("/");
  expect(await overflow()).toBeLessThanOrEqual(0);

  const long = "x".repeat(120);
  const s = scenario({ hold: true, issues: [{ ...NOTES[0], description: `Overlong ${long}` }, NOTES[1]] });
  await chooseFile(page, s.clip());
  await expect(page.getByRole("status")).toContainText("Reviewing");
  expect(await overflow()).toBeLessThanOrEqual(0);

  s.release();
  await expect(notes(page)).toHaveCount(2);
  expect(await overflow()).toBeLessThanOrEqual(0);

  await page.getByRole("button", { name: "Review another" }).first().click();
  const failing = scenario({ mode: "fail" });
  await chooseFile(page, failing.clip());
  await expect(page.locator("main [role=alert]")).toBeVisible();
  expect(await overflow()).toBeLessThanOrEqual(0);
});

test("two uploads at once each finish with their own notes", async ({ context }) => {
  const a = scenario({ issues: [{ ...NOTES[0], description: "Note belonging to upload A" }] });
  const b = scenario({ issues: [{ ...NOTES[2], description: "Note belonging to upload B" }] });
  const [pageA, pageB] = [await context.newPage(), await context.newPage()];
  await Promise.all([pageA.goto("/"), pageB.goto("/")]);
  await Promise.all([chooseFile(pageA, a.clip()), chooseFile(pageB, b.clip())]);

  await expect(notes(pageA)).toHaveCount(1);
  await expect(notes(pageB)).toHaveCount(1);
  await expect(notes(pageA).first()).toContainText("Note belonging to upload A");
  await expect(notes(pageB).first()).toContainText("Note belonging to upload B");
  expect(pageA.url()).not.toBe(pageB.url());
});
