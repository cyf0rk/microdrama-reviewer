import { chooseFile, expect, notes, scenario, test } from "./fixtures";

const NOT_FOUND = "This review was not found. It may have been removed.";

for (const id of ["00000000-0000-4000-8000-000000000000", "not-a-uuid", "%3Cb%3Ex%3C%2Fb%3E"]) {
  test(`an unknown or malformed id (${id}) says the review was not found`, async ({ page }) => {
    await page.goto(`/?id=${id}`);
    await expect(page.locator("main [role=alert]")).toContainText(NOT_FOUND);
    await page.getByRole("button", { name: "Review another" }).click();
    await expect(page.getByText("Drop a video here to review it")).toBeVisible();
    await expect(page).toHaveURL(/\/$/);
  });
}

test("an empty id shows the start screen", async ({ page }) => {
  await page.goto("/?id=");
  await expect(page.getByText("Drop a video here to review it")).toBeVisible();
});

test("browser back and forward move between the start and the result", async ({ page }) => {
  await page.goto("/");
  await chooseFile(page, scenario().clip());
  await expect(notes(page)).toHaveCount(3);
  const resultUrl = page.url();

  await page.goBack();
  await expect(page.getByText("Drop a video here to review it")).toBeVisible();
  await expect(notes(page)).toHaveCount(0);

  await page.goForward();
  await expect(page).toHaveURL(resultUrl);
  await expect(notes(page)).toHaveCount(3);

  await page.getByRole("button", { name: "Review another" }).click();
  await expect(page.getByText("Drop a video here to review it")).toBeVisible();
  await page.goBack();
  await expect(notes(page)).toHaveCount(3);
});

test("the API going away while polling ends in a clear message", async ({ page, api }) => {
  test.setTimeout(90_000);
  const s = scenario({ hold: true });
  await page.goto("/");
  await chooseFile(page, s.clip());
  await expect(page.getByRole("status")).toContainText("Reviewing");

  await api.stop();
  await expect(page.locator("main [role=alert]")).toContainText("Could not reach the server. Please refresh to try again.", { timeout: 30_000 });
});

test("an API restarted mid-review reports the restart and then works again", async ({ page, api }) => {
  test.setTimeout(90_000);
  const s = scenario({ hold: true });
  await page.goto("/");
  await chooseFile(page, s.clip());
  await expect(page.getByRole("status")).toContainText("Reviewing");

  await api.stop();
  await api.start();
  await expect(page.locator("main [role=alert]")).toContainText("The server restarted, please upload again.", { timeout: 30_000 });

  await page.getByRole("button", { name: "Review another" }).click();
  await chooseFile(page, scenario().clip());
  await expect(page.getByRole("heading", { name: "3 notes" })).toBeVisible();
});
