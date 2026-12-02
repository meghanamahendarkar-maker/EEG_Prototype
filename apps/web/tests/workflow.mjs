import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || "/usr/bin/chromium",
  headless: true,
  args: ["--no-sandbox"],
});
try {
  const page = await browser.newPage({
    viewport: { width: 1300, height: 900 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(process.env.EEG_URL || "http://localhost:5173");
  const nav = async (name) => {
    await page
      .locator("nav")
      .getByRole("button", { name, exact: true })
      .click();
  };
  await page.locator(".uplot").waitFor();
  await nav("Accuracy");
  await page
    .getByRole("img", { name: "Accuracy curves", exact: true })
    .waitFor();
  await page
    .getByRole("button", { name: "Inspect MiniRocket test accuracy" })
    .click();
  await page.getByText("Ridge alpha", { exact: true }).waitFor();
  for (const name of [
    "Upload",
    "Signal explorer",
    "Preprocessing",
    "Models",
    "Results",
    "Comparison",
    "Evaluation",
    "Jobs",
    "Dataset",
    "Methodology",
    "Settings",
    "Overview",
  ]) {
    await nav(name);
    await page.locator("h1").waitFor();
  }
  await nav("Upload");
  await page.getByRole("button", { name: "Load sample recording" }).click();
  await page.locator(".uplot").waitFor();
  await page.getByLabel("Jump to cue").selectOption({ index: 1 });
  await page.getByLabel("Trace", { exact: true }).selectOption("Filtered");
  await nav("Preprocessing");
  await page.getByRole("button", { name: "View recorded extraction" }).click();
  await page.getByText(/epochs accepted/).waitFor();
  await nav("Results");
  await page.getByRole("button", { name: "Replay predictions" }).click();
  await page.getByText("Class scores").waitFor();
  await nav("Evaluation");
  const dl = page.waitForEvent("download");
  await page.getByRole("button", { name: "Trial CSV" }).click();
  assert.match((await dl).suggestedFilename(), /csv$/);
  await nav("Upload");
  await page
    .getByRole("button", { name: "Real inference", exact: true })
    .click();
  await page
    .locator("input[type=file]")
    .setInputFiles(
      fileURLToPath(new URL("../../../samples/S011R04.edf", import.meta.url)),
    );
  await page
    .getByRole("heading", { name: "Signal explorer", exact: true })
    .waitFor();
  await page.locator(".uplot").waitFor();
  await nav("Preprocessing");
  await page.getByRole("button", { name: "Extract trials" }).click();
  await page.getByText(/epochs accepted/).waitFor();
  await nav("Results");
  await page.getByRole("button", { name: "Queue inference" }).click();
  await page
    .getByText(/14 classified trials/)
    .first()
    .waitFor({ timeout: 60000 });
  await nav("Evaluation");
  const report = page.waitForEvent("download");
  await page.getByRole("button", { name: "Evaluation JSON" }).click();
  assert.match((await report).suggestedFilename(), /json$/);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByLabel("Navigation").click();
  await nav("Dataset");
  await page.getByRole("heading", { name: "Corpus inventory" }).waitFor();
  assert.equal(
    await page.evaluate(() => document.body.scrollWidth <= window.innerWidth),
    true,
  );
  assert.deepEqual(errors, []);
  console.log(
    "PASS browser workflow: navigation, demo playback, trace controls, extraction, real upload and worker inference, downloads, mobile layout.",
  );
} finally {
  await browser.close();
}
