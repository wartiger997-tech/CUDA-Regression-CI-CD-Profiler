import { expect, test } from "@playwright/test";

test("dashboard loads and demo comparison renders", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveTitle(/CUDA CI Profiler/);
  await expect(page.getByText("PyTorch / CUDA performance,")).toBeVisible();

  await page.getByRole("button", { name: "Demo" }).click();
  await expect(page.getByText("Regression detected")).toBeVisible();
  await expect(page.getByText("Step Time")).toBeVisible();
  await expect(page.getByText("Kernel regressions")).toBeVisible();
});

test("upload panel is keyboard accessible", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Thresholds" }).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByText("Max latency increase")).toBeVisible();
});