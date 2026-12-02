// @vitest-environment jsdom
import React from "react";
import { test, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { Table } from "./main";
import { compatible } from "./core";
test("empty recording table communicates its state", () => {
  render(<Table heads={["Recording"]} rows={[]} />);
  expect(screen.getByText("No entries yet.")).toBeTruthy();
});
test("table renders measured values", () => {
  render(<Table heads={["Model", "Trials"]} rows={[["CNN", 180]]} />);
  expect(screen.getByText("180")).toBeTruthy();
});
test("only compares identical test cohorts", () => {
  expect(
    compatible([{ heldout_sha256: "a" }, { heldout_sha256: "b" }], {
      heldout_sha256: "b",
    }),
  ).toHaveLength(1);
});
import { targetStatus } from "./Accuracy";
test("target checks use unrounded metrics and strict validation and test thresholds", () => {
  expect(targetStatus("Training", 0.82)).toBe("In range");
  expect(targetStatus("Training", 0.9)).toBe("In range");
  expect(targetStatus("Training", 0.91)).toBe("Above range");
  expect(targetStatus("Validation", 0.6)).toBe("Below target");
  expect(targetStatus("Test", 0.75)).toBe("Below target");
  expect(targetStatus("Test", 0.75001)).toBe("Reached");
});
