import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const read = (file: string) => readFileSync(`app/ui/data-explorer/${file}`, "utf8");

describe("Data Explorer export buttons", () => {
  it("name the dataset and file format next to the export icon", () => {
    expect(read("DataExplorerClient.tsx")).toContain('"Export play-type rows (CSV)"');
    const shots = read("ShotDataExplorer.tsx");
    expect(shots).toContain('"Export matching shots (CSV)"');
    expect(shots).toContain('"Export matching shots (JSON)"');
    const clutch = read("ClutchReportPanel.tsx");
    expect(clutch).toContain('"Export clutch report (PDF)"');
    expect(clutch).toContain('"Export clutch report (CSV)"');
    for (const file of ["DataExplorerClient.tsx", "ShotDataExplorer.tsx", "ClutchReportPanel.tsx"]) {
      expect(read(file)).toContain("<ExportIcon />");
    }
  });
});
