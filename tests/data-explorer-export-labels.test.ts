import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const read = (file: string) => readFileSync(`app/ui/data-explorer/${file}`, "utf8");

describe("Data Explorer export buttons", () => {
  it("say Export with the file type and show the spreadsheet icon", () => {
    expect(read("DataExplorerClient.tsx")).toContain('"Export CSV"');
    const shots = read("ShotDataExplorer.tsx");
    expect(shots).toContain('"Export CSV"');
    expect(shots).toContain('"Export JSON"');
    const clutch = read("ClutchReportPanel.tsx");
    expect(clutch).toContain('"Export PDF"');
    expect(clutch).toContain('"Export CSV"');
    for (const file of ["DataExplorerClient.tsx", "ShotDataExplorer.tsx", "ClutchReportPanel.tsx"]) {
      expect(read(file)).toContain("<ExportIcon />");
    }
  });
});
