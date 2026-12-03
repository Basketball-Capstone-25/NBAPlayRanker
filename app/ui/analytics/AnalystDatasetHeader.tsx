import React from "react";
import Link from "next/link";
import type { SavedQueryDataset } from "../../domain/saved-query";
import styles from "./AnalystDatasetHeader.module.css";

const pages: Record<string, { title: string; description: string; labels?: [string, string]; shots?: boolean }> = {
  "/data-explorer": { title: "Data Explorer", description: "Browse, filter and export the recorded data." },
  "/model-metrics": { title: "Model Metrics", description: "See how closely model predictions matched actual results.",
    labels: ["Stage 1 Play Type Model", "Stage 2 Shot Model"] },
  // Shots are left out of Feature Analysis for now.
  "/statistical-analysis": { title: "Feature Analysis", description: "Explore the sample, the inputs and their relationship to scoring.",
    labels: ["Stage 1 Play Types ML", ""], shots: false },
};

export default function AnalystDatasetHeader({ page, dataset }: {
  page: "/data-explorer" | "/model-metrics" | "/statistical-analysis";
  dataset: SavedQueryDataset;
}) {
  const { title, description, labels = ["Play types", "Shots"], shots = true } = pages[page];
  return (
    <header className={styles.header}>
      <div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      <nav className={styles.switcher} aria-label="Dataset">
        <Link href={page + "?dataset=synergy"} scroll={false} aria-current={dataset === "synergy" ? "page" : undefined}>{labels[0]}</Link>
        {shots ? <Link href={page + "?dataset=shots"} scroll={false} aria-current={dataset === "shots" ? "page" : undefined}>{labels[1]}</Link> : null}
      </nav>
    </header>
  );
}
