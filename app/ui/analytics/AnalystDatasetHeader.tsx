import React from "react";
import Link from "next/link";
import type { SavedQueryDataset } from "../../domain/saved-query";
import styles from "./AnalystDatasetHeader.module.css";

const pages = {
  "/data-explorer": { title: "Data Explorer", description: "Browse, filter and export the recorded data." },
  "/model-metrics": { title: "Model Metrics", description: "See how closely model predictions matched actual results." },
  "/statistical-analysis": { title: "Statistical Analysis", description: "Explore the sample, the inputs and their relationship to scoring." },
};

export default function AnalystDatasetHeader({ page, dataset }: {
  page: keyof typeof pages;
  dataset: SavedQueryDataset;
}) {
  const { title, description } = pages[page];
  return (
    <header className={styles.header}>
      <div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      <nav className={styles.switcher} aria-label="Dataset">
        <Link href={page + "?dataset=synergy"} scroll={false} aria-current={dataset === "synergy" ? "page" : undefined}>Play types</Link>
        <Link href={page + "?dataset=shots"} scroll={false} aria-current={dataset === "shots" ? "page" : undefined}>Shots</Link>
      </nav>
    </header>
  );
}
