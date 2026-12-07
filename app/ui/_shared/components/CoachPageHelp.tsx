import React from "react";
import styles from "./coach-page-help.module.css";

export default function CoachPageHelp({ children }: { children: string }) {
  return (
    <details className={styles.help}>
      <summary>What’s this page for?</summary>
      <p>{children}</p>
    </details>
  );
}
