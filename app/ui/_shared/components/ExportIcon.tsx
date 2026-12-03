// UI Layer — spreadsheet icon shown on export buttons.

import React from "react";

/** A small spreadsheet glyph; decorative, so screen readers skip it. */
export default function ExportIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" focusable="false"
      style={{ verticalAlign: "-3px", marginRight: 6, flex: "none" }}>
      <rect x="3" y="2" width="18" height="20" rx="2.5" fill="#1f8f4e" />
      <path d="M7 7h10M7 11.5h10M7 16h10M12 7v9" stroke="#fff" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}
