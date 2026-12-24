# DESIGN.md — Dashboard Analitik CCTV Lampu Kendaraan (IBM Carbon)

> **Reference:** Adapted from [IBM Design System analysis](https://github.com/VoltAgent/awesome-design-md/tree/main/design-md/ibm) (`VoltAgent/awesome-design-md`), tailored for the Diskominfo & Matematika ITS Streamlit dashboard (`deploy_streamlit/`).

## 1. Visual Character
Flat-square enterprise precision: crisp white canvas, charcoal typography, single confident accent (**IBM Blue `#0F62FE`**), thin `1px` hairline borders, **zero drop shadows**, and deliberately sharp corners (`0px–2px`).

## 2. Color Tokens
| Token | Hex | Role |
| --- | --- | --- |
| `canvas` | `#FFFFFF` | Primary page & panel background |
| `surface-1` | `#F4F4F4` | Table headers, metric strips, subtle bands |
| `surface-2` | `#E0E0E0` | Dividers, strong structural borders |
| `ink` | `#161616` | Primary text, headings, KPI numbers |
| `ink-muted` | `#525252` | Secondary labels, captions, table headers |
| `ink-subtle` | `#6F6F6F` | Metadata hints (WCAG AA on white) |
| `primary` | `#0F62FE` | Single accent: active tab, primary button, key series |
| `primary-hover` | `#0050E6` | Hover state |
| `primary-pressed` | `#0043CE` | Active/pressed state |
| `primary-soft` | `#EDF5FF` | Active row, live banner, info badge fill |
| `success` | `#24A148` | `Real-time OK`, `Standar` tag indicator |
| `warning-bar` | `#F1C21B` | Bar/swatch only (never yellow text on white) |
| `warning-text` | `#8E6A00` | Accessible amber text on `#FCF4D6` |
| `danger` | `#DA1E28` | `TidakStandar` badge, alert, error fallback |
| `danger-soft` | `#FFF1F1` | Soft error / `TidakStandar` pill background |

## 3. Chart Series Palette (Carbon-Aligned)
- `Teacher v3` (reference): `#161616`
- `Hybrid Feature+Response KD` (featured student): `#0F62FE`
- `Response-Only KD`: `#4589FF`
- `Feature-Only KD`: `#B28600`
- `Student Baseline`: `#8D8D8D`

## 4. Typography
- **Font Stack:** `'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif`
- **Numerals:** `font-variant-numeric: tabular-nums` on every KPI, table numeric column, video clock, frame counter, and score.
- **Weights:** `300`/`400` display titles, `400` body, `600` labels/buttons/emphasis. Never bold-scream every line.

## 5. Geometry & Elevation
- **Radius:** `0px` for buttons, containers, tabs, and video frame; `2px` max for status tags/swatches.
- **Shadows:** `none`. Hierarchy comes strictly from surface shift (`#FFFFFF` vs `#F4F4F4`) and `1px` hairlines (`#E0E0E0`).
- **Nesting Cap:** Max 1 outer container border per section; subdivide internally with horizontal `border-bottom` hairlines, never box-in-box-in-box.

## 6. Component Rules & Anti-Slop Guardrails
- **Do:** Explicit `Lihat Foto` button on every crossing row; focus-visible `2px solid #0F62FE` outline; keyboard `Escape` closes modal and returns focus.
- **Do:** Label `Temporal F1` explicitly as *Fidelity / Kesepakatan Waktu vs Teacher v3 (bukan akurasi GT)*.
- **Don't:** No gradients, glassmorphism, floating hover lift shadows, rainbow charts, emojis in section chrome, or neon `#FF0000`/`#FFDC00` swatches.
- **Don't:** No continuous 60 Hz `requestAnimationFrame` loops; use throttled `timeupdate` (~4 Hz).
