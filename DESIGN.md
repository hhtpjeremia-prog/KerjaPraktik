# DESIGN.md — Monitoring CCTV Lampu Kendaraan (Palantir Editorial)

> **Reference:** Third-party analysis adapted from `awesome-design-md/design-md/palantir` (`analyzedBy: getdesign.md`, `license: "getdesign.md License — https://getdesign.md/license"`). Not affiliated with Palantir Technologies.

## 1. Design Read & Dials
Operational CCTV analytics console for Diskominfo Kab. Bogor & Matematika ITS, in a **Palantir stark-white editorial** language: **`ENERGY 1 / RHYTHM 2 / MOTION 1`**.

## 2. Color Tokens (Stark White Editorial)
| Token | Hex | Role |
| --- | --- | --- |
| `canvas` | `#FFFFFF` | Primary page & panel canvas |
| `canvas-soft` | `#F7F7F7` | Sidebar, table headers, subtle bands |
| `primary` | `#1E2124` | Near-black ink, headings, active CTA, dark frame |
| `ink-soft` | `#3A3F45` | Secondary body copy |
| `graphite` | `#595F66` | Captions, axis labels (WCAG AA ≥ 4.5:1 on white) |
| `hairline` | `#D8DCE0` | Crisp 1px rules & structural boundaries |
| `hairline-soft` | `#ECEEF0` | Row separators |
| `accent` | `#2B5945` | Forest green dot indicator, live status, active marker, featured Hybrid KD |
| `accent-soft` | `#EEF4F1` | Soft active row / live banner tint |
| `danger` | `#B42318` | `TidakStandar` badge, alert, error state |
| `danger-soft` | `#FEF3F2` | Soft `TidakStandar` fill |
| `warn-swatch` | `#B28600` | Chart/line swatch only |
| `warn-text` | `#7A5B00` | Accessible amber text on `#FCF6E3` |

## 3. Chart Series Palette (Rationed)
- `Teacher v3` (reference): `#1E2124`
- `Hybrid Feature+Response KD` (featured): `#2B5945`
- `One-Shot Pseudo-Labeling`: `#335C81`
- `Response-Only KD`: `#5A7285`
- `Feature-Only KD`: `#9A7426`
- `Student Baseline`: `#8C9298`

## 4. Typography & Indices
- **Font Stack:** `'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif` (clean neutral sans faithful to Alliance No.1/No.2 proportions without unbundled commercial fonts).
- **Decimal Indices:** Fixed sidebar & section headings use subtle monospace/tabular indices (`/0.1`, `/0.2`, `/0.3`, `/0.4`, `/0.5`) inherited from editorial print specs.
- **Numerals:** `font-variant-numeric: tabular-nums` on every KPI, map popup, table number, clock, and score.

## 5. Geometry & Layout
- **Radius:** `0px` for panels, buttons, sidebar nav, video frames, and map popups; `2px` max for status tags.
- **Shadows:** `none`. Separation comes from `1px` hairlines (`#D8DCE0`) and subtle surface shift (`#FFFFFF` vs `#F7F7F7`).
- **One Focal Point Per Screen:** Sidebar holds 5 separate focused workspaces (`/0.1`–`/0.5`). No dumping video + gallery + tables in one endless scroll.

## 6. One-Line Decision Log (R-31)
- Why stark white? Best readability in meeting rooms, projectors, and printed reports.
- Why `#2B5945` forest green? Calm institutional accent that matches government infrastructure without neon AI vibes.
- Why interactive Leaflet map on `/0.1`? Immediately grounds all 5 real ATCS cameras in Cibinong with honest spider-offset note for Bappenda 1–3 (`-6.484866, 106.835879`).
- Why `Multi-Channel Compare` (`/0.2`)? Eliminates repetitive single-model switching by letting end-users compare 2–4 `(model × camera)` channels side-by-side.
