# DESIGN_PPT.md — Slide Deck & Presentasi (McKinsey Editorial)

> **Reference:** Third-party analysis adapted from [McKinsey DESIGN.md](https://github.com/VoltAgent/awesome-design-md/tree/main/design-md/mckinsey) (`analyzedBy: getdesign.md`, `source: "https://getdesign.md/design-md/mckinsey"`, `license: "getdesign.md License — https://getdesign.md/license"`). Not affiliated with McKinsey & Company.

## 1. Visual Character
Stark editorial consulting authority: stark white slide canvas, deep navy anchors (`#051C2C`), oversized light-weight headlines (`300`), sharp `0px` geometry, and one restrained action accent (**Electric Blue `#2251FF`**). Every slide must pass the **"read only the action title + hero visual in 5 seconds"** test.

## 2. Color Tokens
| Token | Hex | Slide Usage |
| --- | --- | --- |
| `deep-blue` | `#051C2C` | Cover/divider slide background, key headers, table header fill |
| `primary` | `#2251FF` | Key insight highlight, active data series, thin accent rule |
| `primary-pressed` | `#1C44DC` | Emphasized callout bar / secondary blue |
| `primary-tint` | `#D9E8FC` | Subtle highlight band on comparison tables |
| `cyan` | `#00A9F4` | Secondary chart series (contrast vs `#051C2C` & `#2251FF`) |
| `ink` | `#000000` | Action title |
| `text` | `#333333` | Body copy, bullets |
| `text-muted` | `#666666` | Source line, footnotes, axis labels |
| `canvas` | `#FFFFFF` | Content slide background |
| `canvas-soft` | `#F7F7F7` | Subtle zebra rows, callout box background |
| `hairline` | `#E6E6E6` | Horizontal rules, subtle gridlines |
| `error` | `#D51F31` | Alert / `TidakStandar` / key risk marker only |

## 3. Slide Typography (16:9, 13.333 × 7.5 in)
- **Font Family:** `IBM Plex Sans` or `Calibri` / `Arial` fallback if custom font unavailable in PowerPoint/LaTeX Beamer.
- **Eyebrow (Section Label):** `10–11 pt`, Bold (`700`), uppercase, tracking `+0.06em`, color `#2251FF` or `#666666`.
- **Action Title (1–2 lines MAX):** `20–24 pt`, Light/Medium (`300`/`500`), `#000000` — must state the **conclusion**, not just a topic label (e.g., *"Hybrid KD memulihkan 93,7% mAP@50 Teacher dengan 66× lebih sedikit parameter"* instead of *"Hasil Evaluasi Model"*).
- **Body / Bullet:** `12–13 pt`, Regular (`400`), `#333333`, line height `1.35`, max 3–4 concise points per column.
- **Footnote / Source Line:** `8–9 pt`, `#666666`, pinned bottom-left above slide number.

## 4. Layout & Geometry Rules
- **Sharp Chrome:** `0px` corner radius on boxes, divider bars, callouts, and charts. Zero drop shadows, zero rounded gradient pills.
- **Grid:** Consistent outer margins (`0.6 in` left/right, `0.45 in` top, `0.4 in` bottom). Generous whitespace (≥ 30% open canvas).
- **Header Rule:** Thin `1pt` horizontal hairline `#E6E6E6` directly under the action title (with an optional short `2pt` `#2251FF` accent segment on the left).
- **Chart Restraint:** Highlight ONLY 1–2 focal series in `#2251FF` / `#051C2C`; push all comparison baselines to muted cool gray `#B3B3B3` / `#D0D0D0`. Direct data labels on bars; remove redundant chart borders and heavy gridlines.

## 5. Slide Anti-Slop Checklist
- [ ] Every content slide has an **action title** (insight/finding, not generic noun).
- [ ] Max 1 primary visual (chart, diagram, or clean table) + short takeaway strip per slide.
- [ ] Cover & section dividers use solid `#051C2C` (deep navy) with white light-weight type — no stock neon AI backgrounds.
- [ ] No rounded SaaS cards, no rainbow palettes, no walls of text, no unverified metrics.
- [ ] Include explicit caveat tags wherever needed (e.g., *Test set = rare-event challenge*, *Temporal F1 = fidelity vs Teacher v3, not GT*).
