"""Store atomik, exporter provenance, dan widget HITL interaktif (ipympl + ipywidgets) untuk NB06b.

Dirancang khusus untuk kurasi proposal FM (2 kelas: Standar, TidakStandar) di dalam Jupyter/VS Code:
- Bebas bug overwrite navigasi (sinkronisasi UI toggle dipisah ketat dari penulisan ke box terpilih).
- Menyimpan provenance per box (`pseudo`, `edited`, `manual`, `deleted`) untuk transparansi laporan KP.
- Autosave atomik ke `outputs/pseudo_labels/hitl_store.json` agar aman di-resume kapan saja.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import CLASS_NAMES, CLASS_TO_ID, ProjectPaths


def init_or_load_hitl_store(pseudo_manifest_path: Path, store_path: Path) -> dict[str, Any]:
    """Muat `hitl_store.json` yang ada, atau inisialisasi baru dari `pseudo_manifest.json` NB06.

    Jika `pseudo_manifest.json` menambah frame baru, frame lama yang sudah direview tetap dipertahankan utuh.
    """
    if not pseudo_manifest_path.exists():
        raise FileNotFoundError(
            f"Proposal NB06 belum ada: {pseudo_manifest_path}. Jalankan NB06_kurasi_anotasi_fm.ipynb dulu."
        )
    manifest = json.loads(pseudo_manifest_path.read_text(encoding="utf-8"))

    if store_path.exists():
        store = json.loads(store_path.read_text(encoding="utf-8"))
    else:
        store = {
            "schema_version": 1,
            "class_names": list(CLASS_NAMES),
            "source_manifest": str(pseudo_manifest_path.name),
            "frames": {},
        }

    frames_map: dict[str, dict] = store.setdefault("frames", {})
    added_frame = False
    for rec in manifest.get("frames", []):
        stem = rec["frame_stem"]
        if stem in frames_map:
            # Jangan pernah menimpa frame yang sudah ada di store HITL.
            continue
        boxes = []
        for det in rec.get("detections", []):
            boxes.append(
                {
                    "box_xyxy": [round(float(v), 2) for v in det["box_xyxy"]],
                    "class_name": det["class_name"],
                    "score": round(float(det.get("score", 0.0)), 5),
                    "source": "pseudo",
                    "deleted": False,
                }
            )
        frames_map[stem] = {
            "frame_stem": stem,
            "camera_id": rec["camera_id"],
            "split": rec.get("split", "train"),
            "image_path": rec["image_path"],
            "width": int(rec["width"]),
            "height": int(rec["height"]),
            "reviewed": False,
            "rejected": False,
            "boxes": boxes,
        }
        added_frame = True

    if added_frame or not store_path.exists():
        save_hitl_store_atomic(store, store_path)
    return store


def save_hitl_store_atomic(store: dict[str, Any], store_path: Path) -> None:
    """Tulis store HITL secara atomik (`.tmp` lalu replace) agar tidak korup saat interupsi."""
    store_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = store_path.with_name(store_path.name + ".tmp")
    tmp_path.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(store_path)


def summarise_hitl_store(store: dict[str, Any]) -> dict[str, Any]:
    """Hitung statistik progres kurasi HITL dan provenance box."""
    frames = list(store.get("frames", {}).values())
    reviewed = sum(1 for f in frames if f.get("reviewed") and not f.get("rejected"))
    rejected = sum(1 for f in frames if f.get("rejected"))
    pending = len(frames) - reviewed - rejected

    active_by_class: Counter[str] = Counter()
    active_by_source: Counter[str] = Counter()
    deleted_count = 0

    for f in frames:
        if f.get("rejected"):
            continue
        for b in f.get("boxes", []):
            if b.get("deleted"):
                deleted_count += 1
                continue
            active_by_class[b["class_name"]] += 1
            active_by_source[b.get("source", "pseudo")] += 1

    return {
        "total_frames": len(frames),
        "reviewed_frames": reviewed,
        "rejected_frames": rejected,
        "pending_frames": pending,
        "active_boxes_by_class": {name: int(active_by_class[name]) for name in CLASS_NAMES},
        "active_boxes_by_source": {
            "pseudo": int(active_by_source["pseudo"]),
            "edited": int(active_by_source["edited"]),
            "manual": int(active_by_source["manual"]),
        },
        "deleted_boxes": deleted_count,
    }


def export_curated_manifest(
    store: dict[str, Any],
    output_path: Path,
    *,
    include_unreviewed_as_pseudo: bool = False,
    allowed_splits: set[str] | None = None,
) -> dict[str, Any]:
    """Ekspor hasil kurasi HITL ke `curated_pseudo_manifest.json` siap pakai di NB07.

    Args:
        include_unreviewed_as_pseudo:
            - False (default, paling bersih): hanya frame berstatus `reviewed` (dan tidak `rejected`)
              yang diekspor ke NB07.
            - True (mode hybrid): frame `reviewed` memakai hasil koreksi manusia, sedangkan frame
              `pending` ikut masuk sebagai pure pseudo-label (frame `rejected` selalu dibuang).
        allowed_splits:
            - None (default): hanya mengizinkan split `train` (backward-compatible).
            - Set eksplisit: mengizinkan split yang tercantum (mis. `{"train", "val"}` untuk HITL v2).
    """
    valid_splits = allowed_splits or {"train"}
    frames_out: list[dict] = []
    provenance_frames: Counter[str] = Counter()
    provenance_boxes: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()

    for stem in sorted(store.get("frames", {})):
        entry = store["frames"][stem]
        frame_split = entry.get("split", "train")
        if frame_split not in valid_splits:
            raise ValueError(f"Frame non-{valid_splits} ditemukan di HITL store: {stem} ({frame_split})")
        if entry.get("rejected"):
            provenance_frames["rejected_excluded"] += 1
            continue
        is_reviewed = bool(entry.get("reviewed"))
        if not is_reviewed and not include_unreviewed_as_pseudo:
            provenance_frames["unreviewed_excluded"] += 1
            continue

        detections = []
        for b in entry.get("boxes", []):
            if b.get("deleted"):
                continue
            cname = b["class_name"]
            if cname not in CLASS_TO_ID:
                raise ValueError(f"Kelas tidak valid di {stem}: {cname!r}")
            src_tag = b.get("source", "pseudo")
            detections.append(
                {
                    "class_id": CLASS_TO_ID[cname],
                    "class_name": cname,
                    "score": round(float(b.get("score", 1.0)), 5),
                    "box_xyxy": [round(float(v), 2) for v in b["box_xyxy"]],
                    "source": src_tag,
                }
            )
            class_counts[cname] += 1
            provenance_boxes[src_tag] += 1

        if not detections:
            provenance_frames["empty_excluded"] += 1
            continue

        provenance_frames["human_reviewed" if is_reviewed else "unreviewed_pseudo"] += 1
        frames_out.append(
            {
                "frame_stem": stem,
                "camera_id": entry["camera_id"],
                "split": frame_split,
                "image_path": entry["image_path"],
                "width": int(entry["width"]),
                "height": int(entry["height"]),
                "reviewed": is_reviewed,
                "detections": detections,
            }
        )

    payload = {
        "status": "complete",
        "policy": (
            "hitl_reviewed_plus_unreviewed_pseudo"
            if include_unreviewed_as_pseudo
            else "hitl_reviewed_only"
        ),
        "class_names": list(CLASS_NAMES),
        "summary": {
            "exported_frames": len(frames_out),
            "frames_by_status": dict(provenance_frames),
            "boxes_by_class": {name: int(class_counts[name]) for name in CLASS_NAMES},
            "boxes_by_source": dict(provenance_boxes),
        },
        "frames": frames_out,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.is_file():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if existing == payload:
            return payload
        raise RuntimeError(
            f"Refusing to replace a different curated manifest: {output_path}. "
            "Choose a new versioned output_path so the prior export remains available."
        )
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(output_path)
    return payload


class HitlCuratorApp:
    """Widget interaktif gaya NB02b (`%matplotlib widget` + `ipywidgets`) untuk 2 kelas."""

    COLORS = {
        "Standar": "#00d4ff",
        "TidakStandar": "#ff3b30",
    }

    def __init__(self, paths: ProjectPaths, store_path: Path, pseudo_manifest_path: Path) -> None:
        import ipywidgets as widgets
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from PIL import Image

        self.widgets = widgets
        self.plt = plt
        self.Rectangle = Rectangle
        self.Image = Image

        self.paths = paths
        self.store_path = store_path
        self.store = init_or_load_hitl_store(pseudo_manifest_path, store_path)
        self.all_stems = sorted(self.store["frames"].keys())
        if not self.all_stems:
            raise RuntimeError("Tidak ada frame proposal untuk dikurasi.")

        self.filtered_stems = list(self.all_stems)
        self.current_pos = 0
        self.selected_box_idx: int | None = None
        self.show_labels: bool = True
        self._syncing_ui = False
        self._undo_stack: list[list[dict]] = []
        self._drag_start_data: tuple[float, float] | None = None
        self._drag_start_px: tuple[float, float] | None = None
        self._drag_patch = None
        self._cached_img_stem: str | None = None
        self._cached_rgb = None

        # --- Kontrol UI ---
        self.filter_dd = widgets.Dropdown(
            options=[
                ("Semua frame", "all"),
                ("Belum direview", "pending"),
                ("Sudah direview", "reviewed"),
                ("Ditolak", "rejected"),
            ],
            value="all",
            description="Filter:",
            layout=widgets.Layout(width="210px"),
        )
        self.jump_int = widgets.BoundedIntText(
            value=1, min=1, max=max(len(self.all_stems), 1), description="No:", layout=widgets.Layout(width="120px")
        )
        self.btn_prev = widgets.Button(description="◀ Prev (p/←)", layout=widgets.Layout(width="115px"))
        self.btn_next = widgets.Button(description="Next (n/→) ▶", layout=widgets.Layout(width="115px"))
        self.btn_review = widgets.Button(
            description="✓ Reviewed + Next (r)", button_style="success", layout=widgets.Layout(width="175px")
        )
        self.btn_reject = widgets.Button(
            description="✕ Tolak Frame", button_style="danger", layout=widgets.Layout(width="120px")
        )
        self.btn_undo = widgets.Button(description="↶ Undo (u)", layout=widgets.Layout(width="100px"))
        self.btn_delete = widgets.Button(
            description="🗑 Hapus Box (x)", button_style="warning", layout=widgets.Layout(width="135px")
        )
        self.btn_toggle_labels = widgets.ToggleButton(
            value=True,
            description="🏷 Label: ON (l)",
            tooltip="Sembunyikan/tampilkan teks label di atas bbox (hotkey: l)",
            layout=widgets.Layout(width="145px"),
        )
        self.class_toggle = widgets.ToggleButtons(
            options=[("1: Standar", "Standar"), ("2: TidakStandar", "TidakStandar")],
            value="TidakStandar",
            description="Kelas:",
            style={"button_width": "140px"},
        )
        self.status_html = widgets.HTML()

        # --- Canvas Matplotlib interaktif ---
        self.fig, self.ax = plt.subplots(figsize=(9.5, 6.2))
        self.fig.canvas.header_visible = False
        self.fig.canvas.toolbar_visible = True

        # Matikan default keymap Matplotlib (mis. 'r'=home, 'p'=pan, 'l'=log-scale) agar tidak bentrok dengan hotkey kurasi.
        manager = getattr(self.fig.canvas, "manager", None)
        if manager is not None and getattr(manager, "key_press_handler_id", None) is not None:
            self.fig.canvas.mpl_disconnect(manager.key_press_handler_id)

        # Event wiring (guard `_syncing_ui` mencegah bug overwrite navigasi; custom drag menggantikan RectangleSelector
        # yang crash di Matplotlib 3.11 ketika tombol 'r' ditekan saat interactive=False).
        self.filter_dd.observe(self._on_filter_change, names="value")
        self.jump_int.observe(self._on_jump_change, names="value")
        self.class_toggle.observe(self._on_class_toggle_write, names="value")
        self.btn_toggle_labels.observe(self._on_label_toggle_change, names="value")
        self.btn_prev.on_click(lambda _: self.step(-1))
        self.btn_next.on_click(lambda _: self.step(+1))
        self.btn_review.on_click(lambda _: self.mark_reviewed_and_next())
        self.btn_reject.on_click(lambda _: self.toggle_reject_and_next())
        self.btn_undo.on_click(lambda _: self.undo())
        self.btn_delete.on_click(lambda _: self.delete_selected_box())
        self.fig.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.fig.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key_press)

        self._apply_filter("all", keep_stem=None)
        first_pending = next(
            (i for i, s in enumerate(self.filtered_stems) if not self.store["frames"][s].get("reviewed") and not self.store["frames"][s].get("rejected")),
            0,
        )
        self.current_pos = first_pending
        self._render()

    def display(self) -> None:
        from IPython.display import display

        row1 = self.widgets.HBox([self.filter_dd, self.jump_int, self.btn_prev, self.btn_next, self.btn_review, self.btn_reject])
        row2 = self.widgets.HBox([self.class_toggle, self.btn_delete, self.btn_undo, self.btn_toggle_labels])
        display(self.widgets.VBox([row1, row2, self.status_html]))

    def _current_entry(self) -> dict:
        return self.store["frames"][self.filtered_stems[self.current_pos]]

    def _active_box_indices(self, entry: dict) -> list[int]:
        return [i for i, b in enumerate(entry["boxes"]) if not b.get("deleted")]

    def _push_undo(self) -> None:
        self._undo_stack.append(copy.deepcopy(self._current_entry()["boxes"]))
        if len(self._undo_stack) > 30:
            self._undo_stack.pop(0)

    def _autosave(self) -> None:
        save_hitl_store_atomic(self.store, self.store_path)

    def _sync_toggle_readonly(self, class_name: str | None) -> None:
        """Perbarui tampilan ToggleButtons TANPA menulis ke box terpilih (mencegah bug R12)."""
        if class_name not in CLASS_NAMES:
            return
        self._syncing_ui = True
        try:
            self.class_toggle.value = class_name
        finally:
            self._syncing_ui = False

    def _apply_filter(self, mode: str, keep_stem: str | None) -> None:
        stems = []
        for s in self.all_stems:
            e = self.store["frames"][s]
            if mode == "all":
                stems.append(s)
            elif mode == "pending" and not e.get("reviewed") and not e.get("rejected"):
                stems.append(s)
            elif mode == "reviewed" and e.get("reviewed") and not e.get("rejected"):
                stems.append(s)
            elif mode == "rejected" and e.get("rejected"):
                stems.append(s)
        if not stems:
            stems = list(self.all_stems)
            self._syncing_ui = True
            self.filter_dd.value = "all"
            self._syncing_ui = False
        self.filtered_stems = stems
        if keep_stem and keep_stem in stems:
            self.current_pos = stems.index(keep_stem)
        else:
            self.current_pos = min(self.current_pos, len(stems) - 1)
        self._undo_stack.clear()
        self.selected_box_idx = None

    def _on_filter_change(self, change) -> None:
        if self._syncing_ui:
            return
        self._apply_filter(change["new"], keep_stem=None)
        self._render()

    def _on_jump_change(self, change) -> None:
        if self._syncing_ui:
            return
        idx = max(0, min(len(self.filtered_stems) - 1, int(change["new"]) - 1))
        self.current_pos = idx
        self._undo_stack.clear()
        self.selected_box_idx = None
        self._render()

    def _on_class_toggle_write(self, change) -> None:
        if self._syncing_ui or self.selected_box_idx is None:
            return
        entry = self._current_entry()
        box = entry["boxes"][self.selected_box_idx]
        if box.get("deleted") or box["class_name"] == change["new"]:
            return
        self._push_undo()
        box["class_name"] = change["new"]
        if box.get("source") == "pseudo":
            box["source"] = "edited"
        self._autosave()
        self._render()

    def _on_label_toggle_change(self, change) -> None:
        self.show_labels = bool(change["new"])
        self.btn_toggle_labels.description = "🏷 Label: ON (l)" if self.show_labels else "🏷 Label: OFF (l)"
        self.btn_toggle_labels.button_style = "" if self.show_labels else "info"
        if not self._syncing_ui:
            self._render()

    def toggle_labels(self) -> None:
        self.btn_toggle_labels.value = not bool(self.btn_toggle_labels.value)

    def _toolbar_active(self) -> bool:
        tb = getattr(self.fig.canvas, "toolbar", None)
        return bool(tb is not None and getattr(tb, "mode", ""))

    def _clear_drag_state(self) -> None:
        self._drag_start_data = None
        self._drag_start_px = None
        if self._drag_patch is not None:
            try:
                self._drag_patch.remove()
            except ValueError:
                pass
            self._drag_patch = None

    def _on_mouse_press(self, event) -> None:
        if getattr(event, "button", None) != 1 or self._toolbar_active():
            return
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        self._clear_drag_state()
        self._drag_start_data = (float(event.xdata), float(event.ydata))
        self._drag_start_px = (float(event.x), float(event.y))

    def _on_mouse_move(self, event) -> None:
        if self._drag_start_data is None or self._drag_start_px is None:
            return
        if event.xdata is None or event.ydata is None:
            return
        dx_px = abs(float(event.x) - self._drag_start_px[0])
        dy_px = abs(float(event.y) - self._drag_start_px[1])
        if max(dx_px, dy_px) < 5:
            return
        entry = self._current_entry()
        w, h = float(entry["width"]), float(entry["height"])
        x1, x2 = sorted([max(0.0, min(w, self._drag_start_data[0])), max(0.0, min(w, float(event.xdata)))])
        y1, y2 = sorted([max(0.0, min(h, self._drag_start_data[1])), max(0.0, min(h, float(event.ydata)))])
        if self._drag_patch is None:
            self._drag_patch = self.Rectangle(
                (x1, y1),
                max(x2 - x1, 1.0),
                max(y2 - y1, 1.0),
                fill=False,
                edgecolor="#ffea00",
                linewidth=2.0,
                linestyle="--",
            )
            self.ax.add_patch(self._drag_patch)
        else:
            self._drag_patch.set_xy((x1, y1))
            self._drag_patch.set_width(max(x2 - x1, 1.0))
            self._drag_patch.set_height(max(y2 - y1, 1.0))
        self.fig.canvas.draw_idle()

    def _on_mouse_release(self, event) -> None:
        if self._drag_start_data is None or self._drag_start_px is None:
            return
        start_data = self._drag_start_data
        start_px = self._drag_start_px
        self._clear_drag_state()

        if event.xdata is not None and event.ydata is not None:
            end_data = (float(event.xdata), float(event.ydata))
        else:
            inv = self.ax.transData.inverted().transform((float(event.x), float(event.y)))
            end_data = (float(inv[0]), float(inv[1]))
        end_px = (float(event.x), float(event.y))

        dx_px = abs(end_px[0] - start_px[0])
        dy_px = abs(end_px[1] - start_px[1])
        entry = self._current_entry()

        if dx_px >= 6 and dy_px >= 6:
            # Drag -> tambah bbox manual baru
            w, h = float(entry["width"]), float(entry["height"])
            x1, x2 = sorted([max(0.0, min(w, start_data[0])), max(0.0, min(w, end_data[0]))])
            y1, y2 = sorted([max(0.0, min(h, start_data[1])), max(0.0, min(h, end_data[1]))])
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                self._push_undo()
                entry["boxes"].append(
                    {
                        "box_xyxy": [round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)],
                        "class_name": self.class_toggle.value,
                        "score": 1.0,
                        "source": "manual",
                        "deleted": False,
                    }
                )
                self.selected_box_idx = len(entry["boxes"]) - 1
                self._autosave()
            self._render()
            return

        # Klik biasa -> pilih bbox terkecil yang memuat titik klik
        cx, cy = start_data
        hits = []
        for idx in self._active_box_indices(entry):
            x1, y1, x2, y2 = entry["boxes"][idx]["box_xyxy"]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                area = max((x2 - x1) * (y2 - y1), 1.0)
                hits.append((area, idx))
        if hits:
            hits.sort()
            self.selected_box_idx = hits[0][1]
            self._sync_toggle_readonly(entry["boxes"][self.selected_box_idx]["class_name"])
            self._render()
        else:
            self.fig.canvas.draw_idle()

    def _on_key_press(self, event) -> None:
        key = (event.key or "").lower()
        if key == "1":
            self.set_selected_class("Standar")
        elif key == "2":
            self.set_selected_class("TidakStandar")
        elif key in ("x", "delete", "backspace"):
            self.delete_selected_box()
        elif key == "u":
            self.undo()
        elif key in ("l", "h"):
            self.toggle_labels()
        elif key == "r":
            self.mark_reviewed_and_next()
        elif key in ("p", "left"):
            self.step(-1)
        elif key in ("n", "right"):
            self.step(+1)

    def set_selected_class(self, class_name: str) -> None:
        if self.selected_box_idx is None:
            self._sync_toggle_readonly(class_name)
            return
        entry = self._current_entry()
        box = entry["boxes"][self.selected_box_idx]
        if box.get("deleted"):
            return
        self._push_undo()
        box["class_name"] = class_name
        if box.get("source") == "pseudo":
            box["source"] = "edited"
        self._sync_toggle_readonly(class_name)
        self._autosave()
        self._render()

    def delete_selected_box(self) -> None:
        if self.selected_box_idx is None:
            return
        entry = self._current_entry()
        box = entry["boxes"][self.selected_box_idx]
        if box.get("deleted"):
            return
        self._push_undo()
        box["deleted"] = True
        active = self._active_box_indices(entry)
        self.selected_box_idx = active[-1] if active else None
        if self.selected_box_idx is not None:
            self._sync_toggle_readonly(entry["boxes"][self.selected_box_idx]["class_name"])
        self._autosave()
        self._render()

    def undo(self) -> None:
        if not self._undo_stack:
            return
        entry = self._current_entry()
        entry["boxes"] = self._undo_stack.pop()
        active = self._active_box_indices(entry)
        self.selected_box_idx = active[-1] if active else None
        self._autosave()
        self._render()

    def mark_reviewed_and_next(self) -> None:
        entry = self._current_entry()
        entry["reviewed"] = True
        entry["rejected"] = False
        self._autosave()
        # Tetap pertahankan frame di daftar aktif agar bisa di-traceback dengan 'p' / '←'.
        self.step(+1)

    def toggle_reject_and_next(self) -> None:
        entry = self._current_entry()
        entry["rejected"] = not entry.get("rejected", False)
        if entry["rejected"]:
            entry["reviewed"] = False
        self._autosave()
        if self.filter_dd.value == "pending":
            self._apply_filter("pending", keep_stem=None)
            self._render()
        else:
            self.step(+1)

    def step(self, delta: int) -> None:
        self.current_pos = (self.current_pos + delta) % len(self.filtered_stems)
        self._undo_stack.clear()
        entry = self._current_entry()
        active = self._active_box_indices(entry)
        self.selected_box_idx = active[0] if active else None
        if self.selected_box_idx is not None:
            self._sync_toggle_readonly(entry["boxes"][self.selected_box_idx]["class_name"])
        self._render()

    def _render(self) -> None:
        entry = self._current_entry()
        stem = entry["frame_stem"]
        if self._cached_img_stem != stem or self._cached_rgb is None:
            img_path = self.paths.root / entry["image_path"]
            with self.Image.open(img_path) as img:
                self._cached_rgb = img.convert("RGB")
            self._cached_img_stem = stem

        self._drag_patch = None
        self.ax.clear()
        self.ax.imshow(self._cached_rgb)
        active = self._active_box_indices(entry)
        if self.selected_box_idx not in active:
            self.selected_box_idx = active[0] if active else None

        for idx in active:
            b = entry["boxes"][idx]
            x1, y1, x2, y2 = b["box_xyxy"]
            cname = b["class_name"]
            is_sel = idx == self.selected_box_idx
            edge = "#ffea00" if is_sel else self.COLORS.get(cname, "#ffffff")
            lw = 2.6 if is_sel else 1.7
            rect = self.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=edge, linewidth=lw)
            self.ax.add_patch(rect)
            if self.show_labels:
                tag = f"{cname[:4]} {b.get('score', 1.0):.2f} [{b.get('source', 'p')[0]}]"
                self.ax.text(
                    x1,
                    max(0, y1 - 4),
                    tag,
                    color=edge,
                    fontsize=8,
                    fontweight="bold" if is_sel else "normal",
                    bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.2, "edgecolor": "none"},
                )

        status_badge = "DITOLAK" if entry.get("rejected") else ("REVIEWED" if entry.get("reviewed") else "PENDING")
        self.ax.set_title(
            f"[{self.current_pos + 1}/{len(self.filtered_stems)}] {entry['camera_id']} | "
            f"{stem} | {status_badge} | {len(active)} box aktif",
            fontsize=10,
        )
        self.ax.axis("off")

        self._syncing_ui = True
        self.jump_int.max = max(len(self.filtered_stems), 1)
        self.jump_int.value = self.current_pos + 1
        self._syncing_ui = False

        sel_info = "tidak ada"
        if self.selected_box_idx is not None:
            sb = entry["boxes"][self.selected_box_idx]
            sel_info = f"<b>{sb['class_name']}</b> (conf={sb.get('score', 1.0):.2f}, {sb.get('source', 'pseudo')})"

        stats = summarise_hitl_store(self.store)
        self.status_html.value = (
            f"<b>Progres HITL:</b> Reviewed <b>{stats['reviewed_frames']}</b> / {stats['total_frames']} "
            f"(Pending: {stats['pending_frames']}, Ditolak: {stats['rejected_frames']}) &nbsp;|&nbsp; "
            f"<b>Box Terpilih:</b> {sel_info}<br/>"
            f"<b>Box Aktif:</b> Standar={stats['active_boxes_by_class']['Standar']}, "
            f"TidakStandar={stats['active_boxes_by_class']['TidakStandar']} &nbsp;|&nbsp; "
            f"<b>Sumber:</b> pseudo={stats['active_boxes_by_source']['pseudo']}, "
            f"edited={stats['active_boxes_by_source']['edited']}, "
            f"manual={stats['active_boxes_by_source']['manual']}, "
            f"deleted={stats['deleted_boxes']}"
        )
        self.fig.canvas.draw_idle()
