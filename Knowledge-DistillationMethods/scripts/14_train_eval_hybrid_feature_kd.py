"""Train and evaluate Student Distilled (Hybrid Feature + Response KD) on the shared HITL v2 split."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ProjectPaths  # noqa: E402
from src.eval.kd_ablation_eval import KDAblationSpec, run_kd_ablation_experiment  # noqa: E402
from src.student.offline_dino_kd import OfflineKDTrainConfig  # noqa: E402


def main() -> None:
    paths = ProjectPaths(ROOT)
    spec = KDAblationSpec(
        slug="hybrid",
        model_name="Student Distilled (Hybrid Feature + Response KD)",
        train_dir_name="student_distilled_hybrid_feature_kd_yolo11n_v1",
        run_name="shared_hitl_v2_hybrid_feature_kd_full1191_cosine_full60",
        output_dir_name="ablation/shared_split_hitl_v2_hybrid_feature_kd",
        eval_summary_key="hybrid_evaluation",
        report_title="Hybrid Feature + Response KD Evaluation",
        kd_config=OfflineKDTrainConfig(
            epochs=60,
            imgsz=640,
            batch=8,
            patience=0,
            workers=0,
            seed=20261127,
            warmup_epochs=3.0,
            cos_lr=True,
            lrf=0.01,
            lambda_cls=0.5,
            lambda_box=1.5,
            temperature=2.0,
            feature_cache_dir=paths.outputs_dir / "teacher_features_v3_1191",
            feature_kd_weight=0.5,
            feature_fg_weight=4.0,
        ),
        include_fps=False,
        response_label="Student Distilled (Response-Only)",
        teacher_label="Teacher v3 (Grounding DINO-tiny)",
    )
    run_kd_ablation_experiment(spec, ROOT)


if __name__ == "__main__":
    main()
