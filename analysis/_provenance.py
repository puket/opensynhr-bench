"""บันทึก provenance ของการรัน ใช้ร่วมกันทุกสคริปต์ในโฟลเดอร์ analysis

ตอบข้อเสนอแนะ R12 (เอกสาร 2 ธ.ค. 2569 หน้า 10) และรายการหลักฐานข้อ 6 (หน้า 12)
ซึ่งระบุให้บันทึก source commit, configuration hash, generation-manifest hash,
package versions โดยรวม imbalanced-learn, วิธีควบคุม randomness
และผลเปรียบเทียบการรันซ้ำใน environment ที่ระบุ
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                             text=True, timeout=20)
        return out.stdout.strip() or None
    except Exception:
        return None


def provenance(script: str, dataset_dir: Path, *, seed: int,
               extra_files: dict[str, Path] | None = None,
               randomness_note: str = "") -> dict:
    """คืน dict provenance สำหรับเขียนลงไฟล์สรุปของแต่ละสคริปต์"""
    import numpy, pandas, sklearn
    try:
        import imblearn
        imb = imblearn.__version__
    except ImportError:
        imb = None
    try:
        import xgboost
        xgb = xgboost.__version__
    except ImportError:
        xgb = None

    cfg = REPO / "configs" / "evaluation" / "manufacturing_attrition_v1.yaml"
    files = {"evaluation_config": cfg,
             "generation_manifest": dataset_dir / "generation_manifest.json",
             "feature_mart": dataset_dir / "employee_month_features.parquet",
             **(extra_files or {})}

    return {
        "script": script,
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_instance": dataset_dir.name,
        "source_commit": _git("rev-parse", "HEAD"),
        "source_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        # ตรวจเฉพาะไฟล์ต้นทาง เพราะการรันสคริปต์ย่อมเขียนทับไฟล์ผลลัพธ์ใน reports/ เสมอ
        # จึงไม่อาจใช้สถานะของทั้ง working tree เป็นตัวบอกว่าโค้ดที่รันตรงกับ commit หรือไม่
        "source_dirty": bool(_git("status", "--porcelain", "--",
                                  "analysis", "configs", "src", "pyproject.toml")),
        "dirty_check_scope": "analysis/, configs/, src/, pyproject.toml "
                             "(ไม่รวม reports/ ซึ่งเป็นผลลัพธ์ของการรันครั้งนี้เอง)",
        "sha256": {k: _sha256(v) for k, v in files.items()},
        "seed": seed,
        "randomness_control": randomness_note or
        "random_state ของทุก estimator และของ SMOTE ตั้งเป็น seed เดียวกัน",
        "package_versions": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scikit-learn": sklearn.__version__,
            "imbalanced-learn": imb,
            "xgboost": xgb,
        },
        "platform": f"{platform.system()} {platform.release()}",
        "scope_note": "ยืนยันการรันซ้ำเฉพาะบนเครื่องและ environment เดียวกัน "
                      "ยังไม่ได้ทดสอบข้ามเครื่องหรือข้ามเวอร์ชันของไลบรารี",
    }
