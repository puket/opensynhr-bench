"""กระทบยอด manifest ของชุดข้อมูล (checklist ข้อ 1.5 / R12)

คู่มือการเริ่มใช้ OpenSynHR-Bench หัวข้อ 20 (หน้า 12) ระบุ
    Canonical manifest SHA-256: ac139614bf503080c5d10cae9b5f481cea5b1692c1058c4487713ee441534847
ชุดข้อมูลที่งานนี้สร้างเองด้วย generator ได้ manifest SHA-256 b3cd56b3...

สคริปต์นี้ไม่สร้างหรือแก้ไฟล์ใดในชุดข้อมูล คำนวณในหน่วยความจำเท่านั้น
  1. SHA-256 ของไฟล์ manifest จริง และตรวจว่าตรงกับรายงาน verify
  2. รูปแบบท้ายบรรทัดของไฟล์ manifest และไฟล์ config 7 ไฟล์ (CRLF หรือ LF)
  3. config_sha256 ตามโค้ดของ benchmark (src/opensynhr/generator/manifest.py
     ฟังก์ชัน config_bundle_sha256 อ่านไฟล์เป็น byte ดิบ) จากไฟล์ในเครื่อง
     และจากเนื้อหาใน git (LF)
  4. SHA-256 ของ manifest เมื่อสร้างใหม่ในหน่วยความจำ 4 แบบ
     (config CRLF/LF x ไฟล์ manifest CRLF/LF) เทียบกับค่าในคู่มือ
  5. รุ่นของตัวเขียนที่ฝังอยู่ในไฟล์ parquet (สาเหตุที่สันนิษฐานไว้)

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\22_manifest_reconciliation.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import provenance  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
MANIFEST = DATA / "generation_manifest.json"
VERIFY = DATA / "verification_report.json"
MCFG = REPO / "configs" / "generator" / "generation_manifest_mini.yaml"
OUT = REPO / "reports" / "manifest_reconciliation_2026-12-27"
OUT.mkdir(parents=True, exist_ok=True)

GUIDE_HASH = "ac139614bf503080c5d10cae9b5f481cea5b1692c1058c4487713ee441534847"
GUIDE_REF = "คู่มือการเริ่มใช้ OpenSynHR-Bench สำหรับงานวิจัยของคณินณัฏฐ์ หัวข้อ 20 หน้า 12"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def line_endings(b: bytes) -> str:
    crlf = b.count(b"\r\n")
    lf = b.count(b"\n") - crlf
    return "CRLF" if crlf and not lf else "LF" if lf and not crlf else f"mixed ({crlf} CRLF, {lf} LF)"


def git_bytes(rel: str) -> bytes:
    """เนื้อหาไฟล์ตามที่ git เก็บไว้ (LF) จาก commit ปัจจุบัน"""
    return subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=REPO, capture_output=True,
                          check=True).stdout


def bundle_hash(files, read) -> str:
    """เลียนแบบ config_bundle_sha256 ใน src/opensynhr/generator/manifest.py"""
    entries = {f: sha(read(f)) for f in sorted(files)}
    return sha(json.dumps(entries, ensure_ascii=True, separators=(",", ":"),
                          sort_keys=True).encode("utf-8"))


cfg = yaml.safe_load(MCFG.read_text(encoding="utf-8"))
config_files = list(cfg["config_files"])
manifest_bytes = MANIFEST.read_bytes()
manifest = json.loads(manifest_bytes.decode("utf-8"))
verify = json.loads(VERIFY.read_text(encoding="utf-8"))

actual = sha(manifest_bytes)
assert actual == verify["manifest_sha256"], "SHA-256 ของ manifest ไม่ตรงกับรายงาน verify"

disk_bundle = bundle_hash(config_files, lambda f: (REPO / f).read_bytes())
git_bundle = bundle_hash(config_files, git_bytes)
assert disk_bundle == manifest["config_sha256"], "config_sha256 ที่คำนวณได้ไม่ตรงกับ manifest"

variants = []
for cname, chash in (("config CRLF (ไฟล์ในเครื่อง)", disk_bundle), ("config LF (ตาม git)", git_bundle)):
    m = dict(manifest)
    m["config_sha256"] = chash
    text = json.dumps(m, indent=2, sort_keys=True) + "\n"      # รูปแบบเดียวกับ write_generation_manifest
    for nl in ("LF", "CRLF"):
        b = (text if nl == "LF" else text.replace("\n", "\r\n")).encode("utf-8")
        h = sha(b)
        variants.append({"config": cname, "manifest_line_ending": nl, "manifest_sha256": h,
                         "equals_local_file": h == actual, "equals_guide": h == GUIDE_HASH})

parquet_writers = {}
for name in sorted(manifest["file_sha256"]):
    md = pq.ParquetFile(DATA / name).metadata
    keys = sorted(k.decode() for k in (md.metadata or {}))
    parquet_writers[name] = {"created_by": md.created_by, "metadata_keys": keys}

result = {
    "guide": {"reference": GUIDE_REF, "canonical_manifest_sha256": GUIDE_HASH},
    "local": {
        "manifest_file": str(MANIFEST.relative_to(REPO)).replace("\\", "/"),
        "manifest_sha256": actual, "manifest_bytes": len(manifest_bytes),
        "manifest_line_ending": line_endings(manifest_bytes),
        "verify_report_verified": verify["verified"],
        "matches_guide": actual == GUIDE_HASH,
        "fields_inside_manifest": sorted(manifest),
    },
    "config_files": [{"file": f, "line_ending_on_disk": line_endings((REPO / f).read_bytes()),
                      "line_ending_in_git": line_endings(git_bytes(f))} for f in config_files],
    "config_sha256": {"from_disk": disk_bundle, "from_git_lf": git_bundle,
                      "recorded_in_manifest": manifest["config_sha256"]},
    "manifest_variants": variants,
    "parquet_writers": parquet_writers,
    "conclusion": {
        "local_hash_reproduced": any(v["equals_local_file"] for v in variants),
        "guide_hash_reproduced": any(v["equals_guide"] for v in variants),
        "cause_confirmed": "config 7 ไฟล์และไฟล์ manifest ในเครื่องเป็น CRLF เพราะ git บน Windows "
                           "ตั้ง core.autocrlf=true และ repo ไม่มี .gitattributes ส่วน config_sha256 "
                           "อ่านไฟล์เป็น byte ดิบ จึงได้ค่าต่างจากเครื่องที่เก็บไฟล์แบบ LF",
        "cause_remaining": "เปลี่ยนเป็น LF ทั้งหมดแล้วยังไม่ได้ค่าในคู่มือ แปลว่าค่าอื่นใน manifest "
                           "ต่างกันด้วย ที่สันนิษฐานคือ hash ของไฟล์ parquet ซึ่งฝังรุ่นของตัวเขียนไว้ "
                           "ยืนยันได้เมื่อได้ไฟล์ generation_manifest.json ของชุด canonical มาเทียบรายไฟล์",
    },
    "test_touched": False,
    "provenance": provenance("analysis/22_manifest_reconciliation.py", DATA, seed=None,
                             extra_files={"manifest_config": MCFG},
                             randomness_note="ไม่มีการสุ่ม"),
}
(OUT / "manifest_reconciliation.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

print(f"manifest ในเครื่อง  {actual}  ({result['local']['manifest_line_ending']}, "
      f"{len(manifest_bytes):,} ไบต์)")
print(f"ค่าในคู่มือ        {GUIDE_HASH}")
print(f"config_sha256  ในเครื่อง {disk_bundle[:16]}…  ตาม git (LF) {git_bundle[:16]}…")
for v in variants:
    flag = "= ไฟล์ในเครื่อง" if v["equals_local_file"] else ("= คู่มือ" if v["equals_guide"] else "")
    print(f"   {v['config']:<26} manifest {v['manifest_line_ending']:<4} -> "
          f"{v['manifest_sha256'][:16]}…  {flag}")
print(f"ตัวเขียน parquet: {sorted({w['created_by'] for w in parquet_writers.values()})}")
print("บันทึก -> reports/manifest_reconciliation_2026-12-27/manifest_reconciliation.json")
