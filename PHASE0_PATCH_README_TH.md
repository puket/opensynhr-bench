# วิธีใช้ Phase 0 Governance Patch

## สิ่งที่ Patch นี้เพิ่ม

- CODEOWNERS
- Pull Request Template
- Research Task, Benchmark Change และ Bug Issue Templates
- Decision Log
- Collaboration Workflow
- Phase 1 Generator MVP Work Plan
- Repository configuration script
- Labels และ Phase 1 Issues
- การพยายามเปิด Branch Protection สำหรับ `main`
- ตัวเลือกเชิญนักศึกษาเป็น Collaborator

## วิธีติดตั้ง

1. แตก ZIP นี้
2. คัดลอกไฟล์และโฟลเดอร์ทั้งหมดไปวางที่รากของ Local Repository `opensynhr-bench`
3. เปิด PowerShell ใน Repository
4. ตรวจสอบไฟล์:

```powershell
git status
```

5. รัน:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\apply_phase0_patch.ps1
```

## เชิญนักศึกษาพร้อมกัน

เมื่อทราบ GitHub username ของนักศึกษา:

```powershell
.\scripts\apply_phase0_patch.ps1 -StudentGitHub "STUDENT_GITHUB_USERNAME"
```

หาก Patch ถูก Commit/Push ไปแล้วและต้องการเชิญนักศึกษาภายหลัง:

```powershell
.\scripts\configure_private_repo.ps1 -StudentGitHub "STUDENT_GITHUB_USERNAME" -SkipIssues
```

## Branch Protection

สคริปต์จะพยายามกำหนดให้การเปลี่ยน `main` ผ่าน Pull Request, ใช้ CODEOWNER review 1 คน, ห้าม Force Push และห้ามลบ Branch

Private Repository ภายใต้บัญชีส่วนบุคคลอาจต้องใช้ GitHub Pro จึงจะเปิด Branch Protection ได้ หากคำสั่งไม่สำเร็จ สคริปต์จะไม่หยุดงานส่วนอื่น และให้ตั้งผ่าน:

`Settings > Rules > Rulesets`

ระหว่างที่ยังไม่เปิด Protection ให้ใช้ PR workflow โดยข้อตกลงของทีมและไม่ Push เข้า `main` โดยตรง
