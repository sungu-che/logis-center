"""교차 검증: 매니페스트 ↔ 디스크 실체, 그리고 산출물이 ZIP 고정 수정 이후 것인지."""
import io
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(r"C:\Users\HP\Documents\GitHub\logis-center\SyntheticData\nn\out")
ok = True

for sp in ("diag", "holdout"):
    d = ROOT / sp
    man = [json.loads(l) for l in open(d / "manifest.jsonl", encoding="utf-8")]
    listed = {b["bundle_id"] + "/" + f["doc_id"]: f for b in man for f in b["files"]}

    # 1) 매니페스트가 가리키는 파일이 실제로 있고 해시가 맞는지
    stale, mismatch, gone = [], [], []
    for key, f in listed.items():
        p = d / f["path"]
        if not p.is_file():
            gone.append(f["path"])
            continue
        import hashlib
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != f["sha256"]:
            mismatch.append(f["path"])

    # 2) 매니페스트에 없는 고아 파일(out/ 트리 전체를_walk_)
    managed = {os.path.normpath(str(d / f["path"])) for f in listed.values()}
    top = {"manifest.jsonl", "queries.yaml", "records.yaml", "REPORT.md"}
    orphans = []
    for dp, dn, fs in os.walk(d):
        rel = Path(dp).relative_to(d)
        for fn in fs:
            if rel == Path("."):
                continue  # 최상위 메타 파일은 별도
            full = os.path.normpath(os.path.join(dp, fn))
            if full not in managed:
                orphans.append(os.path.relpath(full, d).replace("\\", "/"))

    print(f"[{sp}] manifest docs={len(listed)}")
    print(f"   missing={len(gone)} sha-mismatch(stale pre-fix bytes)={len(mismatch)} orphans={len(orphans)}")
    if mismatch:
        print("     e.g.", mismatch[:4])
    if orphans:
        print("     e.g.", sorted(orphans)[:6])
    ok &= not gone and not mismatch and not orphans

    # 3) ZIP 고정 확인: docx/xlsx/hwpx 엔트리 시각이 1980-01-01 이어야 수정 이후본
    dates = set()
    for dp, dn, fs in os.walk(d):
        for fn in fs:
            if fn.endswith((".docx", ".xlsx", ".hwpx")):
                try:
                    with zipfile.ZipFile(io.BytesIO(open(os.path.join(dp, fn), "rb").read())) as z:
                        for i in z.infolist():
                            dates.add(i.date_time)
                except Exception as e:
                    print("   zip read fail", fn, e)
                    ok = False
    print(f"   zip entry date_times: {sorted(dates)}")
    ok &= dates == {(1980, 1, 1, 0, 0, 0)}

# 4) input_yamls 번들 격리(LOT-01/02 덮어쓰기 방지) 유지 확인
for sp in ("diag", "holdout"):
    iy = ROOT / sp / "input_yamls"
    subs = [x for x in iy.iterdir() if x.is_dir()]
    n = sum(len(list(p.glob("*.yaml"))) for p in subs)
    print(f"[{sp}] input_yaml bundle dirs={len(subs)} yaml={n}")
    ok &= len(subs) == len([json.loads(l) for l in open(ROOT / sp / "manifest.jsonl", encoding="utf-8")])

# 5) holdout 이 정말 봉인(sealed) 인지: 다른 시드 + 다른 접두어
dd = {json.loads(l)["seed"] for l in open(ROOT / "diag" / "manifest.jsonl", encoding="utf-8")}
hd = {json.loads(l)["seed"] for l in open(ROOT / "holdout" / "manifest.jsonl", encoding="utf-8")}
print("diag seeds:", dd, "holdout seeds:", hd, "disjoint:", dd.isdisjoint(hd))
ok &= dd.isdisjoint(hd)

print("\nINTEGRITY:", "OK" if ok else "PROBLEM")
