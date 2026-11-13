# GRID 영상(normal)과 단어 정렬을 화자별로 받아 data/grid/sN/ 에 풀기 (이어받기 가능)
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://spandh.dcs.shef.ac.uk/gridcorpus"
NO_VIDEO = {21}


def urls(base: str, n: int) -> dict[str, str]:
    return {
        "video": f"{base}/s{n}/video/s{n}.mpg_vcd.zip",
        "align": f"{base}/s{n}/align/s{n}.tar",
    }


def download(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {dst.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
    print()
    tmp.replace(dst)


def _safe(base: Path, name: str) -> Path:
    # 압축 파일 안의 경로가 대상 폴더 밖으로 나가지 못하게 막음
    target = (base / name).resolve()
    if base.resolve() not in target.parents and target != base.resolve():
        raise ValueError(f"위험한 경로가 들어 있습니다: {name}")
    return target


def extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():
                _safe(dest, m)
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                _safe(dest, m.name)
                if not (m.isfile() or m.isdir()):
                    raise ValueError(f"링크 등 일반 파일이 아닌 항목: {m.name}")
            if hasattr(tarfile, "data_filter"):
                t.extractall(dest, filter="data")
            else:
                t.extractall(dest)


def count(dest: Path, ext: str) -> int:
    return sum(1 for _ in dest.rglob(f"*{ext}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", default="1-34", help="예: 1-34, 1-5, 1,3,7")
    ap.add_argument("--out", default=str(ROOT / "data/grid"))
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--keep-archives", action="store_true", help="압축 파일을 지우지 않음")
    args = ap.parse_args()

    ids: list[int] = []
    for part in args.speakers.split(","):
        a, _, b = part.partition("-")
        ids += list(range(int(a), int(b or a) + 1))

    out = Path(args.out)
    archives = out / "_archives"
    archives.mkdir(parents=True, exist_ok=True)
    failed = []
    for n in ids:
        dest = out / f"s{n}"
        print(f"s{n}")
        for kind, url in urls(args.base_url.rstrip("/"), n).items():
            if kind == "video" and n in NO_VIDEO:
                print("    영상 없음 (GRID 21번), 건너뜀")
                continue
            ext = ".mpg" if kind == "video" else ".align"
            if count(dest, ext) >= 900:
                print(f"    {kind}: 이미 있음 ({count(dest, ext)}개)")
                continue
            arc = archives / Path(url).name
            try:
                if not arc.exists():
                    download(url, arc)
                extract(arc, dest)
            except (HTTPError, URLError, OSError, ValueError, zipfile.BadZipFile, tarfile.TarError) as e:
                print(f"    [fail] {url}: {e}")
                failed.append(url)
                arc.unlink(missing_ok=True)  # 깨진 파일은 지워서 다음 실행 때 새로 받음
                continue
            print(f"    {kind}: {count(dest, ext)}개")
            if not args.keep_archives:
                arc.unlink()
    if not args.keep_archives and not any(archives.iterdir()):
        shutil.rmtree(archives)

    print(f"\n저장 위치: {out}")
    if failed:
        print(f"실패 {len(failed)}개 (다시 실행하면 이어서 받음):")
        for u in failed:
            print("  " + u)


if __name__ == "__main__":
    main()
