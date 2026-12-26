"""
Fetch a single real d=3 rotated surface code experiment from Google Quantum AI's
105-qubit Willow Zenodo archive (DOI: 10.5281/zenodo.13273331) using HTTP Range
requests — downloads only ~200 KB instead of the full 5.7 GB zip.
"""
import io
import os
import urllib.request
import zipfile

ZIP_URL = "https://zenodo.org/api/records/13273331/files/google_105Q_surface_code_d3_d5_d7.zip/content"
OUT_DIR = os.path.join("data", "google_willow_d3")


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            end = self.size - 1
        else:
            end = min(self.pos + n - 1, self.size - 1)
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end}"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Opening remote ZIP via HTTP Range: {ZIP_URL}")
    rf = HttpRangeFile(ZIP_URL)
    print(f"Remote archive size: {rf.size / 1e9:.2f} GB")

    with zipfile.ZipFile(rf) as zf:
        names = zf.namelist()
        print(f"Total entries in archive: {len(names)}")
        # Find a d=3, r=03 (or smallest r) surface code run
        d3_dirs = sorted(
            set(
                os.path.dirname(n)
                for n in names
                if "d3" in n and ("r03" in n or "r3" in n) and os.path.dirname(n)
            )
        )
        if not d3_dirs:
            d3_dirs = sorted(
                set(os.path.dirname(n) for n in names if "d3" in n and os.path.dirname(n))
            )
        if not d3_dirs:
            print("Sample archive entries:", names[:20])
            return
        print("Matching d=3 runs (first 8):", d3_dirs[:8])
        target_dir = d3_dirs[0]
        print(f"Selected real Willow hardware run: {target_dir}")

        want_files = [
            "detection_events.b8",
            "obs_flips_actual.b8",
            "obs_flips_predicted_by_pymatching.b8",
            "circuit_detector_error_model.dem",
            "circuit_ideal.stim",
            "pij_from_even_for_odd.dem",
        ]
        for n in names:
            if os.path.dirname(n) == target_dir:
                base = os.path.basename(n)
                if base in want_files or base.endswith(".dem") or base.endswith(".b8"):
                    info = zf.getinfo(n)
                    if info.file_size > 2_000_000:
                        continue
                    out_path = os.path.join(OUT_DIR, base)
                    print(f"  Extracting {base} ({info.file_size} bytes) -> {out_path}")
                    with zf.open(n) as src, open(out_path, "wb") as dst:
                        dst.write(src.read())

        with open(os.path.join(OUT_DIR, "SOURCE.txt"), "w") as f:
            f.write(f"DOI: 10.5281/zenodo.13273331\nArchive: google_105Q_surface_code_d3_d5_d7.zip\nRun: {target_dir}\n")
    print("Done!")


if __name__ == "__main__":
    main()
