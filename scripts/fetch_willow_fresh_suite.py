"""
Fetch 3 fresh, untouched Google 105Q Willow d=3 hardware runs (different round
count, Z-basis, and a different physical qubit patch) plus all 5 published
Google decoder predictions via HTTP Range requests from Zenodo
(DOI: 10.5281/zenodo.13273331).
"""
import io
import os
import urllib.request
import zipfile

ZIP_URL = "https://zenodo.org/api/records/13273331/files/google_105Q_surface_code_d3_d5_d7.zip/content"

RUNS = [
    ("google_105Q_surface_code_d3_d5_d7/d3_at_q10_7/X/r10", "data/google_willow_d3_q10_7_X_r10"),
    ("google_105Q_surface_code_d3_d5_d7/d3_at_q10_7/Z/r30", "data/google_willow_d3_q10_7_Z_r30"),
    ("google_105Q_surface_code_d3_d5_d7/d3_at_q6_7/X/r30",  "data/google_willow_d3_q6_7_X_r30"),
]


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=20) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET: self.pos = offset
        elif whence == io.SEEK_CUR: self.pos += offset
        elif whence == io.SEEK_END: self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size: return b""
        end = self.size - 1 if (n is None or n < 0) else min(self.pos + n - 1, self.size - 1)
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req, timeout=45) as r:
                    d = r.read()
                self.pos += len(d)
                return d
            except Exception:
                if attempt == 3:
                    raise


def main():
    with zipfile.ZipFile(HttpRangeFile(ZIP_URL)) as zf:
        names = zf.namelist()
        for run_prefix, out_dir in RUNS:
            os.makedirs(out_dir, exist_ok=True)
            print(f"\nExtracting {run_prefix} -> {out_dir}")
            for fname in ["detection_events.b8", "obs_flips_actual.b8", "circuit_ideal.stim"]:
                out_path = os.path.join(out_dir, fname)
                if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                    print(f"  [cached] {fname}")
                    continue
                full = f"{run_prefix}/{fname}"
                if full in names:
                    with zf.open(full) as src, open(out_path, "wb") as dst:
                        dst.write(src.read())
                    print(f"  {fname}")
            dec_prefix = f"{run_prefix}/decoding_results/"
            for n in names:
                if n.startswith(dec_prefix) and n.endswith("obs_flips_predicted.b8"):
                    tag = n.split("/")[-2]
                    out_path = os.path.join(out_dir, f"google_{tag}.b8")
                    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                        print(f"  [cached] google_{tag}.b8")
                        continue
                    with zf.open(n) as src, open(out_path, "wb") as dst:
                        dst.write(src.read())
                    print(f"  google_{tag}.b8")
    print("\nAll 3 fresh unseen Willow runs extracted!")


if __name__ == "__main__":
    main()
