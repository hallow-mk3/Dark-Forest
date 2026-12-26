"""
Fetch real Google Quantum AI 105-Qubit Willow d=5 and d=7 hardware runs
(plus all published Google decoder predictions) via HTTP Range requests from Zenodo
(DOI: 10.5281/zenodo.13273331).
"""
import io
import os
import urllib.request
import zipfile

ZIP_URL = "https://zenodo.org/api/records/13273331/files/google_105Q_surface_code_d3_d5_d7.zip/content"


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=25) as r:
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


def pick_run(names, prefix_contains, basis="X", preferred_rounds=("r30", "r25", "r20", "r15", "r10")):
    candidates = set()
    for n in names:
        if prefix_contains in n and n.endswith("/detection_events.b8"):
            parts = n.split("/")
            # e.g. google_105Q_surface_code_d3_d5_d7/d5_.../X/r30/detection_events.b8
            if len(parts) >= 5 and parts[-3] == basis:
                candidates.add("/".join(parts[:-1]))
    for r in preferred_rounds:
        for c in sorted(candidates):
            if c.endswith(f"/{r}"):
                return c
    return sorted(candidates)[0] if candidates else None


def main():
    with zipfile.ZipFile(HttpRangeFile(ZIP_URL)) as zf:
        names = zf.namelist()
        d5_run = pick_run(names, "/d5", basis="X")
        d7_run = pick_run(names, "/d7", basis="X")
        print(f"Selected d=5 run: {d5_run}")
        print(f"Selected d=7 run: {d7_run}")

        targets = []
        if d5_run:
            targets.append((d5_run, "data/google_willow_d5"))
        if d7_run:
            targets.append((d7_run, "data/google_willow_d7"))

        for run_prefix, out_dir in targets:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "SOURCE.txt"), "w") as f:
                f.write(f"DOI: 10.5281/zenodo.13273331\nPath: {run_prefix}\n")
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
                    print(f"  {fname} ({os.path.getsize(out_path):,} bytes)")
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
    print("\nDone fetching Willow d=5 and d=7 hardware runs!")


if __name__ == "__main__":
    main()
