"""Convert a large local .pkl embedding database into a compact Cloud-ready .npz index.

Usage:
    python scripts/export_index.py master_fest_database.pkl databases/culrav_25_index.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from facefind.matcher import load_face_index, save_npz_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress a FaceFind .pkl index into .npz")
    parser.add_argument("input_pkl", help="Path to source .pkl embedding file")
    parser.add_argument("output_npz", help="Path to output compressed .npz file")
    args = parser.parse_args()

    index = load_face_index(args.input_pkl)
    out = save_npz_index(index, args.output_npz, engine=index.engine)
    src_mb = Path(args.input_pkl).stat().st_size / (1024 * 1024)
    dst_mb = out.stat().st_size / (1024 * 1024)
    print(
        f"Exported {len(index):,} faces (engine={index.engine}): "
        f"{src_mb:.2f} MB -> {dst_mb:.2f} MB ({out})"
    )


if __name__ == "__main__":
    main()
