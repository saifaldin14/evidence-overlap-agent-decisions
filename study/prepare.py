from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys

from frontier import DATA, ROOT, sha, require, dump, load

NATURAL = "https://raw.githubusercontent.com/google-deepmind/natural-plan/ca76db336072ff8931db43bc1ca8d381038cf073/"
SHOP = "https://raw.githubusercontent.com/QwenLM/Qwen-Agent/31a4d36d123688581a9e9744427272b33ce940e0/"
TOOLS = SHOP + "benchmark/deepplanning/shoppingplanning/"
CATS = (
    "https://huggingface.co/datasets/Qwen/DeepPlanning/resolve/213876cce679f993a476d01042e13d111c0e3648/"
)
SOURCES = {
    "calendar.json": NATURAL + "data/calendar_scheduling.json",
    "evaluate_calendar_scheduling.py": NATURAL + "evaluate_calendar_scheduling.py",
    "natural-notice": NATURAL + "README.md",
    "natural-license": NATURAL + "LICENSE",
    "shopping-license": SHOP + "LICENSE",
    "shopping-notice": TOOLS + "README.md",
    "evaluation_pipeline.py": TOOLS + "evaluation/evaluation_pipeline.py",
    **{
        name: TOOLS + "tools/" + name
        for name in (
            "base_shopping_tool.py",
            "calculate_transport_time_tool.py",
            "shopping_tool_schema.json",
            "add_product_to_cart.py",
            "add_coupon_to_cart.py",
        )
    },
    **{f"shop{i}.gz": CATS + f"database_level{i}.tar.gz" for i in (1, 2, 3)},
}


def obtain(name: str):
    dest = DATA / name
    if not dest.exists():
        if len(sys.argv) > 1 and (Path(sys.argv[1]) / name).is_file():
            shutil.copyfile(Path(sys.argv[1]) / name, dest)
        else:
            temp = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--retry",
                    "2",
                    "--max-time",
                    "90",
                    "-fsSL",
                    SOURCES[name],
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            temp.replace(dest)
    return name, {"sha256": sha(dest), "url": SOURCES[name]}


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        inventory = dict(pool.map(obtain, SOURCES))
    manifest = ROOT / "sources.json"
    if manifest.exists():
        require(load(manifest) == inventory, "Source revision mismatch")
    else:
        dump(manifest, inventory)
    print("Verified", len(inventory), "pinned sources")
