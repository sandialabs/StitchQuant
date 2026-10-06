from pathlib import Path
import re

folder_a = Path(r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Bottom\Scene_1\Column Downselect tiles")
folder_b = Path(r"D:\AA7075 RAM2 Polished\SquareDuct_T73\Bottom\Scene_1\Prob Maps Column Downselect")

pattern_a = re.compile(r"tile_(\d+)\.tif$")
pattern_b = re.compile(r"tile_(\d+)_prob\.tif$")

a_nums = set()
b_files = {}

for file in folder_a.iterdir():
    match = pattern_a.match(file.name)
    if match:
        a_nums.add(match.group(1))

for file in folder_b.iterdir():
    match = pattern_b.match(file.name)
    if match:
        b_files[match.group(1)] = file

b_nums = set(b_files.keys())

missing_in_b = sorted(a_nums - b_nums)
extra_in_b = sorted(b_nums - a_nums)

for num in extra_in_b:
    b_files[num].unlink()
    print(f"Deleted: {b_files[num].name}")

print("Tile numbers in Folder A but missing from Folder B:")
print(missing_in_b)