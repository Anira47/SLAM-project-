import os, re

files = [
    "src/loop_closure.py",
    "src/point_cloud.py",
    "src/rrt_star_planner.py",
    "src/visual_odometry.py",
    "src/map_representation.py",
    "src/optimization.py",
    "src/feature_extraction.py",
    "src/astar_planner.py",
    "src/local_planner_dwa.py",
    "src/autonomous_navigator.py",
    "src/mapping.py",
    "src/map_database.py",
    "src/motion_controller.py",
]

conflict_re = re.compile(
    r'<<<<<<< [^\n]*\n(.*?)\n=======\n(.*?)\n>>>>>>> [^\n]*\n?',
    re.DOTALL
)

for fpath in files:
    if not os.path.exists(fpath):
        print(f"SKIP (not found): {fpath}")
        continue
    with open(fpath, "r") as f:
        content = f.read()
    matches = list(conflict_re.finditer(content))
    if not matches:
        print(f"OK (no markers): {fpath}")
        continue
    if all(m.group(1) == m.group(2) for m in matches):
        new_content = conflict_re.sub(lambda m: m.group(1) + "\n", content)
        with open(fpath, "w") as f:
            f.write(new_content)
        print(f"FIXED ({len(matches)} identical block(s)): {fpath}")
    else:
        print(f"MANUAL REVIEW NEEDED ({len(matches)} differing block(s)): {fpath}")
