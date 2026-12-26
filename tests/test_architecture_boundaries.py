"""AST architecture-boundary tests enforcing the layered DAG and encapsulation rules."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = PROJECT_ROOT / "src" / "rbe_501_so101"

FORBIDDEN_CORE_THIRD_PARTY: frozenset[str] = frozenset(
    {"mujoco", "cv2", "torch", "stable_baselines3", "lerobot", "gymnasium", "scipy", "ultralytics", "google", "PIL"}
)

# Transitional `config` module at root re-exports domain configs for legacy callers.
ALLOWED_LAYER_IMPORTS: dict[str, frozenset[str]] = {
    "core": frozenset(),
    "kinematics": frozenset({"core", "config"}),
    "calibration": frozenset({"core", "kinematics", "config"}),
    "safety": frozenset({"core", "kinematics", "config"}),
    "perception": frozenset({"core", "config"}),
    "agents": frozenset({"core", "config"}),
    "cloud": frozenset({"core", "config"}),
    "planning": frozenset({"core", "kinematics", "config"}),
    "control": frozenset({"core", "kinematics", "config"}),
    "backends": frozenset({"core", "kinematics", "config"}),
    "envs": frozenset({"core", "kinematics", "calibration", "safety", "planning", "control", "backends", "config"}),
    "hardware": frozenset({"core", "kinematics", "calibration", "safety", "planning", "perception", "control", "envs", "config", "stats"}),
    "tasks": frozenset({"core", "kinematics", "safety", "planning", "control", "backends", "envs", "config"}),
    "rl": frozenset({"core", "kinematics", "envs", "config", "stats"}),
    "app": frozenset(
        {
            "core",
            "kinematics",
            "calibration",
            "safety",
            "perception",
            "agents",
            "cloud",
            "planning",
            "control",
            "backends",
            "envs",
            "hardware",
            "tasks",
            "rl",
            "config",
        }
    ),
}


def _iter_active_py_files() -> list[Path]:
    """Return all Python source files under active `src/rbe_501_so101` (excluding `legacy/`)."""
    files: list[Path] = []
    for path in sorted(SRC_PKG.rglob("*.py")):
        rel = path.relative_to(SRC_PKG)
        if rel.parts[0] == "legacy":
            continue
        files.append(path)
    return files


def _top_level_imports(path: Path) -> tuple[set[str], set[str]]:
    """Return `(internal_subpackages, external_roots)` imported by `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    internal: set[str] = set()
    external: set[str] = set()
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        for mod in names:
            if mod.startswith("rbe_501_so101."):
                internal.add(mod.split(".")[1])
            elif mod != "rbe_501_so101":
                external.add(mod.split(".")[0])
    return internal, external


def test_core_layer_is_pure_python_and_numpy_only() -> None:
    """Layer 0 (`core/`) must exist and never import internal siblings or heavy frameworks."""
    core_dir = SRC_PKG / "core"
    assert core_dir.is_dir(), "Layer 0 package `core/` must exist"
    py_files = sorted(core_dir.rglob("*.py"))
    assert py_files, "`core/` must contain domain modules"

    violations: list[str] = []
    for path in py_files:
        internal, external = _top_level_imports(path)
        bad_internal = internal - {"core"}
        bad_external = external & FORBIDDEN_CORE_THIRD_PARTY
        rel = path.relative_to(PROJECT_ROOT)
        if bad_internal:
            violations.append(f"{rel} imports internal packages: {sorted(bad_internal)}")
        if bad_external:
            violations.append(f"{rel} imports forbidden third-party libs: {sorted(bad_external)}")

    assert not violations, "Layer 0 purity violations:\n" + "\n".join(violations)


def test_layer_import_allowlist_and_zero_layer2_sibling_imports() -> None:
    """Every active subpackage must respect the downward-only layer import allow-list."""
    assert (SRC_PKG / "safety").is_dir(), "Layer 2 package `safety/` must exist"
    assert (SRC_PKG / "app").is_dir(), "Layer 4 package `app/` must exist"

    violations: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(SRC_PKG)
        if len(rel.parts) < 2:
            continue
        pkg = rel.parts[0]
        if pkg not in ALLOWED_LAYER_IMPORTS:
            continue
        allowed = ALLOWED_LAYER_IMPORTS[pkg] | {pkg}
        internal, _ = _top_level_imports(path)
        disallowed = sorted(internal - allowed)
        if disallowed:
            violations.append(f"{path.relative_to(PROJECT_ROOT)}: {pkg} -> {disallowed}")

    assert not violations, "Architecture layer violations:\n" + "\n".join(violations)


def _build_package_graph() -> dict[str, set[str]]:
    """Build adjacency map of cross-subpackage imports across all active modules."""
    graph: dict[str, set[str]] = defaultdict(set)
    for path in _iter_active_py_files():
        rel = path.relative_to(SRC_PKG)
        if len(rel.parts) < 2:
            continue
        src_pkg = rel.parts[0]
        internal, _ = _top_level_imports(path)
        graph[src_pkg].update(dst for dst in internal if dst != src_pkg)
    return graph


def test_zero_circular_package_dependencies() -> None:
    """The active subpackage import graph must be a strict DAG with zero cycles."""
    graph = _build_package_graph()
    cycles: list[list[str]] = []
    visited: set[str] = set()
    stack: list[str] = []
    in_stack: set[str] = set()

    def _dfs(node: str) -> None:
        visited.add(node)
        stack.append(node)
        in_stack.add(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt in in_stack:
                cycles.append([*stack[stack.index(nxt) :], nxt])
            elif nxt not in visited:
                _dfs(nxt)
        stack.pop()
        in_stack.remove(node)

    for pkg in sorted(graph):
        if pkg not in visited:
            _dfs(pkg)

    assert not cycles, "Circular package dependencies detected:\n" + "\n".join(" -> ".join(c) for c in cycles)


def test_no_encapsulation_leaks_in_active_packages() -> None:
    """Active code must not mutate solver/backend private internals or bypass JawIKSolver via super()."""
    forbidden_patterns = (
        ("super(JawIKSolver", "use JawIKSolver.solve_nominal()"),
        ("_planner._solver", "use PhysicalTrajectoryPlanner.tcp_pose()"),
        ("_servo._command", "use backend.sync_to_pose()"),
        ("_arm._queue", "use backend.sync_to_pose()"),
    )
    violations: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(SRC_PKG)
        text = path.read_text(encoding="utf-8")
        if rel.parts[0] != "kinematics" and "._arm_range" in text:
            violations.append(f"{path.relative_to(PROJECT_ROOT)}: accesses private `_arm_range`")
        for needle, hint in forbidden_patterns:
            if needle in text:
                violations.append(f"{path.relative_to(PROJECT_ROOT)}: contains `{needle}` ({hint})")

    assert not violations, "Encapsulation leak violations:\n" + "\n".join(violations)


def test_layer3_skills_tasks_and_rl_protocol_purity() -> None:
    """`tasks/skills/`, `tasks/*/task.py`, `rl/policy_repo.py`, and `rl/train.py` must import only `core/` (and skills)."""
    violations: list[str] = []
    skills_dir = SRC_PKG / "tasks" / "skills"
    assert skills_dir.is_dir(), "`tasks/skills/` must exist"
    for path in sorted(skills_dir.rglob("*.py")):
        internal, _ = _top_level_imports(path)
        bad = sorted(internal - {"core", "tasks"})
        if bad:
            violations.append(f"{path.relative_to(PROJECT_ROOT)} imports forbidden packages: {bad}")

    for task_file in sorted((SRC_PKG / "tasks").glob("*/task.py")):
        internal, _ = _top_level_imports(task_file)
        bad = sorted(internal - {"core", "tasks"})
        if bad:
            violations.append(f"{task_file.relative_to(PROJECT_ROOT)} imports forbidden packages: {bad}")

    for rl_file in (SRC_PKG / "rl" / "policy_repo.py", SRC_PKG / "rl" / "train.py"):
        assert rl_file.is_file(), f"{rl_file} must exist"
        internal, _ = _top_level_imports(rl_file)
        bad = sorted(internal - {"core", "rl"})
        if bad:
            violations.append(f"{rl_file.relative_to(PROJECT_ROOT)} imports forbidden packages: {bad}")

    assert not violations, "Layer 3 protocol purity violations:\n" + "\n".join(violations)
