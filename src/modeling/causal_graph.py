from __future__ import annotations


def mechanism_edges_to_mermaid(edges: list[tuple[str, str]]) -> str:
    lines = ["graph LR"]
    for source, target in edges:
        lines.append(f"  {source} --> {target}")
    return "\n".join(lines)
