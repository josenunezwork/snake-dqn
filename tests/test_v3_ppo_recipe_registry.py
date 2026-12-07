"""Checks driven by the recipe registries in `research/v3_ppo/config.py`.

Both tests read the registries instead of repeating them, so a new recipe field or a
new must-be-positive field is covered without editing this file.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import pytest

from research.v3_ppo.config import (
    RECIPE_OVERRIDE_KEYS,
    V3_PPO_POSITIVE_FLOAT_FIELDS,
    V3PPOConfig,
    parse_recipe_overrides,
)

README = Path(__file__).resolve().parents[1] / "research" / "v3_ppo" / "README.md"
BAD_POSITIVE_VALUES: tuple[Any, ...] = (
    0,
    0.0,
    -0.0,
    -1,
    -1e-9,
    math.nan,
    math.inf,
    -math.inf,
    None,
    True,
    "1",
)
RECIPE_POSITIVE_FIELDS = [
    name for name in RECIPE_OVERRIDE_KEYS if name in V3_PPO_POSITIVE_FLOAT_FIELDS
]


def test_positive_registry_names_real_float_fields_with_positive_defaults() -> None:
    assert V3_PPO_POSITIVE_FLOAT_FIELDS, "registry is empty"
    assert len(set(V3_PPO_POSITIVE_FLOAT_FIELDS)) == len(V3_PPO_POSITIVE_FLOAT_FIELDS)
    defaults = {f.name: f.default for f in dataclasses.fields(V3PPOConfig)}
    for name in V3_PPO_POSITIVE_FLOAT_FIELDS:
        assert isinstance(defaults[name], float) and defaults[name] > 0.0, name
    # The recipe allow-list has at least one of them, so the override path is exercised.
    assert RECIPE_POSITIVE_FIELDS


@pytest.mark.parametrize("field_name", V3_PPO_POSITIVE_FLOAT_FIELDS)
@pytest.mark.parametrize("bad", BAD_POSITIVE_VALUES, ids=repr)
def test_positive_float_field_refuses_bad_value(field_name: str, bad: Any) -> None:
    with pytest.raises(ValueError, match=rf"^{field_name} must be "):
        V3PPOConfig(**{field_name: bad})


@pytest.mark.parametrize("field_name", V3_PPO_POSITIVE_FLOAT_FIELDS)
@pytest.mark.parametrize("good", (1e-12, 0.25, 1, 1.0))
def test_positive_float_field_accepts_positive_value(field_name: str, good: Any) -> None:
    assert getattr(V3PPOConfig(**{field_name: good}), field_name) == good


@pytest.mark.parametrize("field_name", RECIPE_POSITIVE_FIELDS)
@pytest.mark.parametrize("bad", (0, 0.0, -1, None, True, "1"), ids=repr)
def test_recipe_override_of_positive_field_refuses_bad_value(field_name: str, bad: Any) -> None:
    """The `--recipe-json` path: parsed overrides reach the same check."""
    parsed = parse_recipe_overrides(json.dumps({field_name: bad}))
    assert parsed == {field_name: bad}
    with pytest.raises(ValueError, match=rf"^{field_name} must be "):
        dataclasses.replace(V3PPOConfig(), **parsed)


def readme_recipe_problems(text: str, keys: Sequence[str]) -> list[str]:
    """Problems with the README's statements about the recipe allow-list (empty = none)."""
    problems: list[str] = []
    counts = re.findall(r"`(\d+)`(?:-field allow-list| allow-listed recipe fields)", text)
    if not counts:
        problems.append("no stated recipe-field count found; update this check's pattern")
    for stated in counts:
        if int(stated) != len(keys):
            problems.append(f"README says {stated} recipe fields, the registry has {len(keys)}")
    listing = re.search(r"\(`RECIPE_OVERRIDE_KEYS`: ([^)]*)\)", text)
    if listing is None:
        problems.append("no '(`RECIPE_OVERRIDE_KEYS`: ...)' field list found")
        return problems
    named = re.findall(r"`([a-z_0-9]+)`", listing.group(1))
    if named != list(keys):
        missing = [key for key in keys if key not in named]
        extra = [key for key in named if key not in keys]
        problems.append(
            f"README field list differs from the registry: missing {missing}, extra {extra}"
            if missing or extra
            else "README field list is not in registry order"
        )
    return problems


def test_readme_recipe_count_and_field_list_match_the_registry() -> None:
    text = README.read_text(encoding="utf-8")
    assert readme_recipe_problems(text, RECIPE_OVERRIDE_KEYS) == []
    # The check must notice a field added to the registry but not to the README.
    grown = (*RECIPE_OVERRIDE_KEYS, "some_new_field")
    problems = readme_recipe_problems(text, grown)
    assert any("recipe fields, the registry has" in problem for problem in problems)
    assert any("missing ['some_new_field']" in problem for problem in problems)
    assert readme_recipe_problems("nothing here", RECIPE_OVERRIDE_KEYS)
