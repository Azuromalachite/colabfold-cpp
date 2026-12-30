#!/usr/bin/env python3
"""Hold featurise/dialects.inc - every AF3-lineage family's conventions - to af3-any-model's model_config.py.

    python featurise/check_dialects.py <colabfold-jax checkout>     # with a python that imports its alphafold3
                                                                    # (3.11+: base_config.py wants dataclass_transform)

dialects.inc is maintained here by hand: most of its rows are port conventions no reference tuple names. But where a
row is the camelCase of one of model_config.py's uppercase family tuples (perAtomHeadsByRank: PER_ATOM_HEADS_BY_RANK),
the reference is the source, and the row must say true for exactly the families the tuple lists. The tuples are read
by IMPORTING model_config.py, never by a regex over it: several are built from other tuples or from expressions.

A family can reach the same behaviour through a branch gated on its own name rather than through the tuple - chai-1
has its own primitives throughout. Those cells are EXCEPTIONS below, each with the reference line that says so; a
disagreement not listed fails. Exits 1 on any failure.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# (row, family): (expected_stated, expected_in_tuple, reference line) where a family reaches the behaviour
# through a model-name branch rather than the tuple
EXCEPTIONS = {
    ("distogramBias", "chai1"): (
        True,
        False,
        "network/distogram_head.py: `if self.global_config.model == 'chai1'` - its own head, with a bias",
    ),
    ("perBlockPairLayerNorm", "chai1"): (
        True,
        False,
        "network/diffusion_transformer.py: `chai = self.global_config.model == 'chai1'` - its own per-block norm",
    ),
    ("preSymmetrisedPde", "boltz2"): (
        True,
        False,
        "model_config.py: 'boltz2 symmetrises first and then splits by chain' - the pair symmetrised before its head",
    ),
}
# the rows this check must find matched, or a renamed row or tuple would make it pass by checking nothing
MIN_MATCHED = 16

_NUMBER_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
_INT_LIST_RE = re.compile(r"^\[\s*(?:-?[0-9]+(?:\s*,\s*-?[0-9]+)*)?\s*\]$")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'", "0": "\0"}


def camel(name):
    words = name.lower().split("_")
    return words[0] + "".join(w.capitalize() for w in words[1:])


def _strip_cpp_comments(text, path):
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c = text[i]
                out.append(c)
                i += 1
                if c == "\\":
                    if i >= n:
                        raise ValueError(f"{path}: unterminated string escape")
                    out.append(text[i])
                    i += 1
                elif c == '"':
                    break
            else:
                raise ValueError(f"{path}: unterminated string literal")
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            if end < 0:
                raise ValueError(f"{path}: unterminated /* comment")
            out.append(" ")
            i = end + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _extract_brace_block(text, pattern, path, label):
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"{path}: no {label}")
    start = match.end() - 1
    depth = 0
    i, n = start, len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            else:
                raise ValueError(f"{path}: unterminated string literal in {label}")
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
        i += 1
    raise ValueError(f"{path}: unclosed brace block in {label}")


def _tokenize_init(block, path, label):
    tokens = []
    i, n = 0, len(block)
    while i < n:
        ch = block[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "{},":
            tokens.append((ch, ch))
            i += 1
            continue
        if ch == '"':
            i += 1
            chars = []
            while i < n:
                c = block[i]
                i += 1
                if c == "\\":
                    if i >= n:
                        raise ValueError(f"{path}: unterminated escape in {label}")
                    esc = block[i]
                    i += 1
                    chars.append(_ESCAPES.get(esc, esc))
                elif c == '"':
                    tokens.append(("str", "".join(chars)))
                    break
                else:
                    chars.append(c)
            else:
                raise ValueError(f"{path}: unterminated string literal in {label}")
            continue
        snippet = block[i:i + 24]
        raise ValueError(f"{path}: malformed token in {label}: {snippet!r}")
    return tokens


def _expect(tokens, pos, kind, path, label):
    if pos >= len(tokens) or tokens[pos][0] != kind:
        got = tokens[pos] if pos < len(tokens) else "EOF"
        raise ValueError(f"{path}: expected {kind!r} in {label}, got {got!r}")
    return tokens[pos][1], pos + 1


def _parse_string_list(tokens, pos, path, label):
    _, pos = _expect(tokens, pos, "{", path, label)
    items = []
    while pos < len(tokens) and tokens[pos][0] != "}":
        val, pos = _expect(tokens, pos, "str", path, label)
        items.append(val)
        if pos < len(tokens) and tokens[pos][0] == ",":
            pos += 1
        elif pos < len(tokens) and tokens[pos][0] != "}":
            raise ValueError(f"{path}: expected ',' or '}}' in {label}, got {tokens[pos]!r}")
    _, pos = _expect(tokens, pos, "}", path, label)
    return items, pos


def _validate_cell(cell, path, context):
    if cell in ("true", "false", "null", ""):
        return
    if cell.startswith("s:") and len(cell) > 2:
        return
    if _NUMBER_RE.match(cell) or _INT_LIST_RE.match(cell):
        return
    raise ValueError(f"{path}: invalid cell value {cell!r} in {context}")


def parse_variants(path):
    with open(path, encoding="utf-8") as handle:
        text = _strip_cpp_comments(handle.read(), path)
    block = _extract_brace_block(
        text,
        r"familyVariants\(\)\s*\{\s*static\s+const\s+std::vector<FamilyVariant>\s+v\s*=\s*\{",
        path,
        "familyVariants()",
    )
    tokens = _tokenize_init(block, path, "familyVariants()")
    _, pos = _expect(tokens, 0, "{", path, "familyVariants()")
    variants = []
    while pos < len(tokens) and tokens[pos][0] != "}":
        _, pos = _expect(tokens, pos, "{", path, "familyVariants() entry")
        name, pos = _expect(tokens, pos, "str", path, "familyVariants() name")
        _, pos = _expect(tokens, pos, ",", path, f"variant {name!r}")
        base, pos = _expect(tokens, pos, "str", path, f"variant {name!r} base")
        _, pos = _expect(tokens, pos, ",", path, f"variant {name!r}")
        _, pos = _expect(tokens, pos, "{", path, f"variant {name!r} overrides")
        overrides = []
        seen_keys = set()
        while pos < len(tokens) and tokens[pos][0] != "}":
            _, pos = _expect(tokens, pos, "{", path, f"variant {name!r} override")
            key, pos = _expect(tokens, pos, "str", path, f"variant {name!r} override key")
            _, pos = _expect(tokens, pos, ",", path, f"variant {name!r} override {key!r}")
            val, pos = _expect(tokens, pos, "str", path, f"variant {name!r} override {key!r} value")
            _, pos = _expect(tokens, pos, "}", path, f"variant {name!r} override {key!r}")
            if not key:
                raise ValueError(f"{path}: empty override key in variant {name!r}")
            if key in seen_keys:
                raise ValueError(f"{path}: duplicate override key {key!r} in variant {name!r}")
            _validate_cell(val, path, f"variant {name!r}.{key}")
            seen_keys.add(key)
            overrides.append((key, val))
            if pos < len(tokens) and tokens[pos][0] == ",":
                pos += 1
            elif pos < len(tokens) and tokens[pos][0] != "}":
                raise ValueError(f"{path}: expected ',' or '}}' in variant {name!r} overrides, got {tokens[pos]!r}")
        _, pos = _expect(tokens, pos, "}", path, f"variant {name!r} overrides")
        _, pos = _expect(tokens, pos, "}", path, f"variant {name!r}")
        if not name or not base:
            raise ValueError(f"{path}: empty variant name or base: ({name!r}, {base!r})")
        variants.append((name, base, overrides))
        if pos < len(tokens) and tokens[pos][0] == ",":
            pos += 1
        elif pos < len(tokens) and tokens[pos][0] != "}":
            raise ValueError(f"{path}: expected ',' or '}}' in familyVariants(), got {tokens[pos]!r}")
    _, pos = _expect(tokens, pos, "}", path, "familyVariants()")
    if pos != len(tokens):
        raise ValueError(f"{path}: trailing tokens in familyVariants(): {tokens[pos]!r}")
    return variants


def apply_variants(families, rows, variants_path):
    families = list(families)
    rows = {k: list(v) for k, v in rows.items()}
    fam_index = {fam: idx for idx, fam in enumerate(families)}
    for name, base, overrides in parse_variants(variants_path):
        if name in fam_index:
            raise ValueError(f"{variants_path}: duplicate family/variant name {name!r}")
        if base not in fam_index:
            raise ValueError(f"{variants_path}: variant {name!r} references unknown base family {base!r}")
        base_idx = fam_index[base]
        override_map = {}
        for key, val in overrides:
            if key not in rows:
                raise ValueError(
                    f"{variants_path}: variant {name!r} overrides unknown key {key!r} absent from dialects.inc"
                )
            override_map[key] = val
        fam_index[name] = len(families)
        families.append(name)
        for key, cells in rows.items():
            cells.append(override_map.get(key, cells[base_idx]))
    return families, rows


def matrix(path, variants_path=None):
    with open(path, encoding="utf-8") as handle:
        text = _strip_cpp_comments(handle.read(), path)
    fam_block = _extract_brace_block(
        text,
        r"dialectFamilies\(\)\s*\{\s*static\s+const\s+std::vector<const char\*>\s+f\s*=\s*\{",
        path,
        "dialectFamilies()",
    )
    fam_tokens = _tokenize_init(fam_block, path, "dialectFamilies()")
    families, pos = _parse_string_list(fam_tokens, 0, path, "dialectFamilies()")
    if pos != len(fam_tokens):
        raise ValueError(f"{path}: trailing tokens in dialectFamilies(): {fam_tokens[pos]!r}")
    if not families:
        raise ValueError(f"{path}: empty dialectFamilies()")
    seen_fams = set()
    for fam in families:
        if not fam:
            raise ValueError(f"{path}: empty family name in dialectFamilies()")
        if fam in seen_fams:
            raise ValueError(f"{path}: duplicate family name {fam!r} in dialectFamilies()")
        seen_fams.add(fam)

    key_block = _extract_brace_block(
        text,
        r"dialectKeys\(\)\s*\{\s*static\s+const\s+std::vector<DialectKey>\s+k\s*=\s*\{",
        path,
        "dialectKeys()",
    )
    key_tokens = _tokenize_init(key_block, path, "dialectKeys()")
    _, pos = _expect(key_tokens, 0, "{", path, "dialectKeys()")
    rows = {}
    while pos < len(key_tokens) and key_tokens[pos][0] != "}":
        _, pos = _expect(key_tokens, pos, "{", path, "dialectKeys() row")
        key, pos = _expect(key_tokens, pos, "str", path, "dialectKeys() row key")
        _, pos = _expect(key_tokens, pos, ",", path, f"row {key!r}")
        cells, pos = _parse_string_list(key_tokens, pos, path, f"row {key!r}")
        _, pos = _expect(key_tokens, pos, "}", path, f"row {key!r}")
        if not key:
            raise ValueError(f"{path}: empty key in dialectKeys()")
        if key in rows:
            raise ValueError(f"{path}: duplicate row key {key!r}")
        if len(cells) != len(families):
            raise ValueError(f"{path}: row {key} has {len(cells)} cells for {len(families)} families")
        for fam, cell in zip(families, cells):
            _validate_cell(cell, path, f"{fam}.{key}")
        rows[key] = cells
        if pos < len(key_tokens) and key_tokens[pos][0] == ",":
            pos += 1
        elif pos < len(key_tokens) and key_tokens[pos][0] != "}":
            raise ValueError(f"{path}: expected ',' or '}}' in dialectKeys(), got {key_tokens[pos]!r}")
    _, pos = _expect(key_tokens, pos, "}", path, "dialectKeys()")
    if pos != len(key_tokens):
        raise ValueError(f"{path}: trailing tokens in dialectKeys(): {key_tokens[pos]!r}")
    if variants_path is not None:
        return apply_variants(families, rows, variants_path)
    return families, rows


def check_dialects(
    families, rows, tuples, exceptions=EXCEPTIONS, min_matched=MIN_MATCHED, checked_families=None
):
    checked = set(families) if checked_families is None else set(checked_families)
    matched, failures, used, wrong_dir = 0, [], set(), set()
    for name, members in sorted(tuples.items()):
        key = camel(name)
        if key not in rows:
            continue
        matched += 1
        for family, cell in zip(families, rows[key]):
            if family not in checked:
                continue
            if cell == "true":
                stated = True
            elif cell in ("false", "null", ""):
                stated = False
            else:
                failures.append(f"{key} ({name}): {family} has non-boolean cell {cell!r}")
                continue
            in_members = family in members
            if stated == in_members:
                continue
            exc = exceptions.get((key, family))
            if exc is not None:
                exp_stated, exp_in_members, _reason = exc
                if (stated, in_members) == (exp_stated, exp_in_members):
                    used.add((key, family))
                    continue
                wrong_dir.add((key, family))
                failures.append(
                    f"{key} ({name}): {family} disagrees in opposite direction from exception "
                    f"(got stated={stated}, in_tuple={in_members}; "
                    f"exception expects stated={exp_stated}, in_tuple={exp_in_members})"
                )
                continue
            failures.append(f"{key} ({name}): {family} is {cell or 'unset'} here, "
                            f"{'in' if in_members else 'not in'} the tuple")
    for stale in sorted(set(exceptions) - used - wrong_dir):
        failures.append(f"exception {stale} no longer needed: the row and the tuple agree - delete it")
    if matched < min_matched:
        failures.append(f"only {matched} rows matched a model_config.py tuple (expected at least {min_matched})")
    return matched, used, failures


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        sys.exit(__doc__)
    sys.path.insert(0, os.path.join(args[0], "src"))
    from alphafold3.model import model_config
    dialects_path = os.path.join(HERE, "dialects.inc")
    variants_path = os.path.join(HERE, "variants.h")
    try:
        base_families, base_rows = matrix(dialects_path)
        families, rows = apply_variants(base_families, base_rows, variants_path)
    except ValueError as err:
        sys.exit(str(err))
    tuples = {k: v for k, v in vars(model_config).items()
              if k.isupper() and isinstance(v, tuple) and v and all(isinstance(x, str) for x in v)}
    ref_models = {m for members in tuples.values() for m in members}
    raw_models = getattr(model_config, "MODELS", None)
    if isinstance(raw_models, (tuple, list, set, frozenset)):
        ref_models.update(x for x in raw_models if isinstance(x, str))
    base_set = set(base_families)
    checked_families = [fam for fam in families if fam in base_set or fam in ref_models]
    skipped_variants = len(families) - len(checked_families)
    matched, used, failures = check_dialects(families, rows, tuples, checked_families=checked_families)
    for f in failures:
        print("FAIL", f)
    note = f" ({skipped_variants} C++-only variants skipped)" if skipped_variants else ""
    print(f"{matched} rows held to model_config.py over {len(checked_families)} families{note}, "
          f"{len(used)} named exceptions, {len(failures)} failures")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
