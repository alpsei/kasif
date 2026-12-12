"""Tree-sitter AST tabanlı kod parçalayıcı (fonksiyon, sınıf, metot sınırları)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kasif.chunkers.belge import TextChunk
from kasif.chunkers.pdf_docx import OptionalDependencyError

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".cs": "csharp",
}

CODE_EXTENSIONS: frozenset[str] = frozenset(EXTENSION_TO_LANGUAGE.keys())

_CONTAINER_TYPES: frozenset[str] = frozenset(
    {
        "namespace_definition",
        "namespace_declaration",
        "file_scoped_namespace_declaration",
        "declaration_list",
    }
)

_CLASS_TYPES: frozenset[str] = frozenset(
    {
        "class_definition",
        "class_declaration",
        "class_specifier",
        "struct_specifier",
        "struct_declaration",
        "interface_declaration",
        "record_declaration",
    }
)

_FUNCTION_TYPES: frozenset[str] = frozenset(
    {
        "function_definition",
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "method_declaration",
        "constructor_declaration",
    }
)

_WRAPPER_TYPES: frozenset[str] = frozenset(
    {
        "decorated_definition",
        "export_statement",
    }
)

_BODY_CONTAINER_TYPES: frozenset[str] = frozenset(
    {
        "block",
        "class_body",
        "field_declaration_list",
        "declaration_list",
        "interface_body",
        "object_type",
    }
)

_LANGUAGE_CACHE: dict[str, Any] = {}


@dataclass(frozen=True)
class _CodeSpan:
    start_line: int  # 1-tabanlı dahil
    end_line: int  # 1-tabanlı dahil
    symbol: str | None
    signature: str


def _load_language(language: str) -> Any:
    if language in _LANGUAGE_CACHE:
        return _LANGUAGE_CACHE[language]

    try:
        import tree_sitter
    except ImportError as exc:
        raise OptionalDependencyError(
            "Kod parçalama desteği için [kod] bağımlılıklarını kurun: "
            "`pip install kasif[kod]` (tree-sitter eksik)."
        ) from exc

    module_map: dict[str, tuple[str, str]] = {
        "python": ("tree_sitter_python", "language"),
        "javascript": ("tree_sitter_javascript", "language"),
        "typescript": ("tree_sitter_typescript", "language_typescript"),
        "tsx": ("tree_sitter_typescript", "language_tsx"),
        "c": ("tree_sitter_c", "language"),
        "cpp": ("tree_sitter_cpp", "language"),
        "csharp": ("tree_sitter_c_sharp", "language"),
    }
    if language not in module_map:
        raise ValueError(f"Desteklenmeyen kod dili: {language!r}")

    mod_name, attr_name = module_map[language]
    try:
        mod = __import__(mod_name, fromlist=[attr_name])
        lang_ptr = getattr(mod, attr_name)()
        ts_lang = tree_sitter.Language(lang_ptr)
    except ImportError as exc:
        raise OptionalDependencyError(
            "Kod parçalama desteği için [kod] bağımlılıklarını kurun: "
            f"`pip install kasif[kod]` ({mod_name} eksik)."
        ) from exc

    _LANGUAGE_CACHE[language] = ts_lang
    return ts_lang


def _make_parser(language: str) -> Any:
    ts_lang = _load_language(language)
    import tree_sitter

    return tree_sitter.Parser(ts_lang)


def _node_text(node: Any, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode(
        "utf-8", errors="replace"
    )


def _extract_c_declarator_name(node: Any, source_bytes: bytes) -> str | None:
    if node is None:
        return None
    if node.type in (
        "identifier",
        "field_identifier",
        "qualified_identifier",
        "destructor_name",
        "operator_name",
    ):
        return _node_text(node, source_bytes).strip()

    inner = node.child_by_field_name("declarator")
    if inner is not None:
        return _extract_c_declarator_name(inner, source_bytes)

    for child in node.children:
        found = _extract_c_declarator_name(child, source_bytes)
        if found:
            return found
    return None


def _extract_symbol_name(node: Any, source_bytes: bytes) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(name_node, source_bytes).strip()

    declarator = node.child_by_field_name("declarator")
    if declarator is not None:
        return _extract_c_declarator_name(declarator, source_bytes)

    if node.type in ("lexical_declaration", "variable_declaration"):
        for child in node.children:
            if child.type == "variable_declarator":
                var_name = child.child_by_field_name("name")
                if var_name is not None:
                    return _node_text(var_name, source_bytes).strip()

    return None


def _has_function_initializer(node: Any) -> bool:
    for child in node.children:
        if child.type == "variable_declarator":
            value = child.child_by_field_name("value")
            if value is not None and value.type in (
                "arrow_function",
                "function_expression",
                "generator_function",
            ):
                return True
    return False


def _unwrap_node(node: Any) -> Any:
    if node.type in _WRAPPER_TYPES:
        for child in node.children:
            if child.type in _FUNCTION_TYPES or child.type in _CLASS_TYPES:
                return child
            if child.type in ("lexical_declaration", "variable_declaration"):
                if _has_function_initializer(child):
                    return child
    return node


def _first_signature_line(lines: list[str], start_line: int, end_line: int) -> str:
    for idx in range(start_line - 1, min(end_line, len(lines))):
        stripped = lines[idx].strip()
        if stripped and not stripped.startswith(("@", "#", "//", "/*")):
            return stripped
    return lines[start_line - 1].strip() if start_line - 1 < len(lines) else ""


def _span_size(lines: list[str], start_line: int, end_line: int) -> tuple[int, int]:
    slice_lines = lines[start_line - 1 : end_line]
    line_count = len(slice_lines)
    word_count = sum(len(line.split()) for line in slice_lines)
    return line_count, word_count


def _collect_class_members(
    class_node: Any,
    class_name: str | None,
    source_bytes: bytes,
    lines: list[str],
) -> list[_CodeSpan]:
    members: list[_CodeSpan] = []

    def visit_body(body_node: Any) -> None:
        for child in body_node.children:
            target = _unwrap_node(child)
            if target.type in _FUNCTION_TYPES or (
                target.type in ("lexical_declaration", "variable_declaration")
                and _has_function_initializer(target)
            ):
                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                member_name = _extract_symbol_name(target, source_bytes)
                full_name = (
                    f"{class_name}.{member_name}"
                    if class_name and member_name
                    else (member_name or class_name)
                )
                sig = _first_signature_line(lines, start_line, end_line)
                members.append(_CodeSpan(start_line, end_line, full_name, sig))
            elif target.type in _CLASS_TYPES:
                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                nested_name = _extract_symbol_name(target, source_bytes)
                full_name = (
                    f"{class_name}.{nested_name}"
                    if class_name and nested_name
                    else (nested_name or class_name)
                )
                sig = _first_signature_line(lines, start_line, end_line)
                members.append(_CodeSpan(start_line, end_line, full_name, sig))

    for child in class_node.children:
        if child.type in _BODY_CONTAINER_TYPES:
            visit_body(child)
    return members


def _collect_spans(
    node: Any,
    source_bytes: bytes,
    lines: list[str],
    *,
    max_lines: int,
    max_words: int,
) -> list[_CodeSpan]:
    spans: list[_CodeSpan] = []

    for child in node.children:
        if child.type in _CONTAINER_TYPES:
            spans.extend(
                _collect_spans(
                    child,
                    source_bytes,
                    lines,
                    max_lines=max_lines,
                    max_words=max_words,
                )
            )
            continue

        target = _unwrap_node(child)
        start_line = child.start_point[0] + 1
        end_line = child.end_point[0] + 1

        if target.type in _FUNCTION_TYPES:
            name = _extract_symbol_name(target, source_bytes)
            sig = _first_signature_line(lines, start_line, end_line)
            spans.append(_CodeSpan(start_line, end_line, name, sig))
            continue

        if target.type in ("lexical_declaration", "variable_declaration"):
            if _has_function_initializer(target):
                name = _extract_symbol_name(target, source_bytes)
                sig = _first_signature_line(lines, start_line, end_line)
                spans.append(_CodeSpan(start_line, end_line, name, sig))
            continue

        if target.type in _CLASS_TYPES:
            has_body = any(c.type in _BODY_CONTAINER_TYPES for c in target.children)
            if not has_body:
                continue
            class_name = _extract_symbol_name(target, source_bytes)
            line_count, word_count = _span_size(lines, start_line, end_line)
            if line_count > max_lines or word_count > max_words:
                members = _collect_class_members(
                    target, class_name, source_bytes, lines
                )
                if members:
                    first_member_start = members[0].start_line
                    if first_member_start > start_line:
                        header_end = first_member_start - 1
                        header_text = "\n".join(lines[start_line - 1 : header_end])
                        if header_text.strip():
                            sig = _first_signature_line(lines, start_line, header_end)
                            spans.append(
                                _CodeSpan(start_line, header_end, class_name, sig)
                            )
                    spans.extend(members)
                    continue
            sig = _first_signature_line(lines, start_line, end_line)
            spans.append(_CodeSpan(start_line, end_line, class_name, sig))
            continue

        # C# / C++ namespace içi veya benzeri bloklar
        if any(c.type in _CONTAINER_TYPES for c in child.children):
            spans.extend(
                _collect_spans(
                    child,
                    source_bytes,
                    lines,
                    max_lines=max_lines,
                    max_words=max_words,
                )
            )

    return spans


def _format_header(
    display_path: str, symbol: str | None, signature: str, *, include_sig: bool
) -> str:
    parts = [f"Dosya: {display_path}"]
    if symbol:
        parts.append(f"Sembol: {symbol}")
    if include_sig and signature:
        parts.append(f"İmza: {signature}")
    return "# " + " | ".join(parts)


def _split_span_to_chunks(
    span: _CodeSpan,
    lines: list[str],
    display_path: str,
    *,
    max_lines: int,
    max_words: int,
    overlap_lines: int,
) -> list[TextChunk]:
    line_count, word_count = _span_size(lines, span.start_line, span.end_line)
    if line_count <= max_lines and word_count <= max_words:
        code = "\n".join(lines[span.start_line - 1 : span.end_line])
        header = _format_header(
            display_path, span.symbol, span.signature, include_sig=False
        )
        return [
            TextChunk(
                start_line=span.start_line,
                end_line=span.end_line,
                text=f"{header}\n{code}",
            )
        ]

    chunks: list[TextChunk] = []
    cur = span.start_line
    while cur <= span.end_line:
        end = cur
        words = 0
        while end <= span.end_line and (end - cur + 1) <= max_lines:
            lw = len(lines[end - 1].split())
            if end > cur and words + lw > max_words:
                break
            words += lw
            end += 1
        chunk_end = max(cur, end - 1)
        code = "\n".join(lines[cur - 1 : chunk_end])
        if code.strip():
            header = _format_header(
                display_path,
                span.symbol,
                span.signature,
                include_sig=(cur > span.start_line),
            )
            chunks.append(
                TextChunk(
                    start_line=cur,
                    end_line=chunk_end,
                    text=f"{header}\n{code}",
                )
            )
        if chunk_end >= span.end_line:
            break
        next_cur = chunk_end - overlap_lines + 1
        cur = next_cur if next_cur > cur else chunk_end + 1

    return chunks


def _uncovered_spans(total_lines: int, covered: list[_CodeSpan], lines: list[str]) -> list[_CodeSpan]:
    marked = [False] * (total_lines + 1)
    for span in covered:
        for ln in range(span.start_line, min(span.end_line, total_lines) + 1):
            marked[ln] = True

    extra: list[_CodeSpan] = []
    start: int | None = None
    for ln in range(1, total_lines + 1):
        if not marked[ln] and lines[ln - 1].strip():
            if start is None:
                start = ln
        elif marked[ln] and start is not None:
            end = ln - 1
            while end >= start and not lines[end - 1].strip():
                end -= 1
            if end >= start:
                sig = _first_signature_line(lines, start, end)
                extra.append(_CodeSpan(start, end, None, sig))
            start = None

    if start is not None:
        end = total_lines
        while end >= start and not lines[end - 1].strip():
            end -= 1
        if end >= start:
            sig = _first_signature_line(lines, start, end)
            extra.append(_CodeSpan(start, end, None, sig))

    return extra


def chunk_code_text(
    text: str,
    *,
    language: str,
    display_path: str = "<kod>",
    max_lines: int = 80,
    max_words: int = 400,
    overlap_lines: int = 5,
) -> list[TextChunk]:
    """Kod metnini tree-sitter AST üzerinden fonksiyon/sınıf sınırlarından parçalar."""
    if max_lines <= 0 or max_words <= 0:
        raise ValueError("max_lines ve max_words pozitif tam sayılar olmalıdır.")
    if overlap_lines < 0 or overlap_lines >= max_lines:
        raise ValueError("overlap_lines 0 ile max_lines arasında olmalıdır.")

    if not text.strip():
        return []

    lines = text.splitlines()
    source_bytes = text.encode("utf-8")
    parser = _make_parser(language)
    tree = parser.parse(source_bytes)

    spans = _collect_spans(
        tree.root_node,
        source_bytes,
        lines,
        max_lines=max_lines,
        max_words=max_words,
    )
    extra = _uncovered_spans(len(lines), spans, lines)
    all_spans = sorted([*spans, *extra], key=lambda s: (s.start_line, s.end_line))

    chunks: list[TextChunk] = []
    for span in all_spans:
        chunks.extend(
            _split_span_to_chunks(
                span,
                lines,
                display_path,
                max_lines=max_lines,
                max_words=max_words,
                overlap_lines=overlap_lines,
            )
        )
    return chunks


def chunk_code(
    path: str | Path,
    *,
    max_lines: int = 80,
    max_words: int = 400,
    overlap_lines: int = 5,
    display_path: str | None = None,
) -> list[TextChunk]:
    """Kod dosyasını uzantısına uygun tree-sitter diliyle parçalar."""
    file_path = Path(path)
    language = EXTENSION_TO_LANGUAGE.get(file_path.suffix.lower())
    if language is None:
        raise ValueError(f"Desteklenmeyen kod dosya uzantısı: {file_path.suffix!r}")

    text = file_path.read_text(encoding="utf-8", errors="replace")
    label = display_path if display_path is not None else file_path.name
    return chunk_code_text(
        text,
        language=language,
        display_path=label,
        max_lines=max_lines,
        max_words=max_words,
        overlap_lines=overlap_lines,
    )
