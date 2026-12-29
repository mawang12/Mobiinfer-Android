#!/usr/bin/env python3
"""
Hexagon HTP Safety & Compiler-Bug Auditor.

Static source and Hexagon ELF disassembly auditor targeting Qualcomm Hexagon
HVX / Clang-21 codegen hazards and HTP kernel safety invariants:

Source checks (--src-dir):
  1. VEXTRACT_UNMASKED       [ERROR] Dynamic-offset Q6_R_vextract_VR(v, expr)
                                     not provably masked to [0, 127].
  2. MULTI_VEXTRACT_SAME_VEC [ERROR] Multiple Q6_R_vextract_VR calls on the
                                     same HVX_Vector variable with dynamic
                                     offset(s) (triggers Clang-21 HexagonVExtract
                                     stack-spill & hoisted-deallocframe bugs).
  3. VGATHER_BOUNDS          [WARN*] Every Q6_V_vgatherm{h,w} / Q6_vgather_*
                                     call audited for explicit 65535/32767/
                                     UINT16_MAX/INT16_MAX/HTP_COPY_TRANSPOSE_BLK_BYTES
                                     region bounds guard (*ERROR on unguarded
                                     Q6_V_vgatherm{h,w} or --strict-vgather).
  4. FUSION_OVERLAP          [WARN*] Every fuse_* / htp_fuse_* /
                                     htp_fusion_try_fuse_* pass checked for
                                     htp_tensors_overlap / overlap validation
                                     (*ERROR with --strict-fusion).

ELF disassembly checks (--elf):
  5. HVX_STACK_OOB_LOAD      [ERROR] HVX vector spilled to stack (vmem) and
                                     subsequently read via indexed scalar load
                                     whose index is not provably bounded < 128
                                     (catches Clang-21 `and(r2, #-0x4)` OOB).
  6. USE_AFTER_DEALLOCFRAME  [ERROR] CFG + frame-depth + SP-alias analysis
                                     detecting memory loads/stores via a saved
                                     stack-frame pointer after `deallocframe`
                                     on a reachable non-returning path (catches
                                     Clang-21 hoisted `deallocframe` hazard on
                                     no-red-zone QuRT).
  7. XQF_FORMAT_MISMATCH     [ERROR] CFG-aware HVX vector format dataflow
                                     detecting QF32/QF16 registers consumed as
                                     IEEE SF/HF (or typed SF/HF double-converted
                                     as QF32/QF16), catching Clang-21
                                     `-enable-xqf-gen=true` + MachinePipeliner
                                     epilogue and branch-PHI miscompilations on
                                     v79/v81/v85.

Usage:
  python3 audit-htp-safety.py --self-test
  python3 audit-htp-safety.py --src-dir ggml/src/ggml-hexagon
  python3 audit-htp-safety.py --elf libggml-htp-v73.so libggml-htp-v85.so
  python3 audit-htp-safety.py --src-dir ggml/src/ggml-hexagon --elf build-htp/
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union


# ---------------------------------------------------------------------------
# Data Types
# ---------------------------------------------------------------------------

@dataclass
class Finding:
    check: str
    severity: str  # "ERROR" or "WARN"
    location: str
    function: str
    message: str
    snippet: str = ""


# ---------------------------------------------------------------------------
# Common C/C++ Parsing Helpers
# ---------------------------------------------------------------------------

_C_COMMENT_OR_STR_RE = re.compile(
    r"//[^\n]*|/\*[\s\S]*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'"
)


def strip_c_comments_preserve_lines(text: str) -> str:
    """Replace comments with spaces/newlines (preserving line numbers) and blank string contents."""
    def _repl(m: re.Match[str]) -> str:
        s = m.group(0)
        if s.startswith("//"):
            return " " * len(s)
        if s.startswith("/*"):
            return "".join("\n" if ch == "\n" else " " for ch in s)
        if s.startswith('"'):
            return '"' + "".join("\n" if ch == "\n" else " " for ch in s[1:-1]) + '"'
        return s

    return _C_COMMENT_OR_STR_RE.sub(_repl, text)


def extract_balanced_parens(text: str, open_idx: int) -> Optional[Tuple[str, int]]:
    """Given text[open_idx] == '(', return (inner, close_idx) or None."""
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != "(":
        return None
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i
    return None


def split_top_level_args(arg_str: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in arg_str:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    return args


def _line_no_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _strip_outer_parens_and_casts(expr: str) -> str:
    cast_re = re.compile(
        r"^\(\s*(?:const\s+|volatile\s+|unsigned\s+|signed\s+)*"
        r"[A-Za-z_][A-Za-z0-9_\s]*\*?\s*\)\s*(?=\S)"
    )
    s = expr.strip()
    while s:
        if s.startswith("(") and s.endswith(")"):
            blk = extract_balanced_parens(s, 0)
            if blk is not None and blk[1] == len(s) - 1:
                s = blk[0].strip()
                continue
        mc = cast_re.match(s)
        if mc:
            s = s[mc.end() :].strip()
            continue
        break
    return s


_CONST_KNOWN_MAP: Dict[str, int] = {
    "VLEN": 128,
    "VLEN_FP32": 32,
    "VLEN_FP16": 64,
    "sizeof(int32_t)": 4,
    "sizeof(uint32_t)": 4,
    "sizeof(float)": 4,
    "sizeof(int16_t)": 2,
    "sizeof(uint16_t)": 2,
    "sizeof(int64_t)": 8,
    "sizeof(uint64_t)": 8,
    "sizeof(int8_t)": 1,
    "sizeof(uint8_t)": 1,
    "sizeof(int)": 4,
}


def eval_c_const_int(expr: str) -> Optional[int]:
    """Safely evaluate a compile-time C integer constant expression, or return None."""
    s = _strip_outer_parens_and_casts(expr)
    if not s:
        return None
    for k, v in _CONST_KNOWN_MAP.items():
        if k.startswith("sizeof("):
            s = s.replace(k, str(v))
        else:
            s = re.sub(rf"\b{k}\b", str(v), s)
    # Strip C integer suffixes (u, U, l, L, ull, etc.)
    s = re.sub(r"\b(0[xX][0-9A-Fa-f]+|0[bB][01]+|[0-9]+)[uUlL]+\b", r"\1", s)
    if not re.fullmatch(r"[0-9a-fA-FxXbB\s+\-*/%&|^~()<>]+", s):
        return None
    # Replace C integer division `/` with floor division `//`
    py_expr = re.sub(r"(?<!/)/(?!/)", "//", s)
    try:
        tree = ast.parse(py_expr, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.Invert):
                return ~v
            raise ValueError("unsupported unary")
        if isinstance(node, ast.BinOp):
            l = _eval(node.left)
            r = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.FloorDiv):
                if r == 0:
                    raise ValueError("div0")
                return l // r
            if isinstance(node.op, ast.Mod):
                if r == 0:
                    raise ValueError("mod0")
                return l % r
            if isinstance(node.op, ast.BitAnd):
                return l & r
            if isinstance(node.op, ast.BitOr):
                return l | r
            if isinstance(node.op, ast.BitXor):
                return l ^ r
            if isinstance(node.op, ast.LShift):
                return l << r
            if isinstance(node.op, ast.RShift):
                return l >> r
            raise ValueError("unsupported binop")
        raise ValueError("unsupported node")

    try:
        return _eval(tree)
    except Exception:
        return None


def _split_c_functions(clean_text: str) -> List[Tuple[str, int, int, int]]:
    """
    Heuristic C/C++ top-level function splitter (including functions inside
    `extern "C" { ... }` or `namespace ... { ... }` wrappers), returning
    [(func_name, start_char, end_char, start_line), ...].
    """
    funcs: List[Tuple[str, int, int, int]] = []
    n = len(clean_text)
    i = 0
    brace_depth = 0
    # Depths at which top-level declarations (and function definitions) can occur:
    # 0 is file scope; entering `extern "C" {` or `namespace ... {` adds brace_depth + 1.
    scope_depths: List[int] = [0]
    container_hdr_re = re.compile(
        r"(?:^|\s)(?:extern\s+\"[^\"]*\"|namespace(?:\s+[A-Za-z_][A-Za-z0-9_:]*)?)\s*$"
    )
    skip_kw = {"if", "for", "while", "switch", "catch", "else", "do", "struct", "enum", "union", "class", "namespace", "extern"}

    while i < n:
        ch = clean_text[i]
        if ch == "{":
            if brace_depth == scope_depths[-1]:
                # Look back for header
                hdr_start = max(
                    0,
                    clean_text.rfind(";", 0, i),
                    clean_text.rfind("}", 0, i),
                    clean_text.rfind("{", 0, i),
                )
                hdr_raw = clean_text[hdr_start + (1 if hdr_start > 0 else 0) : i]
                # Remove preprocessor lines inside header slice
                hdr_lines = [ln for ln in hdr_raw.splitlines() if not ln.lstrip().startswith("#")]
                hdr = "\n".join(hdr_lines).strip()
                if container_hdr_re.search(hdr):
                    brace_depth += 1
                    scope_depths.append(brace_depth)
                    i += 1
                    continue
                # Check if header looks like a function definition (ends with ')' or qualifiers)
                m_paren = re.search(r"\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?(?:final\s*)?(?:->[^\{]*)?$", hdr)
                if m_paren:
                    # Find matching '(' for the parameter list
                    close_p = hdr.rfind(")")
                    depth_p = 0
                    open_p = -1
                    for j in range(close_p, -1, -1):
                        if hdr[j] == ")":
                            depth_p += 1
                        elif hdr[j] == "(":
                            depth_p -= 1
                            if depth_p == 0:
                                open_p = j
                                break
                    fn_name = "<anonymous>"
                    if open_p > 0:
                        prefix = hdr[:open_p].rstrip()
                        m_id = re.search(r"([A-Za-z_][A-Za-z0-9_:~]*)\s*$", prefix)
                        if m_id and m_id.group(1) not in skip_kw:
                            fn_name = m_id.group(1)
                    if fn_name != "<anonymous>":
                        # Find matching closing brace
                        d = 1
                        k = i + 1
                        while k < n and d > 0:
                            if clean_text[k] == "{":
                                d += 1
                            elif clean_text[k] == "}":
                                d -= 1
                            k += 1
                        sig_pos = hdr_start + (1 if hdr_start > 0 else 0)
                        while sig_pos < i and clean_text[sig_pos].isspace():
                            sig_pos += 1
                        funcs.append((fn_name, sig_pos, k, _line_no_at(clean_text, sig_pos)))
                        i = k
                        continue
            brace_depth += 1
        elif ch == "}":
            if len(scope_depths) > 1 and brace_depth == scope_depths[-1]:
                scope_depths.pop()
            brace_depth = max(0, brace_depth - 1)
        i += 1
    return funcs


# ---------------------------------------------------------------------------
# Source Check 1 & 2: VEXTRACT_UNMASKED & MULTI_VEXTRACT_SAME_VEC
# ---------------------------------------------------------------------------

_VEXTRACT_CALL_RE = re.compile(r"\bQ6_R_vextract_VR\s*\(")
_C_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _is_expr_masked_lt_128(expr: str) -> bool:
    """Return True if `expr` has a top-level bitmask or modulo guaranteeing result in [0, 127]."""
    s = _strip_outer_parens_and_casts(expr)
    if not s:
        return False
    # Look for top-level '&' or '%' (outside nested parens/brackets)
    depth = 0
    for idx in range(len(s) - 1, -1, -1):
        ch = s[idx]
        if ch in ")]}":
            depth += 1
        elif ch in "([{":
            depth -= 1
        elif depth == 0:
            if ch == "&":
                # Avoid '&&'
                if (idx > 0 and s[idx - 1] == "&") or (idx + 1 < len(s) and s[idx + 1] == "&"):
                    continue
                rhs = s[idx + 1 :].strip()
                lhs = s[:idx].strip()
                rv = eval_c_const_int(rhs)
                if rv is not None and 0 <= rv < 128:
                    return True
                lv = eval_c_const_int(lhs)
                if lv is not None and 0 <= lv < 128:
                    return True
            elif ch == "%":
                rhs = s[idx + 1 :].strip()
                rv = eval_c_const_int(rhs)
                if rv is not None and 0 < rv <= 128:
                    return True
    return False


def _collect_bounded_locals_lt_128(fn_body: str) -> Set[str]:
    """
    Find local variables provably masked/bounded to [0, 127] throughout `fn_body`.
    Any plain reassignment `var = rhs;` whose `rhs` is not masked < 128, not a
    constant in [0, 127], and not a bounded alias invalidates `var` (so
    `uint32_t off = 0; off = idx * 4;` is NOT treated as bounded).
    """
    bounded: Set[str] = set()
    invalidated: Set[str] = set()

    # Loop bounds: `for (...; var < 128; ...)` or `var < VLEN` or `var <= 127`
    for_spans: List[Tuple[int, int]] = []
    for fm in re.finditer(r"\bfor\s*\(", fn_body):
        blk = extract_balanced_parens(fn_body, fm.end() - 1)
        if blk is not None:
            for_spans.append((fm.start(), blk[1] + 1))
            hdr = blk[0]
            m_cond = re.search(r";\s*([A-Za-z_][A-Za-z0-9_]*)\s*(<=?)\s*([^;]+);", hdr)
            if m_cond:
                var, op, lim_expr = m_cond.group(1), m_cond.group(2), m_cond.group(3).strip()
                lv = eval_c_const_int(lim_expr)
                if lv is not None:
                    if (op == "<" and 0 <= lv <= 128) or (op == "<=" and 0 <= lv < 128):
                        bounded.add(var)

    def _in_for_hdr(pos: int) -> bool:
        return any(lo <= pos < hi for lo, hi in for_spans)

    # Scan plain assignments (`var = rhs;`) and compound updates (`var += ...`, `var++`, `var--`) in order
    stmt_re = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:"
        r"(?<![=!<>+\-*/%&|^])=(?!=)\s*([^;,\n]+)\s*;"
        r"|([+\-*/%|&^]=)\s*([^;,\n]+)\s*;"
        r"|(\+\+|--)"
        r")"
    )
    for m in stmt_re.finditer(fn_body):
        var = m.group(1)
        plain_rhs = m.group(2)
        comp_op = m.group(3)
        comp_rhs = m.group(4)
        incdec = m.group(5)

        if _in_for_hdr(m.start()):
            continue

        if plain_rhs is not None:
            rhs = plain_rhs.strip()
            rhs_ident = _strip_outer_parens_and_casts(rhs)
            cv = eval_c_const_int(rhs)
            is_safe = (
                _is_expr_masked_lt_128(rhs)
                or (cv is not None and 0 <= cv < 128)
                or (_C_IDENT_RE.fullmatch(rhs_ident) is not None and rhs_ident in bounded and rhs_ident not in invalidated)
            )
            if is_safe:
                if var not in invalidated:
                    bounded.add(var)
            else:
                bounded.discard(var)
                invalidated.add(var)
        elif comp_op is not None:
            if comp_op == "&=":
                cv = eval_c_const_int(comp_rhs.strip()) if comp_rhs else None
                if cv is not None and 0 <= cv < 128:
                    invalidated.discard(var)
                    bounded.add(var)
                    continue
            bounded.discard(var)
            invalidated.add(var)
        elif incdec is not None:
            bounded.discard(var)
            invalidated.add(var)

    return bounded - invalidated


def audit_vextract_in_text(
    rel_path: str,
    raw_text: str,
    enabled_checks: Set[str],
) -> List[Finding]:
    findings: List[Finding] = []
    if "Q6_R_vextract_VR" not in raw_text:
        return findings

    clean = strip_c_comments_preserve_lines(raw_text)
    raw_lines = raw_text.splitlines()
    funcs = _split_c_functions(clean)
    if not funcs:
        # Treat whole file as one scope (e.g. macro/snippet in self-test)
        funcs = [("<file>", 0, len(clean), 1)]

    for fn_name, start, end, _ in funcs:
        fn_clean = clean[start:end]
        if "Q6_R_vextract_VR" not in fn_clean:
            continue
        bounded_vars = _collect_bounded_locals_lt_128(fn_clean)
        # Track per-vector uses for MULTI_VEXTRACT_SAME_VEC
        vec_uses: Dict[str, List[Tuple[int, str, bool]]] = {}

        for m in _VEXTRACT_CALL_RE.finditer(fn_clean):
            blk = extract_balanced_parens(fn_clean, m.end() - 1)
            if blk is None:
                continue
            args = split_top_level_args(blk[0])
            if len(args) != 2:
                continue
            vec_expr = re.sub(r"\s+", " ", args[0]).strip()
            off_expr = re.sub(r"\s+", " ", args[1]).strip()
            abs_pos = start + m.start()
            lno = _line_no_at(clean, abs_pos)
            snip = raw_lines[lno - 1].strip() if 1 <= lno <= len(raw_lines) else m.group(0)

            const_val = eval_c_const_int(off_expr)
            is_const = const_val is not None
            is_const_safe = is_const and (0 <= const_val < 128)

            vec_key = _strip_outer_parens_and_casts(vec_expr)
            vec_uses.setdefault(vec_key, []).append((lno, off_expr, not is_const))

            if "VEXTRACT_UNMASKED" in enabled_checks:
                if is_const:
                    if not is_const_safe:
                        findings.append(
                            Finding(
                                check="VEXTRACT_UNMASKED",
                                severity="ERROR",
                                location=f"{rel_path}:{lno}",
                                function=fn_name,
                                message=(
                                    f"Constant offset `{off_expr}` (={const_val}) in "
                                    f"Q6_R_vextract_VR is outside [0, 127]."
                                ),
                                snippet=snip,
                            )
                        )
                    continue

                is_masked = _is_expr_masked_lt_128(off_expr)
                if not is_masked:
                    off_ident = _strip_outer_parens_and_casts(off_expr)
                    if _C_IDENT_RE.fullmatch(off_ident) and off_ident in bounded_vars:
                        is_masked = True
                if not is_masked:
                    findings.append(
                        Finding(
                            check="VEXTRACT_UNMASKED",
                            severity="ERROR",
                            location=f"{rel_path}:{lno}",
                            function=fn_name,
                            message=(
                                f"Dynamic offset `{off_expr}` in Q6_R_vextract_VR({vec_expr}, {off_expr}) "
                                f"is not provably masked to [0, 127] (e.g. `& (VLEN - 1u)` / `& 0x7c` / `& 0x7f`); "
                                f"Hexagon Clang-21 may emit OOB stack-spill loads `memw(sp + (off & -4))`."
                            ),
                            snippet=snip,
                        )
                    )

        if "MULTI_VEXTRACT_SAME_VEC" in enabled_checks:
            for vec_key, uses in vec_uses.items():
                if len(uses) >= 2 and any(is_dyn for _, _, is_dyn in uses):
                    lines_str = ", ".join(f"L{ln}({off})" for ln, off, _ in uses)
                    first_ln = uses[0][0]
                    snip = raw_lines[first_ln - 1].strip() if 1 <= first_ln <= len(raw_lines) else ""
                    findings.append(
                        Finding(
                            check="MULTI_VEXTRACT_SAME_VEC",
                            severity="ERROR",
                            location=f"{rel_path}:{first_ln}",
                            function=fn_name,
                            message=(
                                f"Multiple Q6_R_vextract_VR calls ({len(uses)}: {lines_str}) on the same "
                                f"HVX_Vector `{vec_key}` with dynamic offset(s). Hexagon Clang-21's "
                                f"HexagonVExtract pass lowers this to a 128B stack spill + scalar loads "
                                f"and can hoist `deallocframe` before the second load (use-after-deallocframe "
                                f"on no-red-zone QuRT). Rotate into a distinct vector via `Q6_V_vror_VR({vec_key}, 4)`."
                            ),
                            snippet=snip,
                        )
                    )
    return findings


# ---------------------------------------------------------------------------
# Source Check 3: VGATHER_BOUNDS
# ---------------------------------------------------------------------------

_VGATHER_INTRIN_RE = re.compile(
    r"\b(Q6_V_vgatherm[hw]|Q6_vgather_A(?:Q)?RM[VW][hw]|__builtin_HEXAGON_V6_vgatherm[hw])\s*\("
)
_VGATHER_GUARD_RE = re.compile(
    r"\b(?:65535[uUlL]*|65536[uUlL]*|32767[uUlL]*|32768[uUlL]*|"
    r"UINT16_MAX|INT16_MAX|HTP_COPY_TRANSPOSE_BLK_BYTES)\b"
    r"|(?:<=|>=|<|>|\b(?:MAX|LIMIT|BOUND|MIN)\w*\s*\(?)\s*0[xX]0*(?:[fF]{4}|7[fF]{3})[uUlL]*\b"
    r"|\b0[xX]0*(?:[fF]{4}|7[fF]{3})[uUlL]*\s*(?:<=|>=|<|>|-)"
)
_VGATHER_SAFE_ANNO_RE = re.compile(r"vgather[-_\s]+bounds[-_\s]+ok", re.I)


def audit_vgather_in_text(
    rel_path: str,
    raw_text: str,
    companion_text: str = "",
    strict_vgather: bool = False,
) -> Tuple[List[Finding], List[Dict[str, object]]]:
    """
    Report every vgather call and verify explicit 16-bit region bounds guard.
    Returns (findings, inventory_records).
    """
    findings: List[Finding] = []
    inventory: List[Dict[str, object]] = []
    if "vgather" not in raw_text:
        return findings, inventory

    clean = strip_c_comments_preserve_lines(raw_text)
    companion_clean = strip_c_comments_preserve_lines(companion_text) if companion_text else ""
    raw_lines = raw_text.splitlines()
    funcs = _split_c_functions(clean)
    if not funcs:
        funcs = [("<file>", 0, len(clean), 1)]

    file_has_guard = bool(_VGATHER_GUARD_RE.search(clean))
    companion_has_guard = bool(companion_clean and _VGATHER_GUARD_RE.search(companion_clean))

    for fn_name, start, end, _ in funcs:
        fn_clean = clean[start:end]
        if "vgather" not in fn_clean:
            continue
        fn_raw = raw_text[start:end]
        fn_has_guard = bool(_VGATHER_GUARD_RE.search(fn_clean) or _VGATHER_SAFE_ANNO_RE.search(fn_raw))

        for m in _VGATHER_INTRIN_RE.finditer(fn_clean):
            intrin = m.group(1)
            blk = extract_balanced_parens(fn_clean, m.end() - 1)
            if blk is None:
                continue
            args = split_top_level_args(blk[0])
            abs_pos = start + m.start()
            lno = _line_no_at(clean, abs_pos)
            snip = raw_lines[lno - 1].strip() if 1 <= lno <= len(raw_lines) else intrin

            # Region argument index:
            #   Q6_vgather_ARMV{h,w}(dst, base, region, off) -> idx 2
            #   Q6_vgather_AQRMV{h,w}(dst, q, base, region, off) -> idx 3
            #   Q6_V_vgatherm{h,w}(base, region, off) -> idx 1 (or 2 if 4-arg)
            region_expr = ""
            if intrin.startswith("Q6_vgather_AQR") and len(args) >= 4:
                region_expr = args[3]
            elif intrin.startswith("Q6_vgather_AR") and len(args) >= 3:
                region_expr = args[2]
            elif len(args) >= 3:
                region_expr = args[1] if len(args) == 3 else args[2]

            region_const = eval_c_const_int(region_expr) if region_expr else None
            const_safe = region_const is not None and 0 <= region_const <= 65535

            guarded_where = (
                "const<=65535"
                if const_safe
                else "function"
                if fn_has_guard
                else "file"
                if file_has_guard
                else "companion_header"
                if companion_has_guard
                else "NONE"
            )
            inventory.append(
                {
                    "location": f"{rel_path}:{lno}",
                    "function": fn_name,
                    "intrinsic": intrin,
                    "region_expr": region_expr,
                    "guarded": guarded_where,
                }
            )
            if guarded_where == "NONE":
                # Strict ERROR on explicit Q6_V_vgatherm{h,w}, 16-bit halfword gather in .c op files,
                # or --strict-vgather; WARN on generic .h inline helpers and 32-bit Q6_vgather_ARMVw
                # whose bounds may live in callers or external host kparams solvers.
                is_strict_intrin = intrin.startswith("Q6_V_vgatherm") or (
                    intrin.endswith("h") and not rel_path.endswith((".h", ".hpp", ".hxx"))
                )
                sev = "ERROR" if (strict_vgather or is_strict_intrin) else "WARN"
                findings.append(
                    Finding(
                        check="VGATHER_BOUNDS",
                        severity=sev,
                        location=f"{rel_path}:{lno}",
                        function=fn_name,
                        message=(
                            f"`{intrin}` with dynamic region `{region_expr}` has no explicit "
                            f"16-bit bounds guard (65535 / 32767 / UINT16_MAX / INT16_MAX / "
                            f"HTP_COPY_TRANSPOSE_BLK_BYTES) in enclosing function, file, or companion header."
                        ),
                        snippet=snip,
                    )
                )
    return findings, inventory


# ---------------------------------------------------------------------------
# Source Check 4: FUSION_OVERLAP
# ---------------------------------------------------------------------------

_FUSE_FN_NAME_RE = re.compile(
    r"^(?:fuse_|htp_fuse_|htp_fusion_try_fuse_)[A-Za-z0-9_]+$"
)
_FUSE_OVERLAP_RE = re.compile(
    r"\b(?:htp_tensors_overlap|htp_inplace_overlap_unsafe|htp_inputs_overlap_unsafe)\s*\("
)
_FUSE_OVERLAP_ANNO_RE = re.compile(r"overlap[-_\s]+safe", re.I)


def audit_fusion_overlap_in_text(
    rel_path: str,
    raw_text: str,
    strict_fusion: bool = False,
) -> Tuple[List[Finding], int, int]:
    """
    Verify every fusion pass function validates tensor overlap/aliasing.
    Returns (findings, total_passes, guarded_passes).
    """
    findings: List[Finding] = []
    clean = strip_c_comments_preserve_lines(raw_text)
    raw_lines = raw_text.splitlines()
    funcs = _split_c_functions(clean)
    total = 0
    guarded = 0

    for fn_name, start, end, start_line in funcs:
        if not _FUSE_FN_NAME_RE.match(fn_name):
            continue
        if fn_name.endswith("_enabled"):
            continue
        total += 1
        fn_clean = clean[start:end]
        fn_raw = raw_text[start:end]
        if _FUSE_OVERLAP_RE.search(fn_clean) or _FUSE_OVERLAP_ANNO_RE.search(fn_raw):
            guarded += 1
            continue
        snip = raw_lines[start_line - 1].strip() if 1 <= start_line <= len(raw_lines) else fn_name
        findings.append(
            Finding(
                check="FUSION_OVERLAP",
                severity="ERROR" if strict_fusion else "WARN",
                location=f"{rel_path}:{start_line}",
                function=fn_name,
                message=(
                    f"Fusion pass `{fn_name}` lacks explicit overlap/aliasing validation "
                    f"(`htp_tensors_overlap` / `htp_inplace_overlap_unsafe` / `htp_inputs_overlap_unsafe`)."
                ),
                snippet=snip,
            )
        )
    return findings, total, guarded


# ---------------------------------------------------------------------------
# Disassembly Parsing & ELF Checks 5 & 6
# ---------------------------------------------------------------------------

_FUNC_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
_INSN_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s*(.*)$")
_RAW_HEX_BYTES_RE = re.compile(r"^[0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})+\s*$")


def _parse_packet_subinsns(asm: str) -> List[str]:
    s = asm.replace("{", "").replace("}", "").split(":endloop")[0].strip()
    return [x.strip() for x in s.split(";") if x.strip()]


def parse_disasm_functions(lines: Iterable[str]) -> List[Tuple[str, List[List[Tuple[int, str]]]]]:
    """
    Parse `hexagon-llvm-objdump -d` output (with or without `--no-show-raw-insn`)
    into [(func_name, [ [(addr_int, asm_line), ...], ... ]), ...].
    """
    funcs: List[Tuple[str, List[List[Tuple[int, str]]]]] = []
    cur_fn: Optional[str] = None
    cur_pkts: List[List[Tuple[int, str]]] = []
    cur_pkt: List[Tuple[int, str]] = []

    for raw in lines:
        line = raw.rstrip("\n")
        mf = _FUNC_HDR_RE.match(line)
        if mf:
            if cur_fn is not None:
                if cur_pkt:
                    cur_pkts.append(cur_pkt)
                funcs.append((cur_fn, cur_pkts))
            cur_fn, cur_pkts, cur_pkt = mf.group(2), [], []
            continue
        if cur_fn is None:
            continue
        mi = _INSN_LINE_RE.match(line)
        if not mi:
            continue
        addr = int(mi.group(1), 16)
        rest = mi.group(2)
        if "\t" in rest:
            first_field, tail = rest.split("\t", 1)
            asm = tail.strip() if _RAW_HEX_BYTES_RE.match(first_field) else rest.strip()
        else:
            asm = rest.strip()
        if "{" in asm:
            cur_pkt = [(addr, asm)]
        elif cur_pkt:
            cur_pkt.append((addr, asm))
        if "}" in asm and cur_pkt:
            cur_pkts.append(cur_pkt)
            cur_pkt = []

    if cur_fn is not None:
        if cur_pkt:
            cur_pkts.append(cur_pkt)
        funcs.append((cur_fn, cur_pkts))
    return funcs


def find_hvx_stack_oob_loads(
    lines: Iterable[str],
    parsed_funcs: Optional[List[Tuple[str, List[List[Tuple[int, str]]]]]] = None,
) -> List[Tuple[str, str, str, str]]:
    """
    Detect HVX vector stack spills followed by indexed scalar loads whose index
    is not provably bounded to < 128 bytes.

    Specifically targets Clang-21 HexagonVExtract lowering:
      vmem(rBase+#0x0) = vN
      rIdx = and(rX, #-0x4)            # alignment mask WITHOUT mod-128 mask!
      rDst = memw(rBase + rIdx<<#0x0)  # OOB stack read when rX >= 128!

    Returns [(func_name, addr_hex, insn, reason), ...].
    """
    funcs = parsed_funcs if parsed_funcs is not None else parse_disasm_functions(lines)

    vmem_store_re = re.compile(
        r"\bvmem\(\s*(r\d+)(?:\s*\+\s*#(-?0x[0-9a-fA-F]+|-?\d+))?\s*\)\s*=\s*(v\d+)(?:\.new)?"
    )
    # Scalar indexed LOAD only (rDst = mem*(rBase + rIdx<<#sh))
    idx_load_re = re.compile(
        r"^(?:if\s*\([^)]*\)\s*)?r\d+\s*=\s*(mem(?:w|uh|h|ub|b))\(\s*(r\d+)\s*\+\s*(r\d+)\s*<<\s*#(0x[0-9a-fA-F]+|\d+)\s*\)"
    )
    # Scalar indexed STORE (marks C local stack array)
    idx_store_re = re.compile(
        r"^(?:if\s*\([^)]*\)\s*)?mem(?:w|uh|h|ub|b|d)\(\s*(r\d+)\s*\+\s*r\d+\s*<<"
    )
    and_imm_re = re.compile(r"^and\(\s*(r\d+)\s*,\s*#(-?0x[0-9a-fA-F]+|-?\d+)\s*\)$")
    extractu_re = re.compile(
        r"^extractu\(\s*(r\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)\s*\)$"
    )
    minu_re = re.compile(r"^minu\(\s*(r\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)\s*\)$")
    lsr_imm_re = re.compile(r"^lsr\(\s*(r\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)\s*\)$")
    imm_re = re.compile(r"^#(-?0x[0-9a-fA-F]+|-?\d+)$")
    sp_add_re = re.compile(r"^add\(\s*(r\d+)\s*,\s*#(-?0x[0-9a-fA-F]+|-?\d+)\s*\)$")
    reg_copy_re = re.compile(r"^(r\d+)$")
    vxor_zero_re = re.compile(r"^vxor\(\s*(v\d+)\s*,\s*(v\d+)\s*\)$")
    cmp_gtu_re = re.compile(r"^p\d+\s*=\s*cmp\.gtu\(\s*(r\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)\s*\)$")
    if_pred_re = re.compile(r"^if\s*\([^)]*\)\s*")
    elem_sizes = {"memw": 4, "memuh": 2, "memh": 2, "memub": 1, "memb": 1}

    hits: List[Tuple[str, str, str, str]] = []

    for fn, pkts in funcs:
        # Fast pre-filter: must have at least one vmem store and one indexed scalar load
        has_vstore = False
        has_iload = False
        for p in pkts:
            for _, a in p:
                if "vmem(" in a and "=" in a:
                    has_vstore = True
                if "<<" in a and "mem" in a:
                    has_iload = True
        if not (has_vstore and has_iload):
            continue

        sp_off: Dict[str, int] = {"r29": 0}
        # stack byte offset -> (is_nonzero_vector_spill, count_stores)
        spilled_slots: Dict[int, bool] = {}
        scalar_array_slots: Set[int] = set()
        vreg_is_zero: Dict[str, bool] = {}
        # reg -> int (provable upper bound >= 0) or ("NEG_MASK", neg_imm)
        reg_bound: Dict[str, Union[int, Tuple[str, int]]] = {}
        reg_def: Dict[str, str] = {}
        cmp_bounded: Dict[str, int] = {}

        for p in pkts:
            pkt_addr = p[0][0]
            insns = [sub for _, a in p for sub in _parse_packet_subinsns(a)]

            # 1) Inspect memory operations using state prior to this packet's defs
            for sub in insns:
                mv = vmem_store_re.search(sub)
                if mv:
                    breg, k_s, vreg = mv.group(1), mv.group(2), mv.group(3)
                    if breg in sp_off:
                        k = int(k_s, 0) if k_s else 0
                        slot = sp_off[breg] + k * 128
                        is_nz = not vreg_is_zero.get(vreg, False)
                        spilled_slots[slot] = spilled_slots.get(slot, False) or is_nz

                ms = idx_store_re.match(sub)
                if ms and ms.group(1) in sp_off:
                    scalar_array_slots.add(sp_off[ms.group(1)])

                ml = idx_load_re.match(sub)
                if ml:
                    op, breg, ireg, sh_s = ml.group(1), ml.group(2), ml.group(3), ml.group(4)
                    sh = int(sh_s, 0)
                    esize = elem_sizes[op]
                    if breg in sp_off and sp_off[breg] in spilled_slots:
                        slot = sp_off[breg]
                        bnd = reg_bound.get(ireg)
                        dstr = reg_def.get(ireg, "<unknown>")
                        # Case A: Negative alignment mask (e.g. `and(r2, #-0x4)`) — smoking gun!
                        if isinstance(bnd, tuple) and bnd[0] == "NEG_MASK":
                            hits.append(
                                (
                                    fn,
                                    hex(pkt_addr),
                                    sub,
                                    f"base={breg}(sp+{slot:#x}) idx={ireg} defined by `{dstr}` "
                                    f"(negative alignment mask without mod-128 bound)",
                                )
                            )
                        # Case B: Unbounded byte-offset load (<<#0x0) from a non-zero HVX spill slot
                        elif sh == 0 and spilled_slots[slot] and slot not in scalar_array_slots:
                            is_safe = False
                            if isinstance(bnd, int) and ((bnd << sh) + esize) <= 128:
                                is_safe = True
                            elif ireg in cmp_bounded and ((cmp_bounded[ireg] << sh) + esize) <= 128:
                                is_safe = True
                            if not is_safe:
                                hits.append(
                                    (
                                        fn,
                                        hex(pkt_addr),
                                        sub,
                                        f"base={breg}(sp+{slot:#x}) idx={ireg} defined by `{dstr}` "
                                        f"is not provably bounded to < 128 bytes",
                                    )
                                )

            # 2) Apply packet definitions
            next_sp = dict(sp_off)
            next_bound = dict(reg_bound)
            next_def = dict(reg_def)
            next_vzero = dict(vreg_is_zero)
            next_cmp = dict(cmp_bounded)
            caller_saved_regs = tuple(f"r{i}" for i in range(16)) + ("r28",)

            for sub in insns:
                if "call " in sub or "callr " in sub:
                    for r in caller_saved_regs:
                        next_sp.pop(r, None)
                        next_bound.pop(r, None)
                        next_def.pop(r, None)
                        next_cmp.pop(r, None)
                mc = cmp_gtu_re.match(sub)
                if mc:
                    lim = int(mc.group(2), 0)
                    if 0 <= lim < 128:
                        next_cmp[mc.group(1)] = lim
                if "=" not in sub:
                    continue
                lhs_raw, rhs = [x.strip() for x in sub.split("=", 1)]
                is_cond = lhs_raw.startswith("if")
                lc_raw = if_pred_re.sub("", lhs_raw).strip() if is_cond else lhs_raw
                comp_op = ""
                if lc_raw and lc_raw[-1] in "+-|&^":
                    comp_op = lc_raw[-1]
                    lc = lc_raw[:-1].strip()
                else:
                    lc = lc_raw

                # Vector register zero-init tracking
                mvreg = re.match(r"^(v\d+)(?:\.[a-z0-9]+)?$", lc)
                if mvreg:
                    vr = mvreg.group(1)
                    mz = vxor_zero_re.match(rhs) if not comp_op else None
                    if mz and mz.group(1) == mz.group(2):
                        next_vzero[vr] = True
                    elif not is_cond:
                        next_vzero[vr] = False
                    continue

                if re.fullmatch(r"r\d+", lc):
                    if lc == "r29":
                        if "and(r29" in rhs:
                            next_sp = {"r29": 0}
                            spilled_slots.clear()
                            scalar_array_slots.clear()
                        continue
                    next_def[lc] = sub
                    if comp_op:
                        # Compound update (e.g. `r5 += #0x80`, `r5 |= ...`, `r5 &= ...`):
                        # always invalidate stale bounds/cmp guards even if conditional.
                        next_cmp.pop(lc, None)
                        if not is_cond:
                            next_sp.pop(lc, None)
                        if comp_op == "&":
                            m_ci = imm_re.match(rhs)
                            if m_ci:
                                cimm = int(m_ci.group(1), 0)
                                if 0 <= cimm < 128 and not is_cond:
                                    next_bound[lc] = cimm
                                elif cimm < 0:
                                    next_bound[lc] = ("NEG_MASK", cimm)
                                else:
                                    next_bound.pop(lc, None)
                            else:
                                next_bound.pop(lc, None)
                        else:
                            next_bound.pop(lc, None)
                        continue
                    if not is_cond:
                        next_cmp.pop(lc, None)
                    m_sa = sp_add_re.match(rhs)
                    m_rc = reg_copy_re.match(rhs)
                    if m_sa and m_sa.group(1) in sp_off:
                        next_sp[lc] = sp_off[m_sa.group(1)] + int(m_sa.group(2), 0)
                    elif m_rc and m_rc.group(1) in sp_off:
                        next_sp[lc] = sp_off[m_rc.group(1)]
                    elif not is_cond:
                        next_sp.pop(lc, None)

                    m_and = and_imm_re.match(rhs)
                    m_ext = extractu_re.match(rhs)
                    m_min = minu_re.match(rhs)
                    m_lsr = lsr_imm_re.match(rhs)
                    m_imm = imm_re.match(rhs)
                    if m_and:
                        imm = int(m_and.group(2), 0)
                        if 0 <= imm < 128:
                            next_bound[lc] = imm
                        elif imm < 0:
                            next_bound[lc] = ("NEG_MASK", imm)
                        else:
                            next_bound.pop(lc, None)
                    elif m_ext:
                        w = int(m_ext.group(2), 0)
                        if 0 < w < 31:
                            next_bound[lc] = (1 << w) - 1
                        else:
                            next_bound.pop(lc, None)
                    elif m_min:
                        next_bound[lc] = int(m_min.group(2), 0)
                    elif m_lsr:
                        s = int(m_lsr.group(2), 0)
                        if s >= 25:
                            next_bound[lc] = (1 << (32 - s)) - 1
                        else:
                            next_bound.pop(lc, None)
                    elif m_imm:
                        v = int(m_imm.group(1), 0)
                        if v >= 0:
                            next_bound[lc] = v
                        else:
                            next_bound.pop(lc, None)
                    elif m_rc and m_rc.group(1) in reg_bound:
                        next_bound[lc] = reg_bound[m_rc.group(1)]
                    elif not is_cond:
                        next_bound.pop(lc, None)
                elif re.fullmatch(r"r\d+:\d+", lc) and not is_cond:
                    a, b = lc[1:].split(":")
                    for r in (f"r{a}", f"r{b}"):
                        next_sp.pop(r, None)
                        next_bound.pop(r, None)
                        next_def.pop(r, None)
                        next_cmp.pop(r, None)

            sp_off, reg_bound, reg_def, vreg_is_zero, cmp_bounded = (
                next_sp,
                next_bound,
                next_def,
                next_vzero,
                next_cmp,
            )

    return hits


def find_use_after_deallocframe(
    lines: Iterable[str],
    parsed_funcs: Optional[List[Tuple[str, List[List[Tuple[int, str]]]]]] = None,
) -> List[Tuple[str, str, str, str]]:
    """
    CFG + frame-depth + SP-alias dataflow analyzer detecting use-after-deallocframe
    stack reads/writes (Clang-21 HexagonVExtract hoisted `deallocframe` hazard on
    no-red-zone QuRT).

    Properly distinguishes:
      - Standard 128B stack-realignment prologues (`allocframe(#N)` -> `allocframe(#0)`
        -> `deallocframe`, depth 0->1->2->1) [SAFE]
      - Tail calls (`{ jump <other_fn>; deallocframe }`) [SAFE]
      - Normal epilogues (`dealloc_return` / `{ deallocframe; jumpr r31 }`) [SAFE]
      - Real bugs where `deallocframe` pops the function frame (depth 1->0) on a
        packet that falls through or branches to a non-returning in-function block
        which still loads/stores through a saved SP-alias register `rK`! [ERROR]

    Returns [(func_name, addr_hex, reg, insn), ...].
    """
    funcs = parsed_funcs if parsed_funcs is not None else parse_disasm_functions(lines)

    alloc_re = re.compile(r"\ballocframe\(#(0x[0-9a-fA-F]+|\d+)\)")
    dealloc_re = re.compile(r"\bdeallocframe\b")
    dealloc_ret_re = re.compile(r"\bdealloc_return\b")
    jump_tgt_re = re.compile(r"\bjump(?::n?t)?\s+0x([0-9a-fA-F]+)\b")
    jumpr_re = re.compile(r"^(?:if\s*\([^)]*\)\s*)?jumpr\b")
    mem_ref_re = re.compile(
        r"\b(?:vmemu?|mem(?:w|uh|h|ub|b|d)(?:_locked)?)\(\s*(r\d+)\b"
    )
    sp_deriv_re = re.compile(
        r"^(?:add\(\s*(r\d+)\s*,|addasl\(\s*(r\d+)\s*,|(r\d+)$)"
    )
    if_pred_re = re.compile(r"^if\s*\([^)]*\)\s*")

    hits: List[Tuple[str, str, str, str]] = []

    for fn, pkts in funcs:
        if not pkts:
            continue
        if not any(dealloc_re.search(a) for p in pkts for _, a in p):
            continue

        addr_to_idx = {p[0][0]: i for i, p in enumerate(pkts)}
        pkt_insns = [[sub for _, a in p for sub in _parse_packet_subinsns(a)] for p in pkts]

        # Build exact packet-level CFG
        succs: List[List[int]] = [[] for _ in range(len(pkts))]
        for i, insns in enumerate(pkt_insns):
            uncond_term = False
            for sub in insns:
                is_cond = sub.startswith("if") or "; if" in sub
                if dealloc_ret_re.search(sub):
                    if not is_cond:
                        uncond_term = True
                    continue
                if jumpr_re.match(sub):
                    if not is_cond:
                        uncond_term = True
                    continue
                mj = jump_tgt_re.search(sub)
                if mj:
                    tgt = int(mj.group(1), 16)
                    if tgt in addr_to_idx:
                        succs[i].append(addr_to_idx[tgt])
                    if not is_cond:
                        uncond_term = True
            if not uncond_term and i + 1 < len(pkts):
                succs[i].append(i + 1)

        # BFS fixed-point over (pkt_idx, frame_depth, dealloced, frozenset(sp_aliases))
        init_state = (0, False, frozenset())
        visited: Set[Tuple[int, int, bool, frozenset]] = set()
        q: deque[Tuple[int, Tuple[int, bool, frozenset]]] = deque([(0, init_state)])
        seen_fn_hits: Set[Tuple[int, str, str]] = set()
        max_states = 20000

        while q and len(visited) < max_states:
            idx, st = q.popleft()
            key = (idx, st[0], st[1], st[2])
            if key in visited:
                continue
            visited.add(key)

            depth, dealloced, aliases = st
            insns = pkt_insns[idx]
            pkt_addr = pkts[idx][0][0]

            # 1) Check memory accesses in this packet while frame is deallocated
            if dealloced and aliases:
                for sub in insns:
                    for mm in mem_ref_re.finditer(sub):
                        reg = mm.group(1)
                        if reg in aliases:
                            hk = (pkt_addr, reg, sub)
                            if hk not in seen_fn_hits:
                                seen_fn_hits.add(hk)
                                hits.append((fn, hex(pkt_addr), reg, sub))

            # 2) Compute next state across this packet
            new_depth = depth
            new_dealloced = dealloced
            new_aliases = set(aliases)
            has_uncond_dealloc = False

            caller_saved_regs = tuple(f"r{i}" for i in range(16)) + ("r28",)
            for sub in insns:
                if "call " in sub or "callr " in sub:
                    for r in caller_saved_regs:
                        new_aliases.discard(r)
                if alloc_re.search(sub):
                    new_depth = min(depth + 1, 4)
                    new_dealloced = False
                if dealloc_re.search(sub) and not sub.startswith("if"):
                    has_uncond_dealloc = True

            for sub in insns:
                if "=" not in sub:
                    continue
                lhs_raw, rhs = [x.strip() for x in sub.split("=", 1)]
                is_cond = lhs_raw.startswith("if")
                lc_raw = if_pred_re.sub("", lhs_raw).strip() if is_cond else lhs_raw
                comp_op = ""
                if lc_raw and lc_raw[-1] in "+-|&^":
                    comp_op = lc_raw[-1]
                    lc = lc_raw[:-1].strip()
                else:
                    lc = lc_raw
                if re.fullmatch(r"r\d+", lc) and lc not in ("r29", "r30", "r31"):
                    if comp_op:
                        # Pointer bump (`r3 += #4` / `r3 -= #4`) keeps an existing alias live;
                        # other compound ops on non-aliases cannot create one.
                        if comp_op in ("+", "-") and lc in aliases:
                            new_aliases.add(lc)
                        elif not is_cond:
                            new_aliases.discard(lc)
                        continue
                    ms = sp_deriv_re.match(rhs)
                    src = (ms.group(1) or ms.group(2) or ms.group(3)) if ms else None
                    if src and ((src == "r29" and depth >= 1 and not dealloced) or (src in aliases)):
                        new_aliases.add(lc)
                    elif not is_cond:
                        new_aliases.discard(lc)
                elif re.fullmatch(r"r\d+:\d+", lc) and not is_cond:
                    a, b = lc[1:].split(":")
                    new_aliases.discard(f"r{a}")
                    new_aliases.discard(f"r{b}")

            if has_uncond_dealloc:
                if new_depth <= 1:
                    new_depth = 0
                    new_dealloced = True
                else:
                    new_depth -= 1

            nst = (new_depth, new_dealloced, frozenset(new_aliases))
            for s in succs[idx]:
                if (s, nst[0], nst[1], nst[2]) not in visited:
                    q.append((s, nst))

    return hits


def find_xqf_format_mismatch(
    lines: Iterable[str],
    parsed_funcs: Optional[List[Tuple[str, List[List[Tuple[int, str]]]]]] = None,
) -> List[Tuple[str, str, str, str, str]]:
    """
    CFG-aware HVX vector format dataflow analyzer detecting XQF format mismatches
    on Hexagon v79/v81/v85 (`-enable-xqf-gen=true`):
      - QF_USED_AS_SF / QF_USED_AS_HF: a QF32/QF16 register reaches an `.sf`/`.hf`
        consumer (e.g. `v3.qf32 = vadd(v3.sf, v30.sf)` on v79 or `v3.qf32 = v3.sf`
        on v81/v85 when a MachinePipeliner remainder loop or branch PHI feeds a raw
        QF32/QF16 register into an XQF merge block).
      - SF_USED_AS_QF32 / HF_USED_AS_QF16: a typed IEEE SF/HF register reaches a
        `.qf32`/`.qf16` consumer (e.g. back-to-back double `v.sf = v.qf32`).

    Returns [(func_name, addr_hex, kind, reg, insn), ...].
    """
    funcs = parsed_funcs if parsed_funcs is not None else parse_disasm_functions(lines)

    FMT_ZERO = 0  # exact 0x0 (vxor(v,v) or 0+0): valid in SF, HF, QF32, QF16
    FMT_SF   = 1
    FMT_QF32 = 2
    FMT_HF   = 4
    FMT_QF16 = 8
    FMT_STD  = 16  # untyped load / integer / bitwise (valid as SF/HF, not QF32/QF16)

    re_use       = re.compile(r"\b(v\d+(?::\d+)?)\.(sf|qf32|qf16|hf)\b")
    re_def       = re.compile(r"^(v\d+(?::\d+)?)(?:\.(qf32|sf|hf|qf16|ub|b|uh|h|uw|w|cur|tmp))?$")
    re_vcopy     = re.compile(r"^v(\d+)$")
    re_vpair     = re.compile(r"^v(\d+):(\d+)$")
    re_vcombine  = re.compile(r"^vcombine\(\s*v(\d+)\s*,\s*v(\d+)\s*\)$")
    re_vmux      = re.compile(r"^vmux\(\s*q\d+\s*,\s*v(\d+)\s*,\s*v(\d+)\s*\)$")
    re_vxor_zero = re.compile(r"^vxor\(\s*v(\d+)\s*,\s*v(\d+)\s*\)$")
    re_vadd_sf   = re.compile(r"^v(?:add|sub)\(\s*v(\d+)\.sf\s*,\s*v(\d+)\.sf\s*\)$")
    re_vconv_sf  = re.compile(r"^v(\d+)\.sf$")
    re_jump      = re.compile(r"\bjump(?::n?t)?\s+0x([0-9a-fA-F]+)")
    re_loop0     = re.compile(r"\bloop0\(\s*0x([0-9a-fA-F]+)")
    re_loop1     = re.compile(r"\bloop1\(\s*0x([0-9a-fA-F]+)")
    re_if_pred   = re.compile(r"^if\s*\(\s*(!?)(p\d)(?:\.new)?\s*\)\s*")
    re_pred_def  = re.compile(r"^(p\d)\s*=")
    re_vtok      = re.compile(r"^v(\d+)(?::(\d+))?$")

    def regs_in_tok(tok: str) -> Tuple[int, ...]:
        m = re_vtok.match(tok)
        if not m:
            return ()
        if m.group(2):
            return (int(m.group(1)), int(m.group(2)))
        return (int(m.group(1)),)

    hits: List[Tuple[str, str, str, str, str]] = []

    for fn, pkts in funcs:
        n = len(pkts)
        if n == 0:
            continue
        # Fast pre-filter: function must mention qf32 or qf16 somewhere
        if not any((".qf32" in a or ".qf16" in a) for p in pkts for _, a in p):
            continue

        addr_to_idx = {p[0][0]: idx for idx, p in enumerate(pkts)}
        loop0_setups: List[Tuple[int, int]] = []
        loop1_setups: List[Tuple[int, int]] = []
        has_jump_target = [False] * n
        pkt_subinsns: List[List[Tuple[int, str]]] = []
        pkt_el0 = [False] * n
        pkt_el1 = [False] * n

        for idx, p in enumerate(pkts):
            insns: List[Tuple[int, str]] = []
            for a, asm in p:
                if ":endloop0" in asm:
                    pkt_el0[idx] = True
                if ":endloop1" in asm:
                    pkt_el1[idx] = True
                for sub in _parse_packet_subinsns(asm):
                    insns.append((a, sub))
                    ml0 = re_loop0.search(sub)
                    if ml0:
                        t = int(ml0.group(1), 16)
                        if t in addr_to_idx:
                            loop0_setups.append((idx, addr_to_idx[t]))
                    ml1 = re_loop1.search(sub)
                    if ml1:
                        t = int(ml1.group(1), 16)
                        if t in addr_to_idx:
                            loop1_setups.append((idx, addr_to_idx[t]))
                    mj = re_jump.search(sub)
                    if mj:
                        t = int(mj.group(1), 16)
                        if t in addr_to_idx:
                            has_jump_target[addr_to_idx[t]] = True
            pkt_subinsns.append(insns)

        succ: List[List[int]] = [[] for _ in range(n)]
        # parsed entry: (cur_regs, uses, defs, is_call, full_kill_regs, preds_written, is_term)
        # def kind: 0=const fmt, 1=copy reg, 2=union(r1,r2), 3=qf32_zero_preserving(r1,r2)
        parsed = []

        for idx, insns in enumerate(pkt_subinsns):
            has_uncond_jump = False
            is_ret = False
            is_call = False
            cur_regs: Set[int] = set()
            uses: List[Tuple[int, str, int, int]] = []
            defs: List[Tuple[int, Optional[Tuple[str, bool]], int, object]] = []
            preds_written: Set[str] = set()

            for a, sub in insns:
                if "jumpr r31" in sub or "dealloc_return" in sub:
                    is_ret = True
                elif sub.startswith("call ") or sub.startswith("callr "):
                    is_call = True
                mj = re_jump.search(sub)
                if mj:
                    t = int(mj.group(1), 16)
                    if t in addr_to_idx:
                        succ[idx].append(addr_to_idx[t])
                    if not sub.startswith("if "):
                        has_uncond_jump = True

                mpd = re_pred_def.match(sub)
                if mpd:
                    preds_written.add(mpd.group(1))

                if "+=" in sub or "-=" in sub:
                    op_sep = "+=" if "+=" in sub else "-="
                    lhs, rhs = sub.split(op_sep, 1)
                    lhs, rhs = lhs.strip(), rhs.strip()
                    mp = re_if_pred.match(lhs)
                    ptag = (mp.group(2), mp.group(1) == "!") if mp else None
                    lc = lhs[mp.end() :].strip() if mp else lhs
                    md = re_def.match(lc)
                    if md:
                        dr = regs_in_tok(md.group(1))
                        dt = md.group(2)
                        if dt == "qf32":
                            for r in dr:
                                uses.append((a, sub, r, 1))
                                defs.append((r, ptag, 0, FMT_QF32))
                        elif dt == "qf16":
                            for r in dr:
                                uses.append((a, sub, r, 3))
                                defs.append((r, ptag, 0, FMT_QF16))
                        else:
                            for r in dr:
                                defs.append((r, ptag, 0, FMT_STD))
                elif "=" in sub:
                    lhs, rhs = sub.split("=", 1)
                    lhs, rhs = lhs.strip(), rhs.strip()
                    mp = re_if_pred.match(lhs)
                    ptag = (mp.group(2), mp.group(1) == "!") if mp else None
                    lc = lhs[mp.end() :].strip() if mp else lhs
                    if not lc.startswith("vmem"):
                        md = re_def.match(lc)
                        if md:
                            dr = regs_in_tok(md.group(1))
                            dt = md.group(2)
                            if dt == "cur":
                                for r in dr:
                                    cur_regs.add(r)
                                    defs.append((r, ptag, 0, FMT_STD))
                            elif dt == "tmp":
                                for r in dr:
                                    cur_regs.add(r)
                            elif dt == "qf32":
                                mz_add = re_vadd_sf.match(rhs)
                                mz_conv = re_vconv_sf.match(rhs)
                                if mz_add and len(dr) == 1:
                                    defs.append((dr[0], ptag, 3, (int(mz_add.group(1)), int(mz_add.group(2)))))
                                elif mz_conv and len(dr) == 1:
                                    sr = int(mz_conv.group(1))
                                    defs.append((dr[0], ptag, 3, (sr, sr)))
                                else:
                                    for r in dr:
                                        defs.append((r, ptag, 0, FMT_QF32))
                            elif dt == "qf16":
                                for r in dr:
                                    defs.append((r, ptag, 0, FMT_QF16))
                            elif dt == "sf":
                                for r in dr:
                                    defs.append((r, ptag, 0, FMT_SF))
                            elif dt == "hf":
                                for r in dr:
                                    defs.append((r, ptag, 0, FMT_HF))
                            elif dt is None:
                                mz = re_vxor_zero.match(rhs)
                                mc = re_vcopy.match(rhs)
                                mpair = re_vpair.match(rhs)
                                mcomb = re_vcombine.match(rhs)
                                mmux = re_vmux.match(rhs)
                                if mz and mz.group(1) == mz.group(2):
                                    for r in dr:
                                        defs.append((r, ptag, 0, FMT_ZERO))
                                elif mc and len(dr) == 1:
                                    defs.append((dr[0], ptag, 1, int(mc.group(1))))
                                elif mpair and len(dr) == 2:
                                    defs.append((dr[0], ptag, 1, int(mpair.group(1))))
                                    defs.append((dr[1], ptag, 1, int(mpair.group(2))))
                                elif mcomb and len(dr) == 2:
                                    defs.append((dr[0], ptag, 1, int(mcomb.group(1))))
                                    defs.append((dr[1], ptag, 1, int(mcomb.group(2))))
                                elif mmux and len(dr) == 1:
                                    defs.append((dr[0], ptag, 2, (int(mmux.group(1)), int(mmux.group(2)))))
                                else:
                                    for r in dr:
                                        defs.append((r, ptag, 0, FMT_STD))
                            else:
                                for r in dr:
                                    defs.append((r, ptag, 0, FMT_STD))
                else:
                    rhs = sub

                if ".sf" in rhs or ".qf32" in rhs or ".qf16" in rhs or ".hf" in rhs:
                    for mu in re_use.finditer(rhs):
                        w = mu.group(2)
                        wc = 0 if w == "sf" else (1 if w == "qf32" else (2 if w == "hf" else 3))
                        for r in regs_in_tok(mu.group(1)):
                            uses.append((a, sub, r, wc))

            if not is_ret and not has_uncond_jump and idx + 1 < n:
                succ[idx].append(idx + 1)
            if pkt_el0[idx]:
                cands = [t for s_i, t in loop0_setups if s_i <= idx and t <= idx]
                if cands:
                    succ[idx].append(max(cands))
            if pkt_el1[idx]:
                cands = [t for s_i, t in loop1_setups if s_i <= idx and t <= idx]
                if cands:
                    succ[idx].append(max(cands))

            by_reg_pred: Dict[Tuple[int, str], Set[bool]] = {}
            for r, ptag, _, _ in defs:
                if ptag is not None:
                    by_reg_pred.setdefault((r, ptag[0]), set()).add(ptag[1])
            full_kill_regs = {r for (r, _pk), negs in by_reg_pred.items() if len(negs) == 2}
            parsed.append((cur_regs, uses, defs, is_call, full_kill_regs, preds_written, is_ret or has_uncond_jump))

        # Detect complementary predicate defs (`if (pK) vR = A` ... `if (!pK) vR = B`)
        # along straight-line packets with no intermediate branch target, jump, call, or write to pK.
        comp_kill_at: List[List[Tuple[int, int, int, object]]] = [[] for _ in range(n)]
        for i in range(n):
            _, _, defs_i, is_call_i, _, _, is_term_i = parsed[i]
            if is_call_i or is_term_i:
                continue
            cond_i: Dict[Tuple[int, str, bool], Tuple[int, object]] = {
                (r, ptag[0], ptag[1]): (kind, arg)
                for r, ptag, kind, arg in defs_i
                if ptag is not None
            }
            if not cond_i:
                continue
            for j in range(i + 1, n):
                if has_jump_target[j]:
                    break
                _, _, defs_j, is_call_j, _, pw_j, is_term_j = parsed[j]
                if is_call_j:
                    break
                for r, ptag, kind, arg in defs_j:
                    if ptag is not None:
                        opp = (r, ptag[0], not ptag[1])
                        if opp in cond_i:
                            skind, sarg = cond_i[opp]
                            comp_kill_at[j].append((r, i, skind, sarg))
                for pk in pw_j:
                    for k in [k for k in cond_i if k[1] == pk]:
                        del cond_i[k]
                if not cond_i or is_term_j:
                    break

        has_qf_def = any(
            (kind == 0 and val in (FMT_QF32, FMT_QF16)) or kind == 3
            for _, _, defs, _, _, _, _ in parsed
            for _, _, kind, val in defs
        )
        if not has_qf_def:
            continue

        def eval_def(st: List[int], cur_regs: Set[int], kind: int, val: object) -> int:
            if kind == 0:
                return int(val)  # type: ignore[arg-type]
            if kind == 1:
                sr = int(val)  # type: ignore[arg-type]
                return FMT_STD if sr in cur_regs else st[sr]
            if kind == 2:
                r1, r2 = val  # type: ignore[misc]
                f1 = FMT_STD if r1 in cur_regs else st[r1]
                f2 = FMT_STD if r2 in cur_regs else st[r2]
                return f1 | f2
            # kind == 3: vadd/vsub(v1.sf, v2.sf) -> FMT_ZERO if both exact zero, else FMT_QF32
            r1, r2 = val  # type: ignore[misc]
            f1 = FMT_STD if r1 in cur_regs else st[r1]
            f2 = FMT_STD if r2 in cur_regs else st[r2]
            return FMT_ZERO if (f1 == FMT_ZERO and f2 == FMT_ZERO) else FMT_QF32

        in_state: List[Optional[List[int]]] = [None] * n
        in_state[0] = [FMT_STD] * 32
        wl: deque[int] = deque([0])
        in_wl: Set[int] = {0}

        while wl:
            idx = wl.popleft()
            in_wl.discard(idx)
            st = in_state[idx]
            assert st is not None
            cur_regs, _, defs, is_call, full_kill_regs, _, _ = parsed[idx]
            if is_call:
                st_out = [FMT_STD] * 32
            elif not defs and not comp_kill_at[idx]:
                st_out = st
            else:
                st_out = st[:]
                for r in full_kill_regs:
                    st_out[r] = 0
                for r, src_i, skind, sarg in comp_kill_at[idx]:
                    src_st = in_state[src_i]
                    if src_st is not None:
                        st_out[r] = eval_def(src_st, parsed[src_i][0], skind, sarg)
                for r, ptag, kind, val in defs:
                    nf = eval_def(st, cur_regs, kind, val)
                    if ptag is not None:
                        st_out[r] |= nf
                    else:
                        st_out[r] = nf
            for s in succ[idx]:
                dst = in_state[s]
                if dst is None:
                    in_state[s] = st_out[:]
                    wl.append(s)
                    in_wl.add(s)
                else:
                    changed = False
                    for r in range(32):
                        nv = dst[r] | st_out[r]
                        if nv != dst[r]:
                            dst[r] = nv
                            changed = True
                    if changed and s not in in_wl:
                        wl.append(s)
                        in_wl.add(s)

        seen_fn: Set[Tuple[int, str, str]] = set()
        for idx in range(n):
            st = in_state[idx]
            if st is None:
                continue
            cur_regs, uses, _, _, _, _, _ = parsed[idx]
            for a, sub, r, wc in uses:
                rf = FMT_STD if r in cur_regs else st[r]
                kind_str: Optional[str] = None
                if wc == 0 and (rf & (FMT_QF32 | FMT_QF16)):
                    kind_str = "QF_USED_AS_SF"
                elif wc == 2 and (rf & (FMT_QF16 | FMT_QF32)):
                    kind_str = "QF_USED_AS_HF"
                elif wc == 1 and (rf & (FMT_SF | FMT_HF | FMT_QF16)):
                    kind_str = "SF_USED_AS_QF32"
                elif wc == 3 and (rf & (FMT_HF | FMT_SF | FMT_QF32)):
                    kind_str = "HF_USED_AS_QF16"
                if kind_str is not None:
                    key = (a, kind_str, f"v{r}")
                    if key not in seen_fn:
                        seen_fn.add(key)
                        hits.append((fn, hex(a), kind_str, f"v{r}", sub))

    return hits


# ---------------------------------------------------------------------------
# Objdump Discovery & Drivers
# ---------------------------------------------------------------------------

def discover_objdump(explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        return explicit if os.path.isfile(explicit) and os.access(explicit, os.X_OK) else None

    candidates: List[str] = []
    tools_root = os.environ.get("HEXAGON_TOOLS_ROOT")
    if tools_root:
        candidates.append(os.path.join(tools_root, "Tools", "bin", "hexagon-llvm-objdump"))
    sdk_root = os.environ.get("HEXAGON_SDK_ROOT")
    if sdk_root:
        tdir = Path(sdk_root) / "tools" / "HEXAGON_Tools"
        if tdir.is_dir():
            for ver in sorted(tdir.iterdir(), reverse=True):
                candidates.append(str(ver / "Tools" / "bin" / "hexagon-llvm-objdump"))
    home_hex = Path.home() / "env" / "hexagon"
    if home_hex.is_dir():
        for sdk in sorted(home_hex.iterdir(), reverse=True):
            tdir = sdk / "tools" / "HEXAGON_Tools"
            if tdir.is_dir():
                for ver in sorted(tdir.iterdir(), reverse=True):
                    candidates.append(str(ver / "Tools" / "bin" / "hexagon-llvm-objdump"))

    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand

    for name in ("hexagon-llvm-objdump", "llvm-objdump", "llvm-objdump-21", "llvm-objdump-20", "llvm-objdump-19", "llvm-objdump-18"):
        found = shutil.which(name)
        if found:
            return found
    for ver in (21, 20, 19, 18):
        cand = f"/usr/lib/llvm-{ver}/bin/llvm-objdump"
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _discover_llvm_mc(objdump_bin: str) -> Optional[str]:
    cand = os.path.join(os.path.dirname(objdump_bin), "llvm-mc")
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    for name in ("llvm-mc", "llvm-mc-21", "llvm-mc-20", "llvm-mc-19", "llvm-mc-18"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _disassemble_elf_with_fallback(
    elf_path: Path,
    objdump_bin: str,
) -> Tuple[List[str], List[Tuple[str, List[List[Tuple[int, str]]]]]]:
    """
    Disassemble a Hexagon ELF. Uses `hexagon-llvm-objdump` directly when available.
    When falling back to stock upstream `llvm-objdump` (which tops out at v73 and
    prints `<unknown>` for v79/v81/v85 dual-HVX packets or v81+ XQF conversions),
    transparently decodes `<unknown>` packets via raw ELF `.text` words + `llvm-mc`.
    """
    is_hex_objdump = os.path.basename(objdump_bin).startswith("hexagon-")
    cmd = [objdump_bin, "-d", "--no-show-raw-insn"]
    if not is_hex_objdump:
        cmd.extend(["--mcpu=hexagonv73", "--mattr=+hvxv73,+hvx-length128b"])
    cmd.append(str(elf_path))

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"{objdump_bin} failed on {elf_path} (rc={proc.returncode}): {proc.stderr.strip()}")

    lines = proc.stdout.splitlines()
    if is_hex_objdump or "<unknown>" not in proc.stdout:
        return lines, parse_disasm_functions(lines)

    readelf_bin = shutil.which("readelf")
    llvm_mc_bin = _discover_llvm_mc(objdump_bin)
    if not readelf_bin or not llvm_mc_bin:
        return lines, parse_disasm_functions(lines)

    # Extract .text bytes and FUNC symbols from ELF
    sec = subprocess.check_output([readelf_bin, "-SW", str(elf_path)], text=True, errors="replace")
    text_va = text_off = text_sz = None
    for sline in sec.splitlines():
        if " .text " in sline:
            parts = sline.split()
            idx = parts.index(".text")
            text_va = int(parts[idx + 2], 16)
            text_off = int(parts[idx + 3], 16)
            text_sz = int(parts[idx + 4], 16)
            break
    if text_va is None or text_off is None or text_sz is None:
        return lines, parse_disasm_functions(lines)

    syms = subprocess.check_output([readelf_bin, "-sW", str(elf_path)], text=True, errors="replace")
    elf_funcs: List[Tuple[int, int, str]] = []
    for sline in syms.splitlines():
        parts = sline.split()
        if len(parts) >= 8 and parts[3] == "FUNC":
            va = int(parts[1], 16)
            sz = int(parts[2], 0)
            name = parts[7]
            if sz > 0 and text_va <= va < text_va + text_sz:
                elf_funcs.append((va, sz, name))
    elf_funcs.sort()
    uniq_funcs: List[Tuple[int, int, str]] = []
    seen_va: Set[int] = set()
    for va, sz, name in elf_funcs:
        if va not in seen_va:
            seen_va.add(va)
            uniq_funcs.append((va, sz, name))

    with open(elf_path, "rb") as f:
        f.seek(text_off)
        text_bytes = f.read(text_sz)

    # Index already-valid packets from llvm-objdump
    valid_pkts: Dict[int, List[Tuple[int, str]]] = {}
    for _, pkts in parse_disasm_functions(lines):
        for pkt in pkts:
            if not any("<unknown>" in asm for _, asm in pkt):
                valid_pkts[pkt[0][0]] = pkt

    # Group raw words into packets and collect words/pairs needing fallback decoding
    fn_pkts_raw: Dict[int, List[List[Tuple[int, int, int]]]] = {}
    need_single: Set[int] = set()
    need_ext_pair: Set[Tuple[int, int]] = set()
    for va, sz, _ in uniq_funcs:
        off = va - text_va
        words = struct.unpack_from(f"<{sz // 4}I", text_bytes, off)
        pkts_r: List[List[Tuple[int, int, int]]] = []
        pkt_r: List[Tuple[int, int, int]] = []
        for i, w in enumerate(words):
            a = va + 4 * i
            p = (w >> 14) & 3
            pkt_r.append((a, w, p))
            if p == 3 or p == 0:
                if pkt_r[0][0] not in valid_pkts:
                    k = 0
                    while k < len(pkt_r):
                        pw = pkt_r[k][1]
                        if (pw >> 28) == 0 and k + 1 < len(pkt_r):
                            need_ext_pair.add(((pw & ~0xC000) | 0x4000, (pkt_r[k + 1][1] & ~0xC000) | 0xC000))
                            k += 2
                        else:
                            need_single.add((pw & ~0xC000) | 0xC000)
                            k += 1
                pkts_r.append(pkt_r)
                pkt_r = []
        if pkt_r:
            pkts_r.append(pkt_r)
        fn_pkts_raw[va] = pkts_r

    word_asm: Dict[int, str] = {}
    to_mc_single: List[int] = []
    for w in sorted(need_single):
        op = w & ~0xC000
        if (w >> 28) == 0:
            word_asm[w] = "immext"
        elif (op & 0xFFFFE0E0) == 0x1E0D20C0:
            word_asm[w] = f"v{w & 0x1F}.qf32 = v{(w >> 8) & 0x1F}.sf"
        elif (op & 0xFFFFE0E0) == 0x1E0C2080:
            word_asm[w] = f"v{w & 0x1F}.qf16 = v{(w >> 8) & 0x1F}.hf"
        elif (op & 0xFFFFE0E0) == 0x1E0E2000:
            word_asm[w] = f"v{w & 0x1F}.qf32 = vfneg(v{(w >> 8) & 0x1F}.sf)"
        elif (op & 0xFE000000) == 0x28000000 and ((w >> 21) & 1):
            word_asm[w] = "vmem_store_raw"
        elif w == 0x7F00C000:
            word_asm[w] = "nop"
        else:
            to_mc_single.append(w)

    def _run_mc_items(items: List[Tuple[int, ...]]) -> Dict[Tuple[int, ...], str]:
        if not items:
            return {}
        mc_lines: List[str] = []
        item_pcs: List[int] = []
        cur_pc = 0
        for tup in items:
            item_pcs.append(cur_pc)
            for w in tup:
                mc_lines.append(" ".join(f"0x{x:02x}" for x in w.to_bytes(4, "little")))
                cur_pc += 4
            mc_lines.append("0x00 0xc0 0x00 0x7f")
            cur_pc += 4
        mp = subprocess.run(
            [llvm_mc_bin, "-disassemble", "-triple=hexagon", "-mcpu=hexagonv73", "-mattr=+hvxv73,+hvx-length128b"],
            input="\n".join(mc_lines) + "\n",
            text=True,
            capture_output=True,
        )
        mc_pkts: List[str] = []
        cur: List[str] = []
        for l in mp.stdout.splitlines():
            ls = l.strip()
            if ls == "{":
                cur = []
            elif ls == "}":
                mc_pkts.append(" ; ".join(cur))
                cur = []
            elif ls and ls != ".text":
                cur.append(ls)
        out_map: Dict[Tuple[int, ...], str] = {}
        idx = 0
        for tup, spc in zip(items, item_pcs):
            if idx < len(mc_pkts) and mc_pkts[idx] == "nop":
                out_map[tup] = "raw_unknown"
                idx += 1
            elif idx + 1 < len(mc_pkts) and mc_pkts[idx + 1] == "nop":
                txt = mc_pkts[idx]
                if "jump" in txt or "loop" in txt:
                    def _strip_spc(m: re.Match[str], base_spc: int = spc) -> str:
                        val = int(m.group(2), 16)
                        rel = (val - base_spc) & 0xFFFFFFFF
                        return f"{m.group(1)}0x{rel:x}"

                    txt = re.sub(r"(\bjump(?::n?t)?\s+)0x([0-9a-fA-F]+)", _strip_spc, txt)
                    txt = re.sub(r"(\bloop[01]\(\s*)0x([0-9a-fA-F]+)", _strip_spc, txt)
                out_map[tup] = txt
                idx += 2
            else:
                out_map[tup] = "raw_unknown"
                while idx < len(mc_pkts) and mc_pkts[idx] != "nop":
                    idx += 1
                if idx < len(mc_pkts):
                    idx += 1
        return out_map

    for (w,), txt in _run_mc_items([(w,) for w in to_mc_single]).items():
        word_asm[w] = txt
    pair_asm = _run_mc_items(sorted(need_ext_pair))

    parsed_out: List[Tuple[str, List[List[Tuple[int, str]]]]] = []
    for va, _, name in uniq_funcs:
        fn_pkts: List[List[Tuple[int, str]]] = []
        for pkt_r in fn_pkts_raw[va]:
            p0 = pkt_r[0][0]
            if p0 in valid_pkts:
                fn_pkts.append(valid_pkts[p0])
                continue
            el0 = len(pkt_r) >= 2 and pkt_r[0][2] == 2
            el1 = len(pkt_r) >= 3 and pkt_r[1][2] == 2
            suffix = (" :endloop0" if el0 else "") + (" :endloop1" if el1 else "")
            entries: List[Tuple[int, str]] = []
            k = 0
            while k < len(pkt_r):
                a, w, _ = pkt_r[k]
                if (w >> 28) == 0 and k + 1 < len(pkt_r):
                    key = ((w & ~0xC000) | 0x4000, (pkt_r[k + 1][1] & ~0xC000) | 0xC000)
                    txt = pair_asm.get(key, "raw_unknown")
                    k += 2
                else:
                    wn = (w & ~0xC000) | 0xC000
                    txt = word_asm.get(wn, "raw_unknown")
                    k += 1
                if "jump" in txt or "loop" in txt:
                    def _patch_rel(m: re.Match[str], base_pc: int = p0) -> str:
                        rel = int(m.group(2), 16)
                        if rel >= 0x80000000:
                            rel -= 0x100000000
                        return f"{m.group(1)}0x{(base_pc + rel) & 0xFFFFFFFF:x}"

                    txt = re.sub(r"(\bjump(?::n?t)?\s+)0x([0-9a-fA-F]+)", _patch_rel, txt)
                    txt = re.sub(r"(\bloop[01]\(\s*)0x([0-9a-fA-F]+)", _patch_rel, txt)
                entries.append((a, txt))
            if entries:
                entries[0] = (entries[0][0], "{ " + entries[0][1])
                entries[-1] = (entries[-1][0], entries[-1][1] + " }" + suffix)
                fn_pkts.append(entries)
        parsed_out.append((name, fn_pkts))

    return lines, parsed_out


def collect_elf_files(targets: Sequence[str]) -> List[Path]:
    out: List[Path] = []
    seen: Set[str] = set()
    for t in targets:
        p = Path(t)
        if p.is_file():
            rp = str(p.resolve())
            if rp not in seen:
                seen.add(rp)
                out.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("libggml-htp-v*.so")):
                rp = str(f.resolve())
                if rp not in seen:
                    seen.add(rp)
                    out.append(f)
    return out


def audit_src_dir(
    src_dir: Path,
    enabled_checks: Set[str],
    strict_vgather: bool = False,
    strict_fusion: bool = False,
) -> Tuple[List[Finding], Dict[str, object]]:
    findings: List[Finding] = []
    vgather_inv: List[Dict[str, object]] = []
    fusion_total = 0
    fusion_guarded = 0
    files_scanned = 0

    exts = {".c", ".h", ".cc", ".cpp", ".hpp", ".cxx", ".hxx"}
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        rel = str(path.relative_to(src_dir)).replace("\\", "/")
        try:
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        files_scanned += 1

        if "VEXTRACT_UNMASKED" in enabled_checks or "MULTI_VEXTRACT_SAME_VEC" in enabled_checks:
            findings.extend(audit_vextract_in_text(rel, raw_text, enabled_checks))

        if "VGATHER_BOUNDS" in enabled_checks and not rel.startswith("tests/"):
            comp_text = ""
            if path.suffix.lower() == ".c":
                comp_hdr = path.with_suffix(".h")
                if comp_hdr.is_file():
                    comp_text = comp_hdr.read_text(encoding="utf-8", errors="ignore")
            vg_f, vg_i = audit_vgather_in_text(rel, raw_text, comp_text, strict_vgather=strict_vgather)
            findings.extend(vg_f)
            vgather_inv.extend(vg_i)

        if "FUSION_OVERLAP" in enabled_checks and path.name in ("ggml-hexagon.cpp", "htp-fusion.cpp"):
            fu_f, fu_tot, fu_grd = audit_fusion_overlap_in_text(rel, raw_text, strict_fusion=strict_fusion)
            findings.extend(fu_f)
            fusion_total += fu_tot
            fusion_guarded += fu_grd

    stats = {
        "files_scanned": files_scanned,
        "vgather_calls": len(vgather_inv),
        "vgather_inventory": vgather_inv,
        "fusion_passes_total": fusion_total,
        "fusion_passes_guarded": fusion_guarded,
    }
    return findings, stats


def audit_single_elf(
    elf_path: Path,
    objdump_bin: str,
    enabled_checks: Set[str],
) -> Tuple[List[Finding], Dict[str, object]]:
    lines, parsed = _disassemble_elf_with_fallback(elf_path, objdump_bin)
    findings: List[Finding] = []

    if "HVX_STACK_OOB_LOAD" in enabled_checks:
        for fn, addr, insn, reason in find_hvx_stack_oob_loads(lines, parsed_funcs=parsed):
            findings.append(
                Finding(
                    check="HVX_STACK_OOB_LOAD",
                    severity="ERROR",
                    location=f"{elf_path.name}:{addr}",
                    function=fn,
                    message=f"Unbounded indexed scalar load from HVX stack spill: {reason}",
                    snippet=insn,
                )
            )

    if "USE_AFTER_DEALLOCFRAME" in enabled_checks:
        for fn, addr, reg, insn in find_use_after_deallocframe(lines, parsed_funcs=parsed):
            findings.append(
                Finding(
                    check="USE_AFTER_DEALLOCFRAME",
                    severity="ERROR",
                    location=f"{elf_path.name}:{addr}",
                    function=fn,
                    message=(
                        f"Memory access via saved stack-frame alias `{reg}` reachable after "
                        f"`deallocframe` (no-red-zone QuRT stack corruption hazard)."
                    ),
                    snippet=insn,
                )
            )

    if "XQF_FORMAT_MISMATCH" in enabled_checks:
        for fn, addr, kind, reg, insn in find_xqf_format_mismatch(lines, parsed_funcs=parsed):
            findings.append(
                Finding(
                    check="XQF_FORMAT_MISMATCH",
                    severity="ERROR",
                    location=f"{elf_path.name}:{addr}",
                    function=fn,
                    message=(
                        f"HVX XQF format mismatch ({kind}) on `{reg}`: Clang-21 "
                        f"`-enable-xqf-gen=true` / MachinePipeliner miscompilation hazard."
                    ),
                    snippet=insn,
                )
            )

    return findings, {"elf": str(elf_path), "functions_scanned": len(parsed)}


# ---------------------------------------------------------------------------
# Self-Test Suite (--self-test)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    t0 = time.monotonic()
    failures: List[str] = []

    def check(cond: bool, name: str, detail: str = "") -> None:
        if cond:
            print(f"  [PASS] {name}")
        else:
            msg = f"  [FAIL] {name}" + (f": {detail}" if detail else "")
            print(msg, file=sys.stderr)
            failures.append(msg)

    print("Running audit-htp-safety.py --self-test...")

    # 1. Positive: c23e5f9ff unmasked vextract + multi-vextract
    src_buggy_c23e = """
static uint32_t get_rows_read_index_vtcm(const void * src1, uint32_t idx, int idx_type) {
    const uint32_t off = idx * ((idx_type == 27) ? sizeof(int64_t) : sizeof(int32_t));
    const HVX_Vector v = hvx_vmem((const uint8_t *) src1 + off);
    const uint32_t lo = (uint32_t) Q6_R_vextract_VR(v, off);
    if (idx_type == 27) {
        const uint32_t hi = (uint32_t) Q6_R_vextract_VR(v, off + 4u);
        return (hi == 0u) ? lo : 0xffffffffu;
    }
    return lo;
}
"""
    f1 = audit_vextract_in_text("get-rows-ops.c", src_buggy_c23e, {"VEXTRACT_UNMASKED", "MULTI_VEXTRACT_SAME_VEC"})
    v_unm = [x for x in f1 if x.check == "VEXTRACT_UNMASKED"]
    v_mul = [x for x in f1 if x.check == "MULTI_VEXTRACT_SAME_VEC"]
    check(len(v_unm) == 2, "VEXTRACT_UNMASKED positive (c23e5f9ff unmasked off & off+4u)", f"got {len(v_unm)}")
    check(len(v_mul) == 1, "MULTI_VEXTRACT_SAME_VEC positive (c23e5f9ff dual vextract)", f"got {len(v_mul)}")

    # 2. Mixed: 41df3d708 masked lane passes VEXTRACT_UNMASKED, fails MULTI_VEXTRACT_SAME_VEC
    src_41df = """
static uint32_t get_rows_read_index_vtcm(const void * src1, uint32_t idx, int idx_type) {
    const uint32_t off  = idx * ((idx_type == 27) ? sizeof(int64_t) : sizeof(int32_t));
    const uint32_t lane = off & (VLEN - 1u);
    const HVX_Vector v  = hvx_vmem((const uint8_t *) src1 + (off & ~(VLEN - 1u)));
    const uint32_t lo = (uint32_t) Q6_R_vextract_VR(v, lane);
    if (idx_type == 27) {
        const uint32_t hi = (uint32_t) Q6_R_vextract_VR(v, (lane + 4u) & (VLEN - 1u));
        return (hi == 0u) ? lo : 0xffffffffu;
    }
    return lo;
}
"""
    f2 = audit_vextract_in_text("get-rows-ops.c", src_41df, {"VEXTRACT_UNMASKED", "MULTI_VEXTRACT_SAME_VEC"})
    check(
        len([x for x in f2 if x.check == "VEXTRACT_UNMASKED"]) == 0,
        "VEXTRACT_UNMASKED negative (41df3d708 masked lane & (lane+4u)&(VLEN-1u))",
        f"got {f2}",
    )
    check(
        len([x for x in f2 if x.check == "MULTI_VEXTRACT_SAME_VEC"]) == 1,
        "MULTI_VEXTRACT_SAME_VEC positive (41df3d708 still has 2 dynamic vextracts on `v`)",
        f"got {f2}",
    )

    # 3. Negative: vror fix + constant-offset multi-vextracts
    src_clean_vror = """
static uint32_t get_rows_read_index_vtcm(const void * src1, uint32_t idx, int idx_type) {
    const uint32_t off  = idx * ((idx_type == 27) ? sizeof(int64_t) : sizeof(int32_t));
    const uint32_t lane = off & (VLEN - 1u);
    const HVX_Vector v  = hvx_vmem((const uint8_t *) src1 + (off & ~(VLEN - 1u)));
    const uint32_t lo = (uint32_t) Q6_R_vextract_VR(v, lane);
    if (idx_type == 27) {
        const HVX_Vector v_hi = Q6_V_vror_VR(v, 4);
        const uint32_t hi = (uint32_t) Q6_R_vextract_VR(v_hi, lane);
        return (hi == 0u) ? lo : 0xffffffffu;
    }
    return lo;
}
static void extract_const_scales(HVX_Vector scale4, int32_t * scales) {
    scales[0] = Q6_R_vextract_VR(scale4, 0);
    scales[1] = Q6_R_vextract_VR(scale4, 4);
    scales[2] = Q6_R_vextract_VR(scale4, 8);
    scales[3] = Q6_R_vextract_VR(scale4, 12);
}
"""
    f3 = audit_vextract_in_text("clean.c", src_clean_vror, {"VEXTRACT_UNMASKED", "MULTI_VEXTRACT_SAME_VEC"})
    check(len(f3) == 0, "VEXTRACT clean negative (vror + constant-offset multi-extract)", f"got {f3}")

    # 4. VGATHER_BOUNDS positive & negative
    src_vg_bad = """
static void bad_gather(HVX_Vector * dst, const void * base, uint32_t mu, HVX_Vector off) {
    Q6_V_vgathermh(dst, (size_t) base, mu, off);
}
"""
    src_vg_ok = """
static void ok_gather(HVX_Vector * dst, const void * base, uint32_t mu, HVX_Vector off) {
    if (mu > 65535u) return;
    Q6_V_vgathermh(dst, (size_t) base, mu, off);
}
"""
    f4_bad, _ = audit_vgather_in_text("bad.c", src_vg_bad)
    f4_ok, _ = audit_vgather_in_text("ok.c", src_vg_ok)
    check(len(f4_bad) == 1 and f4_bad[0].severity == "ERROR", "VGATHER_BOUNDS positive (unguarded Q6_V_vgathermh)", f"got {f4_bad}")
    check(len(f4_ok) == 0, "VGATHER_BOUNDS negative (65535-guarded Q6_V_vgathermh)", f"got {f4_ok}")

    # 5. FUSION_OVERLAP positive & negative
    src_fuse = """
static bool fuse_unsafe_demo(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    prev.outputs = { cur.dst() };
    return true;
}
static bool fuse_safe_demo(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_tensors_overlap(cur.dst(), prev.src0())) return false;
    prev.outputs = { cur.dst() };
    return true;
}
"""
    f5, tot5, grd5 = audit_fusion_overlap_in_text("htp-fusion.cpp", src_fuse, strict_fusion=True)
    check(
        tot5 == 2 and grd5 == 1 and len(f5) == 1 and f5[0].function == "fuse_unsafe_demo",
        "FUSION_OVERLAP positive + negative",
        f"tot={tot5} grd={grd5} hits={f5}",
    )

    # 6. ELF HVX_STACK_OOB_LOAD positive (exact c23e5f9ff disassembly)
    asm_c23e = """
000e6dc8 <get_rows_read_index_vtcm>:
   e6dc8: { \tp0 = cmp.eq(r2,#0x1b)
   e6dcc:   \tallocframe(#0x80) }
   e6dd0: { \tr29 = and(r29,#-0x80) }
   e6dd4: { \tr2 = mux(p0,#0x3,#0x2)
   e6dd8:   \tallocframe(#0x0) }
   e6ddc: { \tr2 = asl(r1,r2)
   e6de0:   \tdeallocframe }
   e6de4: { \tr4 = add(r0,r2)
   e6de8:   \tr3 = add(r29,#0x0)
   e6dec:   \tr5 = and(r2,#-0x4) }
   e6df0: { \tv0.cur = vmem(r4+#0x0)
   e6df4:   \tvmem(r3+#0x0) = v0 }
   e6df8: { \tif (!p0) jump:nt 0xe6e18 <get_rows_read_index_vtcm+0x50>
   e6dfc:   \tr0 = memw(r3+r5<<#0x0)
   e6e00:   \tdeallocframe }
   e6e04: { \tr2 = add(r2,#0x4) }
   e6e08: { \tr2 = and(r2,#-0x4) }
   e6e0c: { \tr2 = memw(r3+r2<<#0x0) }
   e6e10: { \tp0 = cmp.eq(r2,#0x0)
   e6e14:   \tif (!p0.new) r0 = #-0x1 }
   e6e18: { \tjumpr r31 }
"""
    oob_c23e = find_hvx_stack_oob_loads(asm_c23e.splitlines())
    uad_c23e = find_use_after_deallocframe(asm_c23e.splitlines())
    check(len(oob_c23e) == 2, "ELF HVX_STACK_OOB_LOAD positive (c23e5f9ff `and(r2,#-0x4)`)", f"got {oob_c23e}")
    check(len(uad_c23e) == 1, "ELF USE_AFTER_DEALLOCFRAME positive (c23e5f9ff hoisted deallocframe)", f"got {uad_c23e}")

    # 7. ELF 41df3d708: passes HVX_STACK_OOB_LOAD (`and(r2,#0x7c)`), catches USE_AFTER_DEALLOCFRAME!
    asm_41df = """
000e6dc8 <get_rows_read_index_vtcm>:
   e6dc8: { \tp0 = cmp.eq(r2,#0x1b)
   e6dcc:   \tallocframe(#0x80) }
   e6dd0: { \tr29 = and(r29,#-0x80) }
   e6dd4: { \tr2 = mux(p0,#0x3,#0x2) }
   e6dd8: { \tr2 = asl(r1,r2)
   e6ddc:   \tallocframe(#0x0) }
   e6de0: { \tr4 = and(r2,#-0x80)
   e6de4:   \tdeallocframe }
   e6de8: { \tr3 = add(r29,#0x0)
   e6dec:   \tr5 = and(r2,#0x7c)
   e6df0:   \tr4 = add(r0,r4) }
   e6df4: { \tv0.cur = vmem(r4+#0x0)
   e6df8:   \tvmem(r3+#0x0) = v0 }
   e6dfc: { \tif (!p0) jump:nt 0xe6e1c <get_rows_read_index_vtcm+0x54>
   e6e00:   \tr0 = memw(r3+r5<<#0x0)
   e6e04:   \tdeallocframe }
   e6e08: { \tr2 = add(r2,#0x4) }
   e6e0c: { \tr2 = and(r2,#0x7c) }
   e6e10: { \tr2 = memw(r3+r2<<#0x0) }
   e6e14: { \tp0 = cmp.eq(r2,#0x0)
   e6e18:   \tif (!p0.new) r0 = #-0x1 }
   e6e1c: { \tjumpr r31 }
"""
    oob_41df = find_hvx_stack_oob_loads(asm_41df.splitlines())
    uad_41df = find_use_after_deallocframe(asm_41df.splitlines())
    check(len(oob_41df) == 0, "ELF HVX_STACK_OOB_LOAD negative (41df3d708 `and(r2,#0x7c)`)", f"got {oob_41df}")
    check(
        len(uad_41df) == 1 and uad_41df[0][1] == "0xe6e10" and uad_41df[0][2] == "r3",
        "ELF USE_AFTER_DEALLOCFRAME positive (41df3d708 `memw(r3+r2<<#0x0)` after deallocframe)",
        f"got {uad_41df}",
    )

    # 8. ELF Clean negative: vror register-only vextract + normal aligned prologue + tail-call deallocframe
    asm_clean = """
000e6dc8 <get_rows_read_index_vtcm_clean>:
   e6dc8: { \tp0 = cmp.eq(r2,#0x1b)
   e6dcc:   \tallocframe(#0x80) }
   e6dd0: { \tr29 = and(r29,#-0x80) }
   e6dd4: { \tr2 = mux(p0,#0x3,#0x2)
   e6dd8:   \tallocframe(#0x0) }
   e6ddc: { \tr2 = asl(r1,r2)
   e6de0:   \tdeallocframe }
   e6de4: { \tr4 = and(r2,#-0x80)
   e6de8:   \tr3 = add(r29,#0x0)
   e6dec:   \tr5 = and(r2,#0x7c) }
   e6df0: { \tr4 = add(r0,r4) }
   e6df4: { \tv0.cur = vmem(r4+#0x0)
   e6df8:   \tvmem(r3+#0x0) = v0 }
   e6dfc: { \tr0 = memw(r3+r5<<#0x0)
   e6e00:   \tif (!p0) jump:nt 0xe6e18 <get_rows_read_index_vtcm_clean+0x50> }
   e6e04: { \tr2 = add(r2,#0x4) }
   e6e08: { \tr2 = and(r2,#0x7c) }
   e6e0c: { \tr2 = memw(r3+r2<<#0x0) }
   e6e10: { \tp0 = cmp.eq(r2,#0x0)
   e6e14:   \tif (!p0.new) r0 = #-0x1 }
   e6e18: { \tdealloc_return }

000f0000 <tail_call_clean>:
   f0000: { \tallocframe(#0x100) }
   f0004: { \tr3 = add(r29,#0x0) }
   f0008: { \tif (p0) jump:nt 0xf0018 <tail_call_clean+0x18> }
   f000c: { \tjump 0x100000 <other_fn>
   f0010:   \tdeallocframe }
   f0018: { \tr0 = memw(r3+#0x0) }
   f001c: { \tdealloc_return }
"""
    oob_clean = find_hvx_stack_oob_loads(asm_clean.splitlines())
    uad_clean = find_use_after_deallocframe(asm_clean.splitlines())
    check(len(oob_clean) == 0, "ELF HVX_STACK_OOB_LOAD negative (clean masked + tail-call)", f"got {oob_clean}")
    check(len(uad_clean) == 0, "ELF USE_AFTER_DEALLOCFRAME negative (aligned prologue + tail-call + dealloc_return)", f"got {uad_clean}")

    # 9. P1 #4: Post-deallocframe alias bump (`r4 = add(r3,#0x4)` after deallocframe -> `memw(r4+#0x0)`)
    asm_post_dealloc_bump = """
000f1000 <post_dealloc_alias_bump>:
   f1000: { \tallocframe(#0x80) }
   f1004: { \tr3 = add(r29,#0x0) }
   f1008: { \tif (!p0) jump:nt 0xf1018 <post_dealloc_alias_bump+0x18>
   f100c:   \tdeallocframe }
   f1010: { \tr4 = add(r3,#0x4) }
   f1014: { \tr0 = memw(r4+#0x0) }
   f1018: { \tjumpr r31 }
"""
    uad_bump = find_use_after_deallocframe(asm_post_dealloc_bump.splitlines())
    check(
        len(uad_bump) == 1 and uad_bump[0][1] == "0xf1014" and uad_bump[0][2] == "r4",
        "ELF USE_AFTER_DEALLOCFRAME positive (post-dealloc alias bump r4=add(r3,#0x4))",
        f"got {uad_bump}",
    )

    # 10. P1 #5: Local init to 0 then unmasked reassignment (`off = 0; off = idx * 4;`)
    src_reassign_unmasked = """
extern "C" {
static uint32_t bad_reassign(const void * s, uint32_t idx) {
    uint32_t off = 0;
    off = idx * 4u;
    const HVX_Vector v = hvx_vmem(s);
    return (uint32_t) Q6_R_vextract_VR(v, off);
}
}
"""
    f_re = audit_vextract_in_text("reassign.c", src_reassign_unmasked, {"VEXTRACT_UNMASKED"})
    check(
        len(f_re) == 1 and f_re[0].function == "bad_reassign",
        "VEXTRACT_UNMASKED positive (init-0 then unmasked reassign inside extern \"C\")",
        f"got {f_re}",
    )

    # 11. P2 #1: Compound scalar update invalidates prior <128 bound (`r5 = and(r2,#0x7c); r5 += #0x80;`)
    asm_compound_oob = """
000f2000 <compound_update_oob>:
   f2000: { \tallocframe(#0x80) }
   f2004: { \tr3 = add(r29,#0x0)
   f2008:   \tr5 = and(r2,#0x7c) }
   f200c: { \tv0 = vmem(r0+#0x0)
   f2010:   \tvmem(r3+#0x0) = v0 }
   f2014: { \tr5 += #0x80 }
   f2018: { \tr0 = memw(r3+r5<<#0x0) }
   f201c: { \tdealloc_return }
"""
    oob_comp = find_hvx_stack_oob_loads(asm_compound_oob.splitlines())
    check(
        len(oob_comp) == 1 and oob_comp[0][1] == "0xf2018",
        "ELF HVX_STACK_OOB_LOAD positive (compound scalar update r5 += #0x80 invalidates bound)",
        f"got {oob_comp}",
    )

    # 12. P2 #2: Unrelated `& 0xffff` mask does not silence VGATHER_BOUNDS
    src_vg_mask_fp = """
static uint32_t unrelated_mask(uint32_t x) { return x & 0xffff; }
static void unguarded_gather(HVX_Vector * dst, const void * base, uint32_t mu, HVX_Vector off) {
    Q6_V_vgathermh(dst, (size_t) base, mu, off);
}
"""
    f_vg_fp, _ = audit_vgather_in_text("vg_fp.c", src_vg_mask_fp)
    check(
        len(f_vg_fp) == 1 and f_vg_fp[0].function == "unguarded_gather",
        "VGATHER_BOUNDS positive (unrelated `& 0xffff` does not silence check)",
        f"got {f_vg_fp}",
    )

    # 13. ELF XQF_FORMAT_MISMATCH positive: v79 compute_scalar_sub_f32 (r8==1 bypass feeds QF32 into vadd.sf)
    asm_xqf_sub_v79 = """
000b21dc <compute_scalar_sub_f32_v79>:
   b21dc: { \tp3 = cmp.gtu(r8,#0x1); if (!p3.new) jump:t 0xb224c <compute_scalar_sub_f32_v79+0x70>
   b21e0:   \tv3.qf32 = vsub(v25.sf,v0.sf)
   b21e4:   \tv25.cur = vmem(r10++#0x1) }
   b21ec: { \tv4.qf32 = vsub(v26.sf,v0.sf)
   b21f0:   \tv26.cur = vmem(r10++#0x1) }
   b2204: { \tv4.sf = v4.qf32 }
   b2240: { \tv29.sf = v3.qf32
   b2244:   \tv3 = v4
   b2248:   \tvmem(r28++#0x1) = v29.new }
   b224c: { \tv30 = vxor(v30,v30) }
   b2254: { \tv3.qf32 = vadd(v3.sf,v30.sf) }
   b2258: { \tv31.sf = v3.qf32
   b225c:   \tvmem(r28++#0x1) = v31.new }
   b2260: { \tjumpr r31 }
"""
    xqf_sub_v79 = find_xqf_format_mismatch(asm_xqf_sub_v79.splitlines())
    check(
        len(xqf_sub_v79) == 1 and xqf_sub_v79[0][2] == "QF_USED_AS_SF" and xqf_sub_v79[0][3] == "v3",
        "ELF XQF_FORMAT_MISMATCH positive (v79 compute_scalar_sub_f32 QF32->vadd.sf)",
        f"got {xqf_sub_v79}",
    )

    # 14. ELF XQF_FORMAT_MISMATCH positive: v81 compute_scalar_sub_f16 (r8==1 bypass feeds QF16 into v3.qf16 = v3.hf)
    asm_xqf_sub_f16_v81 = """
000b739c <compute_scalar_sub_f16_v81>:
   b739c: { \tp3 = cmp.gtu(r8,#0x1); if (!p3.new) jump:t 0xb7408 <compute_scalar_sub_f16_v81+0x6c>
   b73a0:   \tv3.qf16 = vsub(v25.hf,v0.hf)
   b73a4:   \tv25.cur = vmem(r10++#0x1) }
   b73ac: { \tv4.qf16 = vsub(v26.hf,v0.hf)
   b73b0:   \tv26.cur = vmem(r10++#0x1) }
   b73c0: { \tv4.hf = v4.qf16 }
   b73fc: { \tv29.hf = v3.qf16
   b7400:   \tv3 = v4
   b7404:   \tvmem(r28++#0x1) = v29.new }
   b7408: { \tr11 = r9
   b740c:   \tv3.qf16 = v3.hf }
   b7410: { \tv30.hf = v3.qf16
   b7414:   \tvmem(r28++#0x1) = v30.new }
   b7418: { \tjumpr r31 }
"""
    xqf_sub_f16 = find_xqf_format_mismatch(asm_xqf_sub_f16_v81.splitlines())
    check(
        len(xqf_sub_f16) == 1 and xqf_sub_f16[0][2] == "QF_USED_AS_HF" and xqf_sub_f16[0][3] == "v3",
        "ELF XQF_FORMAT_MISMATCH positive (v81 compute_scalar_sub_f16 QF16->v3.hf)",
        f"got {xqf_sub_f16}",
    )

    # 15. ELF XQF_FORMAT_MISMATCH positive: v81 cpy_thread_f32_f16_sameshape tail + hvx_geglu_quick_f32_tail double convert
    asm_xqf_tail_and_dbl = """
00111524 <cpy_tail_v81>:
  111524: { \tv1:0.qf32 = vmpy(v23.hf,v26.hf) }
  111528: { \tif (!p1) jump:nt 0x111558
  11152c:   \tv0.sf = v0.qf32
  111530:   \tv1.sf = v1.qf32 }
  111550: { \tjump 0x11155c }
  111558: { \tv1.qf32 = v0.sf }
  11155c: { \tr7 = and(r4,#0x7f)
  111560:   \tv1.qf32 = v1.sf }
  111574: { \tv25.sf = v1.qf32 }
  111578: { \tjumpr r31 }

000e9988 <geglu_dbl_conv_v81>:
   e9988: { \tv26.qf32 = v26.sf }
   e9998: { \tv26.sf = v26.qf32 }
   e99a4: { \tv26.sf = v26.qf32 }
   e99b0: { \tjumpr r31 }
"""
    xqf_td = find_xqf_format_mismatch(asm_xqf_tail_and_dbl.splitlines())
    check(
        len(xqf_td) == 2
        and any(h[0] == "cpy_tail_v81" and h[2] == "QF_USED_AS_SF" for h in xqf_td)
        and any(h[0] == "geglu_dbl_conv_v81" and h[2] == "SF_USED_AS_QF32" for h in xqf_td),
        "ELF XQF_FORMAT_MISMATCH positive (v81 cpy nloe tail + geglu double Vsf=Vqf32)",
        f"got {xqf_td}",
    )

    # 16. ELF XQF_FORMAT_MISMATCH negative: clean loop-free remainder + complementary predicates + zero-init
    asm_xqf_clean = """
000c0000 <scalar_sub_clean>:
   c0000: { \tv0 = vxor(v0,v0)
   c0004:   \tv30 = vxor(v30,v30) }
   c0008: { \tv6.qf32 = vadd(v0.sf,v30.sf) }
   c000c: { \tv6.qf16 = vadd(v6.qf16,v7.qf16) }
   c0010: { \tv3.qf32 = vsub(v25.sf,v1.sf)
   c0014:   \tv25.cur = vmem(r10++#0x1) }
   c0018: { \tv4.sf = v3.qf32
   c001c:   \tvmem(r28++#0x1) = v4.new }
   c0020: { \tif (p0) v3 = v0 }
   c0024: { \tnop }
   c0028: { \tif (!p0) v3 = v4 }
   c002c: { \tv5.qf32 = vadd(v3.sf,v1.sf) }
   c0030: { \tv5.sf = v5.qf32 }
   c0034: { \tjumpr r31 }
"""
    xqf_clean = find_xqf_format_mismatch(asm_xqf_clean.splitlines())
    check(len(xqf_clean) == 0, "ELF XQF_FORMAT_MISMATCH negative (clean sub + complementary preds + zero-init)", f"got {xqf_clean}")

    dt_ms = (time.monotonic() - t0) * 1000.0
    if failures:
        print(f"SELF-TEST FAILED: {len(failures)} failure(s) in {dt_ms:.1f} ms", file=sys.stderr)
        return 1
    print(f"SELF-TEST PASSED: all checks verified in {dt_ms:.1f} ms")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

ALL_CHECKS = {
    "VEXTRACT_UNMASKED",
    "MULTI_VEXTRACT_SAME_VEC",
    "VGATHER_BOUNDS",
    "FUSION_OVERLAP",
    "HVX_STACK_OOB_LOAD",
    "USE_AFTER_DEALLOCFRAME",
    "XQF_FORMAT_MISMATCH",
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Hexagon HTP Safety & Compiler-Bug Auditor (source + ELF disassembly)."
    )
    ap.add_argument("--src-dir", action="append", default=[], help="Source directory to audit (e.g. ggml/src/ggml-hexagon)")
    ap.add_argument("--elf", nargs="+", default=[], help="Hexagon ELF file(s) or directories containing libggml-htp-v*.so")
    ap.add_argument("--objdump", default=None, help="Path to hexagon-llvm-objdump or llvm-objdump")
    ap.add_argument("--checks", default=None, help="Comma-separated subset of checks to run")
    ap.add_argument("--strict-warn", action="store_true", help="Exit non-zero on WARN findings as well as ERROR")
    ap.add_argument("--strict-vgather", action="store_true", help="Treat all unguarded VGATHER_BOUNDS as ERROR")
    ap.add_argument("--strict-fusion", action="store_true", help="Treat missing FUSION_OVERLAP checks as ERROR")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel threads for ELF disassembly (default: 4)")
    ap.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.src_dir and not args.elf:
        ap.error("Specify at least one of --src-dir, --elf, or --self-test")

    if args.checks:
        enabled = {c.strip().upper() for c in args.checks.split(",") if c.strip()}
        unknown = enabled - ALL_CHECKS
        if unknown:
            ap.error(f"Unknown check(s): {', '.join(sorted(unknown))}. Valid: {', '.join(sorted(ALL_CHECKS))}")
    else:
        enabled = set(ALL_CHECKS)

    t0 = time.monotonic()
    findings: List[Finding] = []
    src_stats: List[Dict[str, object]] = []
    elf_stats: List[Dict[str, object]] = []

    for sd in args.src_dir:
        p = Path(sd)
        if not p.is_dir():
            print(f"ERROR: --src-dir does not exist: {sd}", file=sys.stderr)
            return 2
        f_list, st = audit_src_dir(
            p,
            enabled,
            strict_vgather=args.strict_vgather,
            strict_fusion=args.strict_fusion,
        )
        findings.extend(f_list)
        st["src_dir"] = str(p)
        src_stats.append(st)

    if args.elf:
        elf_files = collect_elf_files(args.elf)
        if not elf_files:
            print(f"ERROR: no ELF files found in {args.elf}", file=sys.stderr)
            return 2
        objdump_bin = discover_objdump(args.objdump)
        if not objdump_bin:
            print(
                "ERROR: hexagon-llvm-objdump / llvm-objdump not found. "
                "Set HEXAGON_TOOLS_ROOT, HEXAGON_SDK_ROOT, PATH, or pass --objdump.",
                file=sys.stderr,
            )
            return 2
        workers = max(1, min(args.jobs, len(elf_files)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(audit_single_elf, ef, objdump_bin, enabled) for ef in elf_files]
            for fut in futs:
                f_list, st = fut.result()
                findings.extend(f_list)
                elf_stats.append(st)

    elapsed = time.monotonic() - t0
    errors = [f for f in findings if f.severity == "ERROR"]
    warns = [f for f in findings if f.severity == "WARN"]
    failed = bool(errors) or (args.strict_warn and bool(warns))

    if args.json:
        payload = {
            "verdict": "FAIL" if failed else ("PASS_WITH_WARNINGS" if warns else "PASS"),
            "elapsed_sec": round(elapsed, 3),
            "error_count": len(errors),
            "warn_count": len(warns),
            "src_stats": src_stats,
            "elf_stats": elf_stats,
            "findings": [asdict(f) for f in findings],
        }
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print("=== Hexagon HTP Safety & Compiler-Bug Audit ===")
        for st in src_stats:
            print(
                f"  SRC: {st['src_dir']} | files={st['files_scanned']} "
                f"| vgather_calls={st['vgather_calls']} "
                f"| fusion_overlap={st['fusion_passes_guarded']}/{st['fusion_passes_total']}"
            )
        for st in elf_stats:
            print(f"  ELF: {st['elf']} | functions={st['functions_scanned']}")
        print(f"  Result: {len(errors)} ERROR(s), {len(warns)} WARN(s) in {elapsed:.2f}s")
        if findings:
            print("")
            for f in findings:
                print(f"  [{f.severity}] [{f.check}] {f.location} ({f.function}): {f.message}")
                if f.snippet:
                    print(f"      > {f.snippet}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
