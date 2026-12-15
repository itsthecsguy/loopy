#!/usr/bin/env python3
"""pdl_sass_scan.py <obj_dir>... [--arch <arch>] [--summary] [--suspects]

Checks the PDL load rule (common.cuh, next to LOOPY_PDL_ENTRY) in the built CUDA objects.
For every kernel whose SASS contains ACQBULK (griddepcontrol.wait) it lists the global loads by
source line (nvdisasm -gi line info, innermost frame inside the kernels dir) and by kind:

  NC     LDG...CONSTANT (ld.global.nc, __ldg or const __restrict__): allowed for weights only
  CA     LDG...STRONG.SM (ld.global.ca, __ldca, loopy_ld_act): L1-cached, coherent after the wait
  CG     LDG...STRONG.GPU (ld.global.cg, __ldcg): L2 only
  LD     plain LDG (ld.global, a weak load the compiler did not mark read-only)
  GEN    generic LD (ld with no state space, a weak load), never non-coherent

and whether each load comes before (pre) or after (post) the ACQBULK in program order.

--arch      restrict the scan to cubins matching a target SM arch (e.g. sm_120 or 120).
--summary   one line per kernel: post-wait counts of NC / CA / CG / LD / GEN and pre-wait loads.
--suspects  only post-wait NC loads and pre-wait loads whose source line does not name a known
            weight or immutable table (WEIGHT_RE below). Exits 1 if there are any, so a new
            kernel that reads an activation through __ldg shows up. Review hits by hand: the
            regex is a name heuristic. Exits 2 for missing input, missing PDL kernels or tool errors.

Run on the box: obj dir is target/release/build/loopy-cuda-*/out. Needs cuobjdump and nvdisasm
(NVDISASM=... if nvdisasm is not on PATH).
"""
import argparse
import collections
import glob
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

# Source-line names of weights and immutable tables in the PDL kernels. The IMRoPE lines are the
# sincosf Payne-Hanek table (__cudart_i2opi_f) and the embed lines read the Q8_0 embedding.
WEIGHT_RE = re.compile(
    r"r_qs|r_sc|__ldg\(&wq\[|w_scales|__ldg\(&w4\[|__ldg\(&w8\[|w_qs|conv_w|_norm\[|ssm_a|dt_bias"
    r"|nk_ptr|nq_ptr|nc_ptr|mult\[|vocab\[|offs\[|_dm\[|dm\[|d_arr\[|scales\[|w_u2|embd_|qp\[sub\]"
    r"|sh_gate_inp|ws\[|w4\[|w8\[|w8_0\[|w_bf16|r_qs0|r_sc0|g_qs|g_sc|u_qs|u_sc|w_reg|pw\[|pq\[|pd\["
    r"|body\(b\)|qwen4_moe_dot_row_warp|qwen4_dot2_q8_row_warp|halfwarp|apply_qwen4_partial_imrope"
    r"|sc_dm|scdm|qwen4_ldg256|kQwen4ImropeInvFreq1e7|qwen4_moe_down_routed_px_acc|qwen4_moe_down_routed_t2_px_acc|qwen4_moe_gate_up_q4_k_nb8_ldg256|qwen4_moe_down_q4_k_direct_ldg256|qwen4_moe_gate_up_q4_k_nb8_direct_ldg256"
    r"|q4_qs\[|q5_qs\[|q5_qh\[|q8_wq\[|sh_sc\[|sh_w2\["
    # Inkling 2 kernels route every weight and constant-table load through ink2_ldw / ink2b_ldw / pf_ldw.
    r"|ink2_ldw|ink2b_ldw|ink2b_embed_val|pf_ldw|ink2_unit_load|ink2_row_acc|ink2_embed_val|pf_embed_val|bgemm_body|ink2_topk_cta"
    # Decode units: ink2_unit_raw and ink2_rows_acc load weight units, ink2_row_f and ink2_ctrl_w
    # F32 or BF16 matrix rows, and the mix helpers only take the column query and gamma by NC.
    r"|ink2_unit_raw|ink2_rows_acc|ink2_row_f\(|ink2_ctrl_w\(|ink2_mix_prep\(|ink2_mix_col_body\b"
    # DSpark drafter helpers only load immutable drafter weights and trig tables through __ldg.
    r"|ds_ldw|ds_elem|ds_row_dot|ds_unit_load|ds_rope_pair"
    # The 256-bit inline PTX reader is called on rows of mat.qs (Q8, NVFP4 and BF16).
    r"|ds_ldg256_u4x2\(rq \+"
)


def disassemble(tool, cubin):
    """Stream one function at a time, keeping only loads and the wait instruction."""
    loc_re = re.compile(r'File "([^"]+)", line (\d+)')
    func_re = re.compile(r"\s*\.text\.(\S+):")
    pc_re = re.compile(r"/\*[0-9a-fA-F]{4,}\*/")
    func = None
    has_target = False
    has_code = False
    cur = ()
    in_loc = False
    ins = []
    cmd = [tool, "-gi", str(cubin)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            if func is None:
                has_target |= line.lstrip().startswith(".target")
                has_code |= ".text." in line
            m = func_re.match(line) if ".text." in line else None
            if m:
                if func is not None:
                    yield func, ins
                func = m.group(1)
                ins, cur, in_loc = [], (), False
                continue
            if "//## File" in line:
                if not in_loc:
                    cur = ()
                    in_loc = True
                for path, number in loc_re.findall(line):
                    # Windows paths in nvdisasm use escaped backslashes.
                    item = (path.replace("\\\\", "/").replace("\\", "/"), int(number))
                    if item not in cur:
                        cur += (item,)
                continue
            if func and "/*" in line and pc_re.search(line):
                in_loc = False
                if "ACQBULK" in line or "LDG" in line or "LD." in line:
                    ins.append((pc_re.sub("", line).strip(), cur))
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    if func is None:
        # A host-only translation unit such as cuda_api.cu can still embed
        # a CUDA ELF containing debug sections and no device instructions.
        if has_target and not has_code:
            return
        raise ValueError(f"No functions found in {cubin.name}")
    yield func, ins


def object_dirs(patterns):
    # Shells vary in whether they expand the documented loopy-cuda-*/out path.
    seen = set()
    for pattern in patterns:
        paths = [pattern] if Path(pattern).is_dir() else sorted(glob.glob(pattern))
        if not paths:
            raise ValueError(f"No matching CUDA object directory: {pattern}")
        for path in paths:
            objdir = Path(path).resolve()
            if objdir not in seen:
                seen.add(objdir)
                yield objdir


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("objdir", nargs="+", help="CUDA object directory or wildcard")
    parser.add_argument("--arch", help="target such as sm_120, 120 or sm_120a")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--suspects", action="store_true")
    args = parser.parse_args()
    arch_filters = None
    if args.arch is not None:
        arch = args.arch.strip().removeprefix("sm_")
        if not re.fullmatch(r"[0-9]+[af]?", arch):
            parser.error(f"invalid architecture {args.arch!r}")
        arch_filters = (f".sm_{arch}.cubin",)
        if arch.isdigit():
            arch_filters += (f".sm_{arch}a.cubin",)
    nvd = os.environ.get("NVDISASM", "nvdisasm")
    try:
        count = 0
        for objdir in object_dirs(args.objdir):
            with tempfile.TemporaryDirectory() as tmp:
                count += scan(objdir, Path(tmp), arch_filters, nvd, args.summary, args.suspects)
        if count:
            sys.exit(1)
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        print(f"CUDA inspection failed: {err}", file=sys.stderr)
        sys.exit(2)


def scan(objdir, tmp, arch_filters, nvd, summary, suspects):
    src_cache = {}

    def src_line(path, n):
        if path not in src_cache:
            try:
                src_cache[path] = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                src_cache[path] = []
        lines = src_cache[path]
        return lines[n - 1].strip()[:110] if 0 < n <= len(lines) else ""

    n_bad = 0
    n_cubins = 0
    n_pdl = 0
    objects = sorted([*objdir.glob("*.cu.o"), *objdir.glob("*.cu.obj")])
    if not objects:
        raise ValueError(f"No CUDA objects found in {objdir}")
    for obj in objects:
        base = obj.name
        d = tmp / base
        d.mkdir()
        subprocess.run(["cuobjdump", "-xelf", "all", str(obj.resolve())],
                       cwd=d, stdout=subprocess.DEVNULL, check=True)
        for cubin in sorted(d.glob("*.cubin")):
            cubin_name = cubin.name
            if arch_filters and not cubin_name.endswith(arch_filters):
                continue
            n_cubins += 1
            for f, ins in disassemble(nvd, cubin):
                if not any("ACQBULK" in i for i, _ in ins):
                    continue
                n_pdl += 1
                seen = False
                c = collections.Counter()
                for i, src in ins:
                    if "ACQBULK" in i:
                        seen = True
                    m = re.search(r"\b(LDG\S*|LD\.\S*)", i)
                    if not m:
                        continue
                    op = m.group(1)
                    if op.startswith("LD."):
                        kind = "GEN"
                    elif "CONSTANT" in op:
                        kind = "NC"
                    elif "STRONG.SM" in op:
                        kind = "CA"
                    elif "STRONG" in op:
                        kind = "CG"
                    else:
                        kind = "LD"
                    own = tuple((p, n) for p, n in src if "/kernels/" in p)
                    stack = own if own else (src[:1] if src else ())
                    c[(stack, kind, "post" if seen else "pre", op)] += 1
                if summary:
                    k = collections.Counter()
                    for (_, kind, ph, _), n in c.items():
                        k[kind if ph == "post" else "pre"] += n
                    print(f"{base:16s} {cubin_name:22s} {f[:90]:90s} post NC={k['NC']:4d} CA={k['CA']:4d} CG={k['CG']:4d} LD={k['LD']:4d} GEN={k['GEN']:4d} pre={k['pre']}")
                    if not suspects:
                        continue
                rows = []
                for (stack, kind, ph, op), n in sorted(c.items(), key=lambda kv: (kv[0][0][0] if kv[0][0] else ("", 0), kv[0][1])):
                    if suspects:
                        if not ((kind == "NC" and ph == "post") or ph == "pre") or any(WEIGHT_RE.search(src_line(p, n)) for p, n in stack):
                            continue
                        n_bad += n
                    disp = stack[1] if len(stack) >= 2 and "return __ldg" in src_line(*stack[0]) else (stack[0] if stack else None)
                    text = src_line(*disp) if disp else ""
                    where = f"{os.path.basename(disp[0])}:{disp[1]}" if disp else "?"
                    rows.append(f"   {kind} {ph:4s} {op:22s} x{n:<3d} {where:22s} | {text}")
                if rows or not suspects:
                    print(f"## {base} [{cubin_name}] {f}")
                    print("\n".join(rows))
    if not n_cubins:
        raise ValueError("No matching CUDA binaries found, check the selected architecture")
    if suspects and not n_pdl:
        raise ValueError("No PDL kernels to inspect in the selected binaries")
    if suspects:
        print(f"checked {n_pdl} PDL kernels in {n_cubins} binaries")
        print(f"suspect loads: {n_bad}")
    return n_bad


if __name__ == "__main__":
    main()
