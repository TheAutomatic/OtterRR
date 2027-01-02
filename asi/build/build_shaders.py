#!/usr/bin/env python3
# Compiles RUNTIME_SPVS and LITE_SPVS (reading gpu/shaders.list + gpu/CMakeLists.txt + gpu/fastmode.cmake) into the target directory.
import argparse
import concurrent.futures
import glob
import os
import re
import subprocess
import sys


def _resolve_jobs(cli_jobs):
    if cli_jobs is not None:
        return cli_jobs
    env_val = os.environ.get("OPENRR_BUILD_JOBS", "").strip()
    if env_val:
        try:
            n = int(env_val)
            if n >= 1:
                return n
        except ValueError:
            pass
    return os.cpu_count() or 1


def parse_fastmode(cmake_path):
    lt_defs = {}
    text = open(cmake_path, "r", encoding="utf-8").read()
    for m in re.finditer(r"set\(\s*((?:LT|LX|HFA)_DEFS_[A-Za-z0-9_]+)\s+([^)]+)\)", text):
        key = m.group(1)
        defs = m.group(2).split()
        lt_defs[key] = defs
    return lt_defs


def parse_shader_lists(gpu_dir):
    list_path = os.path.join(gpu_dir, "shaders.list")
    cmake_path = os.path.join(gpu_dir, "CMakeLists.txt")
    if not os.path.isfile(list_path):
        raise RuntimeError(f"missing shader list file: {list_path}")
    plain_from_list = []
    for line in open(list_path, "r", encoding="utf-8"):
        s = line.strip()
        if s and not s.startswith("#"):
            plain_from_list.append(s)
    if not plain_from_list:
        raise RuntimeError(f"empty shader list in {list_path}")

    cmake_text = open(cmake_path, "r", encoding="utf-8").read()
    m_flow = re.search(r"set\(\s*FLOW_KERNELS\s+([^)]+)\)", cmake_text, re.DOTALL)
    if not m_flow:
        raise RuntimeError(f"FLOW_KERNELS not found in {cmake_path}")
    flow_kernels = m_flow.group(1).split()

    # If CMakeLists.txt also lists explicit foreach(n ...) shaders instead of PLAIN_RUNTIME_SHADERS, enforce consistency.
    m_foreach = re.search(r"foreach\(\s*n\s+([^)]+)\)\s*list\(\s*APPEND\s+RUNTIME_SPVS", cmake_text, re.DOTALL)
    if m_foreach:
        tokens = m_foreach.group(1).split()
        if tokens != ["${PLAIN_RUNTIME_SHADERS}"]:
            if set(tokens) != set(plain_from_list):
                raise RuntimeError(f"shader list mismatch between {list_path} ({plain_from_list}) and {cmake_path} ({tokens})")

    for name in plain_from_list:
        comp_path = os.path.join(gpu_dir, "shaders", f"{name}.comp")
        if not os.path.isfile(comp_path):
            raise RuntimeError(f"shader listed in {list_path} does not exist: {comp_path}")

    return set(plain_from_list), flow_kernels


def main():
    ap = argparse.ArgumentParser(
        usage="build_shaders.py <glslangValidator> <gpu_dir> <out_shaders_dir> [--gfx11] [--jobs N]"
    )
    ap.add_argument("glslang")
    ap.add_argument("gpu_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--gfx11", action="store_true")
    ap.add_argument("--jobs", "-j", type=int, default=None)
    ns = ap.parse_args()
    if ns.jobs is not None and ns.jobs < 1:
        ap.error("--jobs must be >= 1")
    job_limit = _resolve_jobs(ns.jobs)

    glslang, gpu_dir, out_dir = ns.glslang, ns.gpu_dir, ns.out_dir
    gfx11 = ns.gfx11
    os.makedirs(out_dir, exist_ok=True)

    shaders_dir = os.path.join(gpu_dir, "shaders")
    inc_dir = os.path.join(shaders_dir, "include")
    w64_dir = os.path.join(shaders_dir, "w64")
    w64_stages_dir = os.path.join(w64_dir, "stages")
    fm_defs = parse_fastmode(os.path.join(gpu_dir, "fastmode.cmake"))
    lt_defs = {k[len("LT_DEFS_"):]: list(v) for k, v in fm_defs.items() if k.startswith("LT_DEFS_")}
    lx_defs = {k[len("LX_DEFS_"):]: list(v) for k, v in fm_defs.items() if k.startswith("LX_DEFS_")}
    hfa_defs = {k[len("HFA_DEFS_"):]: list(v) for k, v in fm_defs.items() if k.startswith("HFA_DEFS_")}
    glsl_extra = []
    if gfx11:
        glsl_extra = ["-DONR_GFX11=1", "-DFP8QV=0", "-DSPLIT_C=128"]
        strip_defs = {"LT_UP8=1", "LT_MI8=1", "LT_MLP8=1", "LT_MRG8=1", "LT_EMB8=1",
                      "LT_QV8=1", "LT_DFN8=1", "LT_E8RAW=1", "LT_VO8=1", "LT_W1A8=1", "LT_PV8=1", "FP8QV=1",
                      "LT_W2_QK8=1", "LT_W2_SYM=2", "LT_W2_WOUT8=1", "LT_W4_WOUT8=1",
                      "LT_XOUT_F32=1",
                      "W2_96UP=1", "LT_ATTR_RCP=1", "LT_POST_EXPO=1", "LT_ATTR_E8=1",
                      "LT_ATTR_K32=1", "LT_EMB_K32=1", "LT_WT16=1", "LT_GATE_FMA=1",
                      "LT_FC_SLICE=64", "LT_FC_SLICE=32", "LT_FC_SLICE=16", "LT_FC_EXCHANGE=1"}
        lt_defs = {k: [x for x in v if x not in strip_defs] for k, v in lt_defs.items()}
        hfa_defs = {k: [x for x in v if x not in strip_defs] for k, v in hfa_defs.items()}
        lx_defs = {k: [x for x in v if x not in strip_defs] for k, v in lx_defs.items()}
    plain_runtime, flow_kernels = parse_shader_lists(gpu_dir)

    comp_files = sorted(glob.glob(os.path.join(shaders_dir, "*.comp")))
    comp_sizes = {src: os.path.getsize(src) for src in comp_files}

    jobs = []

    def add_spv(out_name, src, extra_args):
        out_path = os.path.join(out_dir, f"{out_name}.spv")
        cmd = [glslang, "-V", "--target-env", "vulkan1.3"] + glsl_extra + extra_args + [f"-I{inc_dir}", "-o", out_path, src]
        jobs.append((out_name, comp_sizes.get(src, 0), cmd))

    def add_w64_spv(out_name, src, extra_args):
        out_path = os.path.join(out_dir, f"{out_name}.spv")
        cmd = [
            glslang, "-V", "--target-env", "vulkan1.3",
            *glsl_extra, *extra_args,
            f"-I{inc_dir}", f"-I{w64_dir}", f"-I{w64_stages_dir}",
            "-o", out_path, src,
        ]
        jobs.append((out_name, os.path.getsize(src), cmd))

    def lite_spv(out_name, src, extra_args):
        add_spv(f"{out_name}_lt", src, extra_args)

    for src in comp_files:
        name = os.path.splitext(os.path.basename(src))[0]

        if name in ("enc_slim_1p_4w", "dec_slim_1p_4w", "dec0_half_1p_4w", "enc_l2_1p", "dec_l2_1p", "enc_l3_1p", "dec_l3_1p"):
            if gfx11:
                if name == "dec_slim_1p_4w":
                    lite_spv(f"{name}_nolf", src, ["-DDEC_LF=0"])
                    lite_spv(f"{name}_nolf_shqk", src, ["-DDEC_LF=0", "-DSLIM_SHQK=1"])
                elif name == "enc_slim_1p_4w":
                    lite_spv(name, src, [])
                    lite_spv(f"{name}_shqk", src, ["-DSLIM_SHQK=1"])
                elif name == "dec0_half_1p_4w":
                    lite_spv(f"{name}_h96", src, ["-DDEC0_HID=96u"])
                    lite_spv(f"{name}_h64", src, ["-DDEC0_HID=64u"])
                elif name in ("enc_l2_1p", "dec_l2_1p"):
                    lite_spv(f"{name}_1w", src, ["-DWIN_PER_WAVE=1"])
                    lite_spv(f"{name}_2w", src, ["-DWIN_PER_WAVE=2"])
                elif name in ("enc_l3_1p", "dec_l3_1p"):
                    lite_spv(f"{name}_1w", src, [])
            continue

        if name in lt_defs:
            ltd = [f"-D{x}" for x in lt_defs[name]]
            if name == "enc0_attr":
                lite_spv("enc0_attr_f", src, ["-DENC_F32=1"] + ltd)
                lite_spv("enc0_attr_f_w", src, ["-DENC_F32=1", "-DATTR_WIDE=1"] + ltd)
                lite_spv("d3d_enc0_attr_f", src, ["-DD3D_GUIDES=1", "-DENC_F32=1"] + ltd)
                lite_spv("d3d_enc0_attr_f_w", src, ["-DD3D_GUIDES=1", "-DENC_F32=1", "-DATTR_WIDE=1"] + ltd)
            elif name in ("dfn_export", "dfn_import", "pooled_history2"):
                lite_spv(name, src, ltd)
            elif name in ("downsample", "downsample_tl"):
                lite_spv(name, src, ltd)
                lite_spv(f"d3d_{name}", src, ["-DD3D_TEX=1", "-DD3D_UAV=1"] + ltd)
            else:
                lite_spv(f"{name}_f", src, ["-DENC_F32=1"] + ltd)
                if gfx11 and name in ("enc_stage_96_128_128", "enc_stage_160_256_160", "enc_stage_160_256_0", "dec_up_160_256_160", "dec_dfn_160_256"):
                    lite_spv(f"{name}_f_relu", src, ["-DENC_F32=1", "-DLT_RELU=1"] + ltd)
                if name == "enc0_stage_32_64":
                    lite_spv(f"{name}_f_w", src, ["-DENC_F32=1", "-DATTR_WIDE=1"] + ltd)
                    lite_spv(f"{name}_k32_f", src, ["-DENC_F32=1"] + ltd + ([] if gfx11 else ["-DLT_EMB_K32=1"]))
                if name in flow_kernels:
                    slot = flow_kernels.index(name)
                    fw = 1 if slot > 0 else 0
                    lite_spv(f"{name}_fl", src, ["-DENC_F32=1", "-DFLOW=1", f"-DFLOW_SLOT={slot}", f"-DFLOW_WAIT={fw}"] + ltd)

        if gfx11 and name in hfa_defs:
            hfad = [f"-D{x}" for x in hfa_defs[name]]
            lite_spv(f"{name}_f_hfa", src, ["-DENC_F32=1"] + hfad)

        if gfx11 and name in lx_defs:  # RDNA3 experimental level: _lx kernels (RDNA3-only; retired on RDNA4)
            lxd = [f"-D{x}" for x in lx_defs[name]]
            if name == "enc0_attr":
                add_spv("enc0_attr_f_lx", src, ["-DENC_F32=1"] + lxd)
                add_spv("enc0_attr_f_w_lx", src, ["-DENC_F32=1", "-DATTR_WIDE=1"] + lxd)
                add_spv("d3d_enc0_attr_f_lx", src, ["-DD3D_GUIDES=1", "-DENC_F32=1"] + lxd)
                add_spv("d3d_enc0_attr_f_w_lx", src, ["-DD3D_GUIDES=1", "-DENC_F32=1", "-DATTR_WIDE=1"] + lxd)
            else:
                add_spv(f"{name}_f_lx", src, ["-DENC_F32=1"] + lxd)
                if name == "enc0_stage_32_64":
                    add_spv(f"{name}_f_w_lx", src, ["-DENC_F32=1", "-DATTR_WIDE=1"] + lxd)
                    add_spv(f"{name}_k32_f_lx", src, ["-DENC_F32=1"] + lxd)

        if name in plain_runtime:
            add_spv(name, src, [])

        if re.match(r"^(enc_block_.*_k8|enc_stage_|enc0_stage_|dec_)", name):
            fe8 = [] if gfx11 else ["-DLT_E8RAW=1"]
            fextra = []
            if not gfx11:
                if name in ("enc0_stage_32_64", "dec_up_32_64_64", "dec_head_32_64"):
                    fextra.append("-DLT_W1_ELO_LDS=1")
                if name.startswith("dec_up_"):
                    fextra.append("-DLT_UP8=1")
                if name == "enc_stage_64_64_96":
                    fextra.append("-DLT_MI8=1")
                if name in ("dec_up_128_128_160", "dec_dfn_128_128"):
                    fextra.append("-DXS_TRIM=1")
            if not name.startswith("enc_block_"):
                fsym = ["-DLT_SYM=1"] if name in ("enc0_stage_32_64", "dec_up_32_64_64", "dec_head_32_64") else []
                femb = ["-DLT_EMB8=1"] if (not gfx11 and name == "enc0_stage_32_64") else []
                add_spv(f"{name}_f", src, ["-DENC_F32=1"] + fsym + fe8 + femb + fextra)
            if name in flow_kernels:
                slot = flow_kernels.index(name)
                fw = 1 if slot > 0 else 0
                add_spv(f"{name}_fl", src, ["-DENC_F32=1", "-DFLOW=1", f"-DFLOW_SLOT={slot}", f"-DFLOW_WAIT={fw}"] + fe8 + fextra)

        if name in ("ingest", "pack", "downsample", "downsample_tl"):
            add_spv(f"d3d_{name}", src, ["-DD3D_TEX=1", "-DD3D_UAV=1"])

        if name in ("ae", "enc0_attr"):
            out_n = "d3d_ae" if name == "ae" else "d3d_enc0_attr_f"
            add_spv(out_n, src, ["-DD3D_GUIDES=1", "-DENC_F32=1"])

        if name in ("enc0_attr", "post", "post_dlt"):
            pextra = ["-DLT_POST_SWZ_HB=8", "-DLT_POST_STILL=1", "-DLT_POST_EXPO=1"] if (not gfx11 and name in ("post", "post_dlt")) else []
            add_spv(f"{name}_f", src, ["-DENC_F32=1"] + pextra)

        if name in ("enc0_attr", "enc0_stage_32_64"):
            fsymw = ["-DLT_SYM=1"] if name == "enc0_stage_32_64" else []
            fe8w = ["-DLT_E8RAW=1", "-DLT_EMB8=1", "-DLT_W1_ELO_LDS=1"] if (name == "enc0_stage_32_64" and not gfx11) else []
            add_spv(f"{name}_f_w", src, ["-DENC_F32=1", "-DATTR_WIDE=1"] + fsymw + fe8w)
            if name == "enc0_attr":
                add_spv("d3d_enc0_attr_f_w", src, ["-DD3D_GUIDES=1", "-DENC_F32=1", "-DATTR_WIDE=1"])

    if not gfx11 and os.path.isdir(w64_dir):
        if "post" not in lt_defs or "downsample" not in lt_defs or "downsample_tl" not in lt_defs:
            raise RuntimeError(
                "fastmode.cmake missing LT_DEFS_post, LT_DEFS_downsample, or LT_DEFS_downsample_tl required for turns shaders"
            )
        w64_spin_diag = os.environ.get("OPENRR_W64_SPIN_DIAG", "0").strip() == "1"
        spin_diag_defs = ["-DW64_SPIN_DIAG=1"] if w64_spin_diag else []
        post_lt_defs = ["-DENC_F32=1"] + [f"-D{x}" for x in lt_defs["post"]]
        post_fidelity_defs = [
            "-DENC_F32=1",
            "-DLT_POST_PAIR=1",
            "-DLT_POST_HW=1",
            "-DLT_POST_LDS=1",
            "-DLT_POST_EXPO=1",
            "-DLT_POST_BPAIR=1",
            "-DLT_POST_SWZ_HB=8",
            "-DLT_POST_STILL=1",
            "-DLT_TILE16=1",
        ]
        ds_lt_defs = [f"-D{x}" for x in lt_defs["downsample"]]
        ds_tl_lt_defs = [f"-D{x}" for x in lt_defs["downsample_tl"]]
        turns_specs = [
            ("post_turns", "post_turns.comp", post_lt_defs + spin_diag_defs),
            ("post_turns_f32", "post_turns_f32.comp", post_lt_defs + spin_diag_defs),
            ("post_turns_fidelity", "post_turns_f32.comp", post_fidelity_defs + spin_diag_defs),
            ("downsample_turns", "downsample_turns.comp", ds_lt_defs + spin_diag_defs),
            ("downsample_turns_f32", "downsample_turns_f32.comp", ds_lt_defs + spin_diag_defs),
            ("d3d_downsample_turns", "d3d_downsample_turns.comp", ["-DD3D_TEX=1", "-DD3D_UAV=1"] + ds_lt_defs + spin_diag_defs),
            ("d3d_downsample_turns_f32", "d3d_downsample_turns_f32.comp", ["-DD3D_TEX=1", "-DD3D_UAV=1"] + ds_lt_defs + spin_diag_defs),
            ("downsample_tl_turns", "downsample_tl_turns.comp", ds_tl_lt_defs + spin_diag_defs),
            ("d3d_downsample_tl_turns", "d3d_downsample_tl_turns.comp", ["-DD3D_TEX=1", "-DD3D_UAV=1"] + ds_tl_lt_defs + spin_diag_defs),
            ("downsample_tl_turns_dlaa", "downsample_tl_turns_dlaa.comp", ds_tl_lt_defs + spin_diag_defs),
            ("d3d_downsample_tl_turns_dlaa", "d3d_downsample_tl_turns_dlaa.comp", ["-DD3D_TEX=1", "-DD3D_UAV=1"] + ds_tl_lt_defs + spin_diag_defs),
        ]
        for out_name, fname, extra_args in turns_specs:
            src_path = os.path.join(w64_dir, fname)
            if not os.path.isfile(src_path):
                raise RuntimeError(f"missing turns shader source: {src_path}")
            add_w64_spv(out_name, src_path, extra_args)

        for w64_src in sorted(glob.glob(os.path.join(w64_dir, "w64_*.comp"))):
            w64_stem = os.path.splitext(os.path.basename(w64_src))[0]
            w64_defs = (["-DRR2_XF12=1"] if w64_stem.startswith("w64_enc0") else []) + (
                spin_diag_defs if "_fl" in w64_stem else []
            )
            add_w64_spv(w64_stem, w64_src, w64_defs)

    # Longest-job-first: compile largest .comp sources first to prevent tail stalls.
    jobs.sort(key=lambda item: (-item[1], item[0]))

    def run_job(item):
        name, _, cmd = item
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"shader {name} failed:\n{res.stdout}")

    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(job_limit, len(jobs))) as ex:
            futs = [ex.submit(run_job, item) for item in jobs]
            try:
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
            except BaseException:
                for f in futs:
                    f.cancel()
                concurrent.futures.wait(futs)
                raise

    expected = {f"{name}.spv" for name, _, _ in jobs}
    for spv in glob.glob(os.path.join(out_dir, "*.spv")):
        if os.path.basename(spv) not in expected:
            os.remove(spv)

    if gfx11:
        import hashlib
        import shutil

        spirv_dis = shutil.which("spirv-dis")
        if not spirv_dis:
            raise RuntimeError("fail-closed shader gate requires spirv-dis in PATH")

        def spv_sha256(stem):
            p = os.path.join(out_dir, f"{stem}.spv")
            if not os.path.isfile(p):
                raise RuntimeError(f"fail-closed shader gate: missing {p}")
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()

        def disasm(stem):
            p = os.path.join(out_dir, f"{stem}.spv")
            r = subprocess.run([spirv_dis, p], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"spirv-dis failed on {p}:\n{r.stdout}")
            return r.stdout

        relu_pairs = [
            ("enc_stage_96_128_128_f_lt", "enc_stage_96_128_128_f_relu_lt"),
            ("enc_stage_160_256_160_f_lt", "enc_stage_160_256_160_f_relu_lt"),
            ("enc_stage_160_256_0_f_lt", "enc_stage_160_256_0_f_relu_lt"),
            ("dec_up_160_256_160_f_lt", "dec_up_160_256_160_f_relu_lt"),
            ("dec_dfn_160_256_f_lt", "dec_dfn_160_256_f_relu_lt"),
        ]
        re_00810 = re.compile(r"OpConstant\s+\S+\s+\S*0\.0810")
        re_031 = re.compile(r"OpConstant\s+\S+\s+\S*0\.31")
        for gelu_s, relu_s in relu_pairs:
            if spv_sha256(gelu_s) == spv_sha256(relu_s):
                raise RuntimeError(f"fail-closed shader gate: SHA-256 identical for {gelu_s} and {relu_s}")
            txt = disasm(relu_s)
            n_emb = len(re_00810.findall(txt))
            n_mlp = len(re_031.findall(txt))
            if n_emb != 0 or n_mlp != 0:
                raise RuntimeError(
                    f"fail-closed shader gate: {relu_s} expected 0.0810==0 and 0.31==0, "
                    f"got 0.0810={n_emb} 0.31={n_mlp}"
                )
        print("fail-closed gfx11 shader gate PASS (5 _relu_lt hashes distinct, MLP ReLU constants verified)")
    else:
        fp8_gate = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "fp8_mix_check.py"))
        if os.path.isfile(fp8_gate):
            rc_fp8 = subprocess.run([sys.executable, fp8_gate, out_dir], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if rc_fp8.returncode != 0:
                raise RuntimeError(f"fail-closed FP8 mix gate failed:\n{rc_fp8.stdout}")
            print(rc_fp8.stdout.strip())

    print(f"built {len(jobs)} runtime SPIR-V shaders in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
