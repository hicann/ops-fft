#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import argparse
import contextlib
import io
import logging
import math
import os
import sys
from pathlib import PureWindowsPath

import numpy as np
import torch

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def read_comparison_file(path):
    """Read a complete, finite float32 comparison artifact."""
    dtype = np.dtype(np.float32)
    with open(path, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size % dtype.itemsize:
            raise ValueError(
                f"{path}: {size} bytes do not form complete float32 values"
            )
        values = np.fromfile(stream, dtype=dtype)
        if values.nbytes != size or os.fstat(stream.fileno()).st_size != size:
            raise ValueError(f"{path}: incomplete read or comparison file size changed")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path}: nonfinite comparison values")
    return values


def comparison_details(output_np, golden_np, atol, rtol):
    # 0 字节比对文件（写盘被截断、磁盘满等）在此按明确失败返回（issue #361）：
    # 空张量直接进入 torch.max 会抛 RuntimeError 中断批量比对
    if len(golden_np) == 0 or len(output_np) == 0:
        detail = (
            f"empty comparison data (golden={len(golden_np)}, output={len(output_np)}, "
            f"atol={atol}, rtol={rtol})"
        )
        return False, detail
    output = torch.from_numpy(output_np).to(torch.float64)
    golden = torch.from_numpy(golden_np).to(torch.float64)
    diff = torch.abs(output - golden)
    max_abs_error = torch.max(diff).item()
    golden_norm = torch.norm(golden)
    if golden_norm > 0:
        relative_l2 = (torch.norm(output - golden) / golden_norm).item()
    else:
        relative_l2 = torch.norm(output - golden).item()
    mismatch_count = torch.sum(diff > atol).item()
    passed = True
    if mismatch_count > 0:
        first_idx = torch.where(diff > atol)[0][0].item()
        detail = (
            f"{int(mismatch_count)}/{len(golden)} exceed atol={atol}, "
            f"max_abs_err={max_abs_error:.6e}, rel_l2={relative_l2:.6e}, "
            f"first at idx={first_idx}: "
            f"output={output[first_idx].item():.6f}, golden={golden[first_idx].item():.6f}"
        )
        passed = False
    elif relative_l2 > rtol:
        detail = (
            f"rel_l2={relative_l2:.6e} > rtol={rtol}, max_abs_err={max_abs_error:.6e}"
        )
        passed = False
    else:
        detail = f"max_abs_err={max_abs_error:.6e}, rel_l2={relative_l2:.6e} (atol={atol}, rtol={rtol})"
    return passed, detail


def _log_compare_failure(name, detail, detail_only):
    logger.info(detail if detail_only else f"[FAIL] {name}: {detail}")


def _load_comparison_pair(curr_dir, name, detail_only):
    golden_file = os.path.join(curr_dir, f"{name}_golden.bin")
    output_file = os.path.join(curr_dir, f"{name}_output.bin")
    if not os.path.exists(golden_file):
        if not detail_only:
            logger.info(f"[FAIL] {name}: golden file not found (data generation failed?)")
        return None
    if not os.path.exists(output_file):
        _log_compare_failure(name, f"{name}: output file not found", detail_only)
        return None
    try:
        if os.path.samefile(golden_file, output_file):
            raise ValueError(f"{name}: golden and output refer to the same file")
        return read_comparison_file(golden_file), read_comparison_file(output_file)
    except (ValueError, OSError) as error:
        _log_compare_failure(name, str(error), detail_only)
        return None


def _size_matches(name, golden_np, output_np, expected_count, detail_only):
    if expected_count is not None and (
        len(golden_np) != expected_count or len(output_np) != expected_count
    ):
        detail = (
            f"size mismatch (expected={expected_count}, golden={len(golden_np)}, "
            f"output={len(output_np)})"
        )
    elif len(golden_np) != len(output_np):
        detail = f"size mismatch (golden={len(golden_np)}, output={len(output_np)})"
    else:
        return True
    _log_compare_failure(name, detail, detail_only)
    return False


def compare_one(curr_dir, name, atol, rtol, detail_only=False, expected_count=None):
    pair = _load_comparison_pair(curr_dir, name, detail_only)
    if pair is None:
        return False
    golden_np, output_np = pair
    if not _size_matches(name, golden_np, output_np, expected_count, detail_only):
        return False
    passed, detail = comparison_details(output_np, golden_np, atol, rtol)
    if detail_only:
        logger.info(detail)
    else:
        logger.info(f"{'[PASS]' if passed else '[FAIL]'} {name}: {detail}")
    return passed


def cleanup_case(curr_dir, name):
    # Registered case names can be prefixes of other cases (for example
    # dd_32x32_forward and dd_32x32_forward_b8). Delete exact owned assets.
    for suffix in ("input", "golden", "golden_forward", "output"):
        path = os.path.join(curr_dir, f"{name}_{suffix}.bin")
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def ordered_tolerance(value):
    tolerance = float(value)
    if math.isnan(tolerance):
        raise argparse.ArgumentTypeError("comparison tolerance must not be NaN")
    return tolerance


def parse_case_filter(raw):
    """Parse a comma-separated --cases value into a name list (None when absent).

    issue #345: C++ 侧传入本架构实际运行的用例集，批量 gen/compare 仅覆盖该集合，
    避免把对端架构专属用例计入失败并空跑其 golden 生成。
    """
    if not raw:
        return None
    names = (item.strip() for item in raw.split(","))
    return list(dict.fromkeys(filter(None, names))) or None


class RejectRepeatedCaseSelector(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            raise argparse.ArgumentError(self, f"{option_string} may only be specified once")
        setattr(namespace, self.dest, values)


def add_case_selectors(parser):
    parser.add_argument("--case", type=str, default=None, action=RejectRepeatedCaseSelector)
    parser.add_argument(
        "--cases",
        type=str,
        default=None,
        action=RejectRepeatedCaseSelector,
        help="comma-separated case names to restrict the batch loop (issue #345)",
    )


def conflicting_case_selectors(args):
    if args.case is None or args.cases is None:
        return False
    logger.error("argument --cases: not allowed with argument --case")
    return True


def valid_case_name(name):
    if not name or PureWindowsPath(name).name != name:
        logger.error("Expected a case name without a directory: %r", name)
        return False
    return True


def _config_tolerances(args, cfg):
    atol = args.atol if args.atol is not None else cfg["atol"]
    rtol = args.rtol if args.rtol is not None else cfg["rtol"]
    return atol, rtol


def _compare_configured_case(curr_dir, name, atol, rtol, detail_only=False, expected_count=None):
    options = {}
    if detail_only:
        options["detail_only"] = True
    if expected_count is not None:
        options["expected_count"] = expected_count
    return compare_one(curr_dir, name, atol, rtol, **options)


def _compare_selected_case(curr_dir, args, configs):
    cfg = configs.get(args.case)
    if cfg is None:
        logger.info(f"Unknown case: {args.case}")
        return 1
    golden_file = os.path.join(curr_dir, f"{args.case}_golden.bin")
    if not os.path.isfile(golden_file):
        logger.info(f"[FAIL] {args.case}: explicitly selected golden file not found")
        return 1
    atol, rtol = _config_tolerances(args, cfg)
    ok = _compare_configured_case(
        curr_dir, args.case, atol, rtol, detail_only=True, expected_count=cfg.get("expected_count")
    )
    cleanup_case(curr_dir, args.case)
    return 0 if ok else 1


def _compare_case_batch(curr_dir, args, configs):
    case_filter = parse_case_filter(args.cases)
    missing = [] if case_filter is None else [name for name in case_filter if name not in configs]
    for name in missing:
        logger.info(f"[FAIL] {name}: no config in compare_data.py")
    names = list(configs) if case_filter is None else [name for name in case_filter if name in configs]
    passed = 0
    for name in names:
        cfg = configs[name]
        atol, rtol = _config_tolerances(args, cfg)
        passed += _compare_configured_case(
            curr_dir, name, atol, rtol, expected_count=cfg.get("expected_count")
        )
    total = len(names) + len(missing)
    failed = total - passed
    logger.info(f"\n总测试数={total}, 通过={passed}, 失败={failed}")
    return 0 if failed == 0 else 1


def compare_main(curr_dir, configs):
    parser = argparse.ArgumentParser()
    parser.add_argument("--atol", type=ordered_tolerance, default=None)
    parser.add_argument("--rtol", type=ordered_tolerance, default=None)
    add_case_selectors(parser)
    args = parser.parse_args()
    if conflicting_case_selectors(args):
        return 2
    if not configs:
        logger.error("No FFT test cases registered")
        return 1
    if not all(valid_case_name(name) for name in configs):
        return 1
    if args.case is not None:
        return _compare_selected_case(curr_dir, args, configs)
    return _compare_case_batch(curr_dir, args, configs)


def parse_seed(value):
    seed = int(value)
    # Validate torch.manual_seed's range before clearing any selected case.
    if not -(2**63) <= seed < 2**64:
        raise argparse.ArgumentTypeError("seed out of range for torch.manual_seed")
    return seed


def _unique_case_names(configs):
    """Reject ambiguous generation targets before deleting previous assets."""
    seen = set()
    for config in configs:
        name = config["name"]
        if not valid_case_name(name):
            return False
        if name in seen:
            logger.error("Duplicate generator case: %s", name)
            return False
        seen.add(name)
    return True


def _generate_case(config, seed, generate):
    directory = os.getcwd()
    completed = False
    try:
        generate(config, seed)
        completed = True
    finally:
        if not completed:
            cleanup_case(directory, config["name"])


def gen_main(configs, gen_one_fn):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=parse_seed, default=12345)
    add_case_selectors(parser)
    args = parser.parse_args()
    if conflicting_case_selectors(args):
        return 2
    configs = list(configs) if configs is not None else []
    if not configs:
        logger.error("No FFT test cases registered")
        return 1
    if not _unique_case_names(configs):
        return 1
    if args.case is not None:
        cfg = next((c for c in configs if c["name"] == args.case), None)
        if cfg is None:
            logger.info(f"Unknown case: {args.case}")
            return 1
        cleanup_case(os.getcwd(), cfg["name"])
        with contextlib.redirect_stdout(io.StringIO()):
            _generate_case(cfg, args.seed, gen_one_fn)
    else:
        case_filter = parse_case_filter(args.cases)
        selected = configs
        if case_filter is not None:
            known = {cfg["name"] for cfg in configs}
            missing = [name for name in case_filter if name not in known]
            for name in missing:
                # C++ 用例集与 gen_data.py 配置不同步属注册缺陷，必须保持失败信号
                logger.info(f"Unknown case in --cases: {name}")
            if missing:
                return 1
            selected_set = set(case_filter)
            selected = [cfg for cfg in configs if cfg["name"] in selected_set]
        for cfg in selected:
            cleanup_case(os.getcwd(), cfg["name"])
        logger.info(f"Generating golden data with seed={args.seed}...")
        for cfg in selected:
            _generate_case(cfg, args.seed, gen_one_fn)
        logger.info(f"Done. {len(selected)} test cases generated.")
    return 0
