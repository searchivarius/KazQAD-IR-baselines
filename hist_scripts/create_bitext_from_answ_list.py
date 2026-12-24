#!/usr/bin/env python3
"""Run the packaged historical bitext generator."""

from runpy import run_module


if __name__ == "__main__":
    run_module("kazqad_ir_baselines.data.create_bitext_from_answ_list", run_name="__main__")
