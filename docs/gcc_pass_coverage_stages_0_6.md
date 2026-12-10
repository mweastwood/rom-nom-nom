# GCC 2.7.2 Per-Pass Line & Branch Coverage Baseline (Stages 0–6)

- **Shared Corpus Size**: 4,823 cases (689 base C functions × 7 compiler/assembler flag profiles)
- **Parallel Shards / Workers**: 12
- **Reproduction Command**: `python3 tools/gcc_pass_coverage.py --markdown-out=docs/gcc_pass_coverage_stages_0_6.md`
- **Methodology**: Isolated `gcov --coverage -fprofile-abs-path` archive (`toolchain/libgcc272_harness_cov.a`, 14 MIPS-preprocessed GCC 2.7.2 pass files). `forward` executes only live `TraceForwardCompilation(tc)` across all corpus cases; `replay` loads cached traces and executes only live Stages 0–6 right-inverse replay (with fail-fast exact match assertions on every single check).

## 1. Per-File MIPS-Reachable Line & Branch Coverage

| Stage | GCC 2.7.2 File | Total Lines | Forward Lines | Replay Lines | Total Branches | Forward Branches | Replay Branches |
|---|---|---:|---:|---:|---:|---:|---:|
| Stage 0 (Final) | `final.c` | 766 | 286 (37.3%) | 278 (36.3%) | 636 | 185 (29.1%) | 181 (28.5%) |
| Stage 0 (MIPS Backend) | `config/mips/mips.c` | 1,806 | 1,111 (61.5%) | 894 (49.5%) | 1,855 | 920 (49.6%) | 742 (40.0%) |
| Stage 1 (DBR Schedule) | `reorg.c` | 1,475 | 1,193 (80.9%) | 1,183 (80.2%) | 1,715 | 1,213 (70.7%) | 1,216 (70.9%) |
| Stage 2 (Jump2) | `jump.c` | 1,400 | 1,104 (78.9%) | 622 (44.4%) | 1,664 | 1,160 (69.7%) | 675 (40.6%) |
| Stages 3 & 6 (Sched) | `sched.c` | 1,695 | 1,184 (69.9%) | 1,287 (75.9%) | 1,703 | 1,032 (60.6%) | 1,098 (64.5%) |
| Stage 4 (Global Alloc) | `global.c` | 526 | 417 (79.3%) | 418 (79.5%) | 652 | 461 (70.7%) | 469 (71.9%) |
| Stage 4 (Reload) | `reload.c` | 1,967 | 1,041 (52.9%) | 1,007 (51.2%) | 3,222 | 1,342 (41.7%) | 1,299 (40.3%) |
| Stage 4 (Reload1) | `reload1.c` | 2,053 | 1,420 (69.2%) | 1,422 (69.3%) | 2,660 | 1,543 (58.0%) | 1,546 (58.1%) |
| Stage 4 (Caller-Save) | `caller-save.c` | 222 | 213 (95.9%) | 213 (95.9%) | 268 | 224 (83.6%) | 224 (83.6%) |
| Stage 5 (Local Alloc) | `local-alloc.c` | 738 | 642 (87.0%) | 696 (94.3%) | 771 | 623 (80.8%) | 649 (84.2%) |
| Stage 7 (Combine — baseline) | `combine.c` | 3,931 | 2,882 (73.3%) | 6 (0.2%) | 5,429 | 3,302 (60.8%) | 1 (0.0%) |
| Stage 8 (Flow — baseline) | `flow.c` | 808 | 651 (80.6%) | 636 (78.7%) | 848 | 601 (70.9%) | 594 (70.0%) |
| Stages 9 & 11 (CSE — baseline) | `cse.c` | 3,028 | 2,269 (74.9%) | 14 (0.5%) | 4,545 | 2,761 (60.7%) | 33 (0.7%) |
| Stage 10 (Loop — baseline) | `loop.c` | 2,082 | 1,453 (69.8%) | 8 (0.4%) | 2,354 | 1,381 (58.7%) | 0 (0.0%) |
| **Stages 0–6 Subtotal (10 files)** | — | **12,648** | **8,611 (68.1%)** | **8,020 (63.4%)** | **15,146** | **8,703 (57.5%)** | **8,099 (53.5%)** |
| **All 14 Files Total** | — | **22,497** | **15,866 (70.5%)** | **8,684 (38.6%)** | **28,322** | **16,748 (59.1%)** | **8,727 (30.8%)** |

## 2. Forward ($F_s$) vs. Right-Inverse Replay ($F_s(G_s(x))$) Diff

| Stage | GCC 2.7.2 File | Both Lines | Forward-Only Lines | Replay-Only Lines | Replay / Forward Overlap | Forward-Only Branches | Replay-Only Branches |
|---|---|---:|---:|---:|---:|---:|---:|
| Stage 0 (Final) | `final.c` | 278 | 8 | 0 | 97.2% | 4 | 0 |
| Stage 0 (MIPS Backend) | `config/mips/mips.c` | 894 | 217 | 0 | 80.5% | 181 | 3 |
| Stage 1 (DBR Schedule) | `reorg.c` | 1,182 | 11 | 1 | 99.1% | 7 | 10 |
| Stage 2 (Jump2) | `jump.c` | 622 | 482 | 0 | 56.3% | 489 | 4 |
| Stages 3 & 6 (Sched) | `sched.c` | 1,183 | 1 | 104 | 99.9% | 1 | 67 |
| Stage 4 (Global Alloc) | `global.c` | 417 | 0 | 1 | 100.0% | 0 | 8 |
| Stage 4 (Reload) | `reload.c` | 1,007 | 34 | 0 | 96.7% | 45 | 2 |
| Stage 4 (Reload1) | `reload1.c` | 1,420 | 0 | 2 | 100.0% | 0 | 3 |
| Stage 4 (Caller-Save) | `caller-save.c` | 213 | 0 | 0 | 100.0% | 0 | 0 |
| Stage 5 (Local Alloc) | `local-alloc.c` | 641 | 1 | 55 | 99.8% | 1 | 27 |
| Stage 7 (Combine — baseline) | `combine.c` | 6 | 2,876 | 0 | 0.2% | 3,301 | 0 |
| Stage 8 (Flow — baseline) | `flow.c` | 624 | 27 | 12 | 95.9% | 23 | 16 |
| Stages 9 & 11 (CSE — baseline) | `cse.c` | 14 | 2,255 | 0 | 0.6% | 2,728 | 0 |
| Stage 10 (Loop — baseline) | `loop.c` | 8 | 1,445 | 0 | 0.6% | 1,381 | 0 |

## 3. Stages 0–6 Per-Function Gap Analysis (`file:line` Citations)

### `final.c` — Stage 0 (Final)
- Lines: **286/766 (37.3%)** forward, **278/766 (36.3%)** replay (overlap **97.2%**, **8** forward-only, **0** replay-only).
- Branches: **185/636 (29.1%)** forward, **181/636 (28.5%)** replay (**4** forward-only, **0** replay-only).

**Top Forward-Only Functions** (`forward > 0 && replay == 0`):
- `split_double` (`final.c:2869-2986`): 5 lines (2932, 2951, 2957, 2959-2960)
- `app_disable` (`final.c:520-527`): 3 lines (520, 522, 527)

**Top Corpus-Uncovered Functions** (`forward == 0`):
- `final_scan_insn` (`final.c:1259-2028`): 116/208 lines uncovered (e.g. 1272, 1302-1303, 1316, 1328-1329, 1333, ... (+58 more))
- `end_final` (`final.c:307-501`): 82/82 lines uncovered (e.g. 307, 312, 315-316, 325, 342, ... (+39 more))
- `asm_fprintf` (`final.c:2719-2861`): 47/47 lines uncovered (e.g. 2719, 2730, 2737, 2739-2740, 2766-2767, ... (+17 more))
- `output_addr_const` (`final.c:2571-2706`): 38/61 lines uncovered (e.g. 2580-2582, 2584-2585, 2596-2599, 2617-2618, 2621-2622, ... (+12 more))
- `shorten_branches` (`final.c:642-824`): 21/69 lines uncovered (e.g. 696, 716-717, 726, 731, 768, ... (+11 more))

### `config/mips/mips.c` — Stage 0 (MIPS Backend)
- Lines: **1,111/1,806 (61.5%)** forward, **894/1,806 (49.5%)** replay (overlap **80.5%**, **217** forward-only, **0** replay-only).
- Branches: **920/1,855 (49.6%)** forward, **742/1,855 (40.0%)** replay (**181** forward-only, **3** replay-only).

**Top Forward-Only Functions** (`forward > 0 && replay == 0`):
- `gen_int_relational` (`config/mips/mips.c:1734-1895`): 42 lines (1734, 1776-1777, 1780-1781, 1783-1784, 1789, 1791, 1794, 1798, ... (+23 more))
- `gen_conditional_branch` (`config/mips/mips.c:1903-2030`): 27 lines (1903, 1959-1963, 1965-1966, 1968, 1975-1976, 1979, 1984, 1986-1987, ... (+10 more))
- `block_move_loop` (`config/mips/mips.c:2222-2290`): 24 lines (2222, 2229-2231, 2237, 2240-2241, 2243-2245, 2247, 2262, 2265, ... (+6 more))
- `mips_address_cost` (`config/mips/mips.c:1600-1666`): 18 lines (1600, 1603, 1615, 1617-1619, 1622, 1625, 1631, 1633, ... (+6 more))
- `expand_block_move` (`config/mips/mips.c:2331-2424`): 18 lines (2331, 2334-2339, 2343, 2346, 2350-2351, 2353, 2361-2362, 2366-2367, ... (+2 more))

**Top Corpus-Uncovered Functions** (`forward == 0`):
- `print_operand` (`config/mips/mips.c:3563-3794`): 64/136 lines uncovered (e.g. 3574-3576, 3583-3585, 3587-3589, 3595-3597, 3611-3613, ... (+23 more))
- `override_options` (`config/mips/mips.c:3146-3466`): 53/154 lines uncovered (e.g. 3174-3175, 3181-3182, 3205-3216, 3233-3235, 3248-3253, ... (+14 more))
- `function_epilogue` (`config/mips/mips.c:5072-5329`): 47/116 lines uncovered (e.g. 5103-5104, 5110-5112, 5117-5119, 5124-5126, 5131-5133, ... (+20 more))
- `output_block_move` (`config/mips/mips.c:2444-2739`): 46/152 lines uncovered (e.g. 2487-2491, 2502, 2510, 2519, 2527, ... (+12 more))
- `mips_move_2words` (`config/mips/mips.c:1250-1593`): 39/105 lines uncovered (e.g. 1265-1267, 1272-1274, 1300-1301, 1319-1320, 1335, ... (+21 more))

### `reorg.c` — Stage 1 (DBR Schedule)
- Lines: **1,193/1,475 (80.9%)** forward, **1,183/1,475 (80.2%)** replay (overlap **99.1%**, **11** forward-only, **1** replay-only).
- Branches: **1,213/1,715 (70.7%)** forward, **1,216/1,715 (70.9%)** replay (**7** forward-only, **10** replay-only).

**Top Forward-Only Functions** (`forward > 0 && replay == 0`):
- `update_reg_unused_notes` (`reorg.c:2316-2333`): 6 lines (2316, 2321, 2323, 2325, 2327, 2333)
- `fill_slots_from_thread` (`reorg.c:3258-3620`): 3 lines (3365-3366, 3448)
- `steal_delay_list_from_fallthrough` (`reorg.c:1700-1765`): 2 lines (1742-1743)

**Top Replay-Only Functions** (`forward == 0 && replay > 0`):
- `condition_dominates_p` (`reorg.c:1480-1502`): 1 lines (1501)

**Top Corpus-Uncovered Functions** (`forward == 0`):
- `dbr_schedule` (`reorg.c:4179-4397`): 84/84 lines uncovered (e.g. 4179, 4199, 4204, 4206-4209, 4213-4215, ... (+39 more))
- `make_return_insns` (`reorg.c:4059-4173`): 44/44 lines uncovered (e.g. 4059, 4063, 4069-4070, 4072-4073, 4078, ... (+19 more))
- `fill_simple_delay_slots` (`reorg.c:2800-3231`): 32/174 lines uncovered (e.g. 2821, 2832, 2859, 2863, 2871-2873, ... (+13 more))
- `relax_delay_slots` (`reorg.c:3749-4050`): 17/135 lines uncovered (e.g. 3867-3869, 3895, 3897, 3909, 3926-3928, ... (+6 more))
- `mark_referenced_resources` (`reorg.c:275-480`): 15/83 lines uncovered (e.g. 298, 326-328, 330, 333-334, 336-337, ... (+5 more))

### `jump.c` — Stage 2 (Jump2)
- Lines: **1,104/1,400 (78.9%)** forward, **622/1,400 (44.4%)** replay (overlap **56.3%**, **482** forward-only, **0** replay-only).
- Branches: **1,160/1,664 (69.7%)** forward, **675/1,664 (40.6%)** replay (**489** forward-only, **4** replay-only).

**Top Forward-Only Functions** (`forward > 0 && replay == 0`):
- `jump_optimize` (`jump.c:138-2117`): 211 lines (189, 244, 262, 264, 267-268, 270, 272-274, 278, ... (+89 more))
- `thread_jumps` (`jump.c:4161-4340`): 74 lines (4161, 4184-4188, 4190, 4194, 4197-4200, 4202-4203, 4205, 4207, ... (+28 more))
- `duplicate_loop_exit_test` (`jump.c:2131-2311`): 65 lines (2131, 2137, 2139, 2153, 2155-2157, 2159, 2180, 2182-2184, ... (+27 more))
- `rtx_equal_for_thread_p` (`jump.c:4349-4513`): 45 lines (4349, 4358, 4360, 4366, 4371-4374, 4376-4380, 4383, 4385-4386, ... (+21 more))
- `squeeze_notes` (`jump.c:2320-2353`): 17 lines (2320, 2326, 2328-2333, 2337, 2341-2347, 2352)

**Top Corpus-Uncovered Functions** (`forward == 0`):
- `jump_optimize` (`jump.c:138-2117`): 84/544 lines uncovered (e.g. 166-167, 225-226, 235, 279-281, 417-418, ... (+41 more))
- `delete_computation` (`jump.c:3284-3384`): 20/29 lines uncovered (e.g. 3322, 3326, 3330, 3333-3334, 3339, ... (+8 more))
- `rtx_equal_for_thread_p` (`jump.c:4349-4513`): 18/63 lines uncovered (e.g. 4375, 4410, 4422-4423, 4443, 4448-4449, ... (+7 more))
- `duplicate_loop_exit_test` (`jump.c:2131-2311`): 17/82 lines uncovered (e.g. 2164, 2174-2177, 2185, 2202-2203, 2234, ... (+4 more))
- `delete_insn` (`jump.c:3393-3535`): 15/64 lines uncovered (e.g. 3402, 3411, 3413-3416, 3484-3485, 3487-3491, ... (+2 more))

### `sched.c` — Stages 3 & 6 (Sched)
- Lines: **1,184/1,695 (69.9%)** forward, **1,287/1,695 (75.9%)** replay (overlap **99.9%**, **1** forward-only, **104** replay-only).
- Branches: **1,032/1,703 (60.6%)** forward, **1,098/1,703 (64.5%)** replay (**1** forward-only, **67** replay-only).

**Top Forward-Only Functions** (`forward > 0 && replay == 0`):
- `schedule_block` (`sched.c:3144-4048`): 1 lines (3578)

**Top Replay-Only Functions** (`forward == 0 && replay > 0`):
- `schedule_insns` (`sched.c:4666-4967`): 79 lines (4666, 4669, 4675, 4680, 4689, 4691-4692, 4700-4706, 4708, ... (+31 more))
- `schedule_block` (`sched.c:3144-4048`): 13 lines (3322-3323, 3912, 3915-3916, 3921, 3923, 3925-3927, 3930, 3933-3934)
- `priority` (`sched.c:1425-1500`): 3 lines (1444, 1446-1447)
- `sched_analyze_insn` (`sched.c:2017-2158`): 3 lines (2145, 2151, 2155)
- `update_n_sets` (`sched.c:4239-4264`): 3 lines (4256, 4258-4259)

**Top Corpus-Uncovered Functions** (`forward == 0`):
- `schedule_insns` (`sched.c:4666-4967`): 132/132 lines uncovered (e.g. 4666, 4669, 4675, 4680, 4689, ... (+52 more))
- `update_flow_info` (`sched.c:4271-4660`): 111/157 lines uncovered (e.g. 4299, 4301-4302, 4307-4312, 4315-4316, 4323-4325, ... (+52 more))
- `schedule_block` (`sched.c:3144-4048`): 92/360 lines uncovered (e.g. 3173, 3196, 3224, 3270-3271, 3322-3323, ... (+41 more))
- `new_insn_dead_notes` (`sched.c:4138-4232`): 25/43 lines uncovered (e.g. 4149, 4165, 4171-4172, 4174-4178, 4198, ... (+7 more))
- `split_hard_reg_notes` (`sched.c:4089-4132`): 19/19 lines uncovered (e.g. 4089, 4097-4098, 4100, 4102, 4104, ... (+8 more))

### `global.c` — Stage 4 (Global Alloc)
- Lines: **417/526 (79.3%)** forward, **418/526 (79.5%)** replay (overlap **100.0%**, **0** forward-only, **1** replay-only).
- Branches: **461/652 (70.7%)** forward, **469/652 (71.9%)** replay (**0** forward-only, **8** replay-only).

**Top Replay-Only Functions** (`forward == 0 && replay > 0`):
- `mark_reg_store` (`global.c:1317-1376`): 1 lines (1332)

**Top Corpus-Uncovered Functions** (`forward == 0`):
- `dump_conflicts` (`global.c:1647-1692`): 31/31 lines uncovered (e.g. 1647, 1652-1653, 1656-1662, 1664, 1666, ... (+4 more))
- `find_reg` (`global.c:904-1193`): 24/114 lines uncovered (e.g. 1011, 1013-1014, 1023, 1025-1026, 1035, ... (+9 more))
- `mark_reg_conflicts` (`global.c:1438-1471`): 15/15 lines uncovered (e.g. 1438, 1443-1444, 1446, 1449, 1451-1452, ... (+5 more))
- `dump_global_regs` (`global.c:1695-1714`): 13/13 lines uncovered (e.g. 1695, 1700-1702, 1704-1706, 1709-1714)
- `global_alloc` (`global.c:277-581`): 11/115 lines uncovered (e.g. 376-379, 381, 392, 395, 399, ... (+3 more))

### `reload.c` — Stage 4 (Reload)
- Lines: **1,041/1,967 (52.9%)** forward, **1,007/1,967 (51.2%)** replay (overlap **96.7%**, **34** forward-only, **0** replay-only).
- Branches: **1,342/3,222 (41.7%)** forward, **1,299/3,222 (40.3%)** replay (**45** forward-only, **2** replay-only).

**Top Forward-Only Functions** (`forward > 0 && replay == 0`):
- `push_reload` (`reload.c:725-1390`): 34 lines (827, 840-841, 845-846, 852, 856, 894-898, 930, 933-936, ... (+6 more))

**Top Corpus-Uncovered Functions** (`forward == 0`):
- `find_reloads` (`reload.c:2189-3872`): 202/576 lines uncovered (e.g. 2310, 2313-2314, 2318, 2320, 2322, ... (+110 more))
- `find_reloads_address_1` (`reload.c:4587-4934`): 92/119 lines uncovered (e.g. 4610-4614, 4619-4623, 4629, 4631, 4638, ... (+55 more))
- `push_secondary_reload` (`reload.c:332-603`): 81/120 lines uncovered (e.g. 363-364, 367, 397, 401-402, 418, ... (+30 more))
- `push_reload` (`reload.c:725-1390`): 75/248 lines uncovered (e.g. 748, 750, 781-786, 848-850, 857, ... (+32 more))
- `find_reloads_address` (`reload.c:4112-4405`): 74/107 lines uncovered (e.g. 4133, 4135-4136, 4141-4145, 4147, 4156-4160, ... (+35 more))

### `reload1.c` — Stage 4 (Reload1)
- Lines: **1,420/2,053 (69.2%)** forward, **1,422/2,053 (69.3%)** replay (overlap **100.0%**, **0** forward-only, **2** replay-only).
- Branches: **1,543/2,660 (58.0%)** forward, **1,546/2,660 (58.1%)** replay (**0** forward-only, **3** replay-only).

**Top Replay-Only Functions** (`forward == 0 && replay > 0`):
- `reload_as_needed` (`reload1.c:3733-4001`): 2 lines (3840-3841)

**Top Corpus-Uncovered Functions** (`forward == 0`):
- `reload` (`reload1.c:446-2027`): 114/465 lines uncovered (e.g. 556, 571-572, 575, 825-826, 860-865, ... (+57 more))
- `emit_reload_insns` (`reload1.c:5641-6679`): 95/281 lines uncovered (e.g. 5730-5731, 5733, 5775, 5790, 5792, ... (+58 more))
- `eliminate_regs` (`reload1.c:2641-3155`): 55/185 lines uncovered (e.g. 2700, 2702, 2704-2705, 2737, 2773-2776, ... (+27 more))
- `gen_reload` (`reload1.c:6688-6879`): 47/58 lines uncovered (e.g. 6700-6703, 6705-6708, 6737-6742, 6759-6760, 6769-6770, ... (+23 more))
- `choose_reload_regs` (`reload1.c:4903-5547`): 37/197 lines uncovered (e.g. 5174-5175, 5197, 5228-5229, 5238, 5273, ... (+26 more))

### `caller-save.c` — Stage 4 (Caller-Save)
- Lines: **213/222 (95.9%)** forward, **213/222 (95.9%)** replay (overlap **100.0%**, **0** forward-only, **0** replay-only).
- Branches: **224/268 (83.6%)** forward, **224/268 (83.6%)** replay (**0** forward-only, **0** replay-only).

**Top Corpus-Uncovered Functions** (`forward == 0`):
- `insert_save_restore` (`caller-save.c:646-770`): 5/37 lines uncovered (e.g. 665, 699, 703, 738, 742)
- `restore_referenced_regs` (`caller-save.c:573-629`): 2/25 lines uncovered (e.g. 597-598)
- `init_caller_save` (`caller-save.c:98-209`): 1/47 lines uncovered (e.g. 144)
- `setup_save_areas` (`caller-save.c:249-340`): 1/34 lines uncovered (e.g. 302)

### `local-alloc.c` — Stage 5 (Local Alloc)
- Lines: **642/738 (87.0%)** forward, **696/738 (94.3%)** replay (overlap **99.8%**, **1** forward-only, **55** replay-only).
- Branches: **623/771 (80.8%)** forward, **649/771 (84.2%)** replay (**1** forward-only, **27** replay-only).

**Top Forward-Only Functions** (`forward > 0 && replay == 0`):
- `optimize_reg_copy_1` (`local-alloc.c:700-857`): 1 lines (825)

**Top Replay-Only Functions** (`forward == 0 && replay > 0`):
- `local_alloc` (`local-alloc.c:394-524`): 54 lines (394, 408, 413, 424-429, 431, 433-441, 443-444, 446, ... (+15 more))
- `reg_is_born` (`local-alloc.c:1976-2005`): 1 lines (1983)

**Top Corpus-Uncovered Functions** (`forward == 0`):
- `local_alloc` (`local-alloc.c:394-524`): 54/54 lines uncovered (e.g. 394, 408, 413, 424-429, 431, ... (+18 more))
- `block_alloc` (`local-alloc.c:1123-1566`): 17/166 lines uncovered (e.g. 1145, 1249-1253, 1261-1263, 1278-1279, 1331, ... (+2 more))
- `dump_local_alloc` (`local-alloc.c:2374-2381`): 5/5 lines uncovered (e.g. 2374, 2378-2381)
- `optimize_reg_copy_1` (`local-alloc.c:700-857`): 4/59 lines uncovered (e.g. 787, 802-804)
- `alloc_qty_for_scratch` (`local-alloc.c:306-389`): 3/28 lines uncovered (e.g. 357-359)
