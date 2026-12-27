## Philosophy

The native clean-room MIPS-to-C inverse compilation engine. Reconstructs C ASTs
by authentically inverting each of KMC GCC 2.7.2's 14 compilation stages in
reverse chronological order:

`Binary (.o)` -> `.12.dbr` -> `.11.jump2` -> `.10.sched2` -> `.09.greg` ->
`.08.lreg` -> `.07.sched` -> `.06.combine` -> `.05.flow` -> `.04.cse2` ->
`.03.loop` -> `.02.cse` -> `.01.jump` -> `.00.rtl` -> `C AST`

## Invariants

1. **Allowed Dependencies**:
   - Production library files in `lifter/` are only allowed to depend on header
     files in `core/` and `lifter/` (plus standard library and Abseil).
   - Unit test files in `lifter/` (`lifter/*_test.cc`) may additionally depend
     on `gcc_harness/` (`testonly = True`) to verify the right-inverse law
     $f_i(g_i(x)) = x$ against real in-process KMC GCC 2.7.2 and Binutils 2.6
     GAS passes.
2. **Clean-Room & GCC 2.7.2 Grounding**:
   - All stage inversions must be derived from original GCC 2.7.2 source logic
     (`final.c`, `reorg.c`, `jump.c`, `sched.c`, `global.c`, `reload1.c`,
     `local-alloc.c`, `combine.c`, `flow.c`, `cse.c`, `loop.c`, `stmt.c`,
     `expr.c`, and `config/mips/mips.md`) and hardware documentation.
3. **Purely Static & Deterministic (Bounded Static Search Only)**:
   - `lifter/` must never spawn compiler subprocesses or perform compile-and-check
     search.
   - Multi-candidate cross-stage backtracking (`PipelineSolver` in
     `lifter/pipeline_search.{h,cc}`) must remain purely static, bounded, and
     strictly deterministic (using ordered `absl::btree_*` containers and
     canonical tie-breaking; never iterating `flat_hash_*` / `unordered_*` in
     order-dependent logic).
4. **Google Style & Size Discipline**:
   - All lifter C++ code and emitted C identifiers must adhere to Google Style
     (`CamelCase` functions, `lower_snake_case` variables, `kCamelCase`
     constants/enums).
   - Keep all new and modified Track B production functions strictly `< 500`
     raw lines with zero new `NOLINT` pragmas, and reuse shared RTL/CFG/MIPS
     primitives (`rtl_match`, `rtl_cfg_utils`, `hard_reg_dataflow`,
     `mips_idiom_utils`, `mips_opcode_table`, `mips_reg_alloc_common`) instead
     of duplicating helpers across stages.
5. **Strict Stage Isolation (Markov Property / No Side Channels or Cross-Stage Lookahead)**:
   - Stage 0 (`InverseFinalAndGasStage`) lifts the machine `ControlFlowGraph`
     into the `.12.dbr` `RtlControlFlowGraph`.
   - Stages 1 through 12 must operate **exclusively** as pure transformations
     `RtlControlFlowGraph -> RtlControlFlowGraph` on the output of the
     immediately preceding stage (plus their own local `StageAssignments` and
     pass-agnostic `StageGuidance` when invoked via `PipelineSolver`). They must
     **never** read or mutate the raw machine `ControlFlowGraph`
     (`context->Cfg()`), pass side-channel hints around intermediate RTL stages,
     or simulate downstream GCC passes inside an upstream stage.
   - Cross-stage image-conformance ambiguities must be resolved via
     `PipelineSolver` (`lifter/pipeline_search.{h,cc}`): each stage exposes
     local ambiguity as factored, block-scoped `ChoicePoint`s + `ChoiceScope`s
     with local provenance maps (`output_block_to_input_blocks`,
     `output_insn_to_input_insn`, `output_insn_must_precede`), verifies its own
     local GCC forward model (`lifter/<pass>_model.{h,cc}`), and emits minimal
     `ConflictWitness`es (and optional pass-agnostic
     `preferred_block_insn_orders`) on failure. `PipelineSolver` itself must
     remain strictly Markovian and pass-agnostic (zero cross-stage CFG peeking,
     zero pass-kind logic).
   - **Choice-Point-First Design for Stages 8–13 & Anti-Heuristic Rule for
     Earlier Stages:**
     - Every new stage from Stage 8 onward (`flow`, `cse2`, `loop`, `cse1`,
       `jump1`, `expand`) must design bounded, block-scoped `ChoicePoint`s
       (`alt == 0` canonical fast path; `alt >= 1` locally valid alternatives)
       upfront in its F1 design note for genuine many-to-one ambiguities
       (e.g., `REG_EQUAL` retention/folding, `thread_jumps` un-threading,
       `NOTE_INSN_LOOP_*` placement, invariant un-hoisting, BIV/GIV un-reduction,
       and un-combining fused patterns for Stage 13 expandability) rather than
       building fragile single-answer heuristics.
     - When a blind test or unseen ROM function exposes genuine local ambiguity
       in earlier stages (Stage 0 lost `MEM /u`/`/s` or RMW `REG_DEAD` flags,
       Stage 4 web splits / cross-bank scratches / spill projections, or Stage 6
       equivalent pre-`sched1` schedules), prefer exposing a small, factored,
       block-scoped `ChoicePoint` resolved by downstream `ConflictWitness`es
       over adding complex single-answer deterministic heuristics.
   - Stage 13 (`InverseRtlToCAstStage`) must synthesize the `CFunction` AST
     **exclusively** from Stage 12's recovered `.00.rtl` `RtlControlFlowGraph`
     (never bypassing `.00.rtl` via legacy direct machine-CFG lifting), emitting
     minimal block/expression-scoped `ConflictWitness`es when an optimized
     Stages 6–12 RTL pattern is non-expandable from C trees so `PipelineSolver`
     backjumps into upstream un-optimization `ChoicePoint`s.
6. **Strict Stage Responsibility (No Cross-Stage Bleeding, Lookahead Simulators, or No-Op Stubs)**:
   - Each stage $g_k$ must invert **only** the transformations performed by its
     corresponding GCC 2.7.2 pass $f_k$:
     - Do not implement another stage's responsibility early or late (e.g.,
       `InverseGregReloadStage` must only undo `global.c`/`reload1.c` hard
       register assignment, caller-save spills, and frame pointer elimination—never
       `combine`, `cse`, or `loop` transformations).
     - Do not embed fake downstream pass projection simulators or cross-stage
       lookahead inside an upstream stage (e.g., never project post-reload CFGs
       forward through fake `reload`/`lreg`/`sched1` simulators in Stages 0–3,
       and never add `combine` lookahead inside Stage 6 `sched1`). Let the
       downstream stage's real local forward model emit a `ConflictWitness` to
       `PipelineSolver` instead.
     - No stage may be left as a no-op pass-through when the corresponding GCC
       pass transforms the RTL.
7. **Structured `RtlExpr` AST Manipulation & Zero Overspecialization / Heuristics**:
   - All RTL pattern inspection, matching, and construction in `lifter/` must
     operate on structured `RtlExpr` and `RtlPatternAndNotes` ASTs
     (`core/rtl_expr.h`), never via raw substring scanning (`absl::StrContains`,
     `absl::StartsWith`, `.find("...")`, `.substr(...)`, `.replace(...)`) on
     serialized RTL S-expression strings.
   - Never inject inter-block RTX boundary nodes (`(barrier)`, `(code_label)`)
     as pseudo-instruction strings inside `RtlBasicBlock::instructions`. Block
     boundary properties (such as `has_label` or trailing barrier metadata) must
     be represented as structured fields on `RtlBasicBlock`.
   - Never hardcode register numbers, stack offsets, constant literals, loop
     bounds, or instruction sequences tailored to specific test cases in
     `core/round_trip_test_cases.h`, and never mention test-case names in code
     or comments.
   - Never use heuristic approximations when exact structural or dataflow rules
     apply (e.g., never guess `switch` jump-table targets via `in_degree == 0`,
     never guess implicit `CALL_INSN` register deaths from note-free call
     instructions, and never branch on the presence/absence of `REG_DEAD` notes
     or sideband fields to behave differently on synthetic tests vs. compiler
     traces).
8. **Uncompromised Exact RTL & Right-Inverse Verification**:
   - Never weaken `RtlControlFlowGraph::CompareAgainst`, `CanonicalizeRtlPattern`,
     or in-process `gcc_harness` right-inverse verification ($f_i(g_i(x)) = x$) to
     make tests pass.
   - Specifically, never wildcard pseudo/hard registers or stack addresses,
     never sort instructions within basic blocks, never strip RTL flags (`/v`,
     `/s`, `/i`, `/u`, `/f`), `REG_NOTES`, `NOTE_INSN_LOOP_*` notes,
     `(sequence [...])` bundles, `(use ...)`/`(clobber ...)`/`(return)` insns,
     or `(label_ref L<k>)` targets, and never coalesce or reorder basic blocks.
9. **Self-Contained Subfunction Inverse Modules & Thin Pass Stitchers**:
   - Each `lifter/invert_<func>.{h,cc}` module must be completely self-contained
     for its GCC/GAS subfunction $f_{s,j}$: it must provide both any
     element-level inverse and the full stream/function-level transformation
     needed so its output matches the exact input domain of the upstream
     subfunction $f_{s,j-1}$.
   - **Pre-Image Fidelity & Factored Ambiguity When $f_{s,j}$ Is Many-to-One**:
     When designing $g_{s,j}(x_j)$, do not merely pick an arbitrary synthetic
     pre-image that satisfies $f_{s,j}(g_{s,j}(x_j)) = x_j$ in isolation—ensure
     the fast-path default (`alt == 0`) produces a pre-image in the canonical
     structural form of $x_{j-1}$ (preserving block layout, barrier placement,
     and sideband indexing). Where genuine local ambiguity exists that only a
     downstream stage's forward model can disambiguate, expose factored,
     block-scoped `ChoicePoint`s (and/or accept pass-agnostic `StageGuidance`)
     for `PipelineSolver` rather than guessing via cross-stage lookahead.
   - Never defer stream-level lifting, hazard-`nop` stripping, macro collapsing,
     epilogue extraction, or CFG reconstruction logic to a pass stitcher or hide
     it inside `gcc_harness/right_inverse_verifier.cc`.
   - Every pass stitcher (`lifter/pass00_...` through `lifter/pass13_...`) must
     be a thin composition (~30–80 lines) that simply chains its constituent
     `invert_<func>` functions in reverse compilation order with zero
     pass-internal lifting logic or duplicated helpers. Multi-stage
     `PipelineSolver` assembly lives in dedicated pipeline orchestration modules
     (e.g., `lifter/stages_0_6_pipeline.{h,cc}` evolving through Stage 12).
10. **Strict Module Isolation & Cumulative Stage Suffix Verification**:
   - Within each compilation stage $s$, implement and verify each constituent
     1-to-1 subfunction inverse (`lifter/invert_<func>.{h,cc}`) against its
     exact subfunction boundary snapshot (`VerifySubfunctionBoundaryRightInverse`),
     and then immediately verify the stage stitcher (`lifter/pass<ss>_...`)
     both at the stage boundary ($F_s(G_s(x_s)) = x_s$) and in **cumulative
     end-to-end suffix composition from Stage 0** ($F_{0..s}(G_{s..0}(x_0)) = x_0$,
     including `-O0`, `-O1`, `-O2`, `-O3`, `-Wa,-g`, and `-Wa,-O2` profiles) so
     oracle forward-trace sidebands can never mask cross-stage composition gaps.
   - Standardize MIPS register numbering everywhere (`kStatusRegnum = 67` for
     `$fcr31`, `kFirstPseudoRegister = 68`, virtual registers `68..71`, and
     first user pseudo-register `72`).
   - When implementing a step for `invert_<func>`, never modify unrelated
     `invert_*.cc` modules from other stages to paper over a failure or inject
     cross-stage workarounds.
