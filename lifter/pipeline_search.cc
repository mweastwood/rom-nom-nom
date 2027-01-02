#include "lifter/pipeline_search.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/strings/str_cat.h"
#include "core/rtl_cfg.h"

namespace rom_nom_nom::lifter {
namespace {

template <typename T>
bool SetsOverlap(const absl::btree_set<T>& a, const absl::btree_set<T>& b) {
  auto it_a = a.begin();
  auto it_b = b.begin();
  while (it_a != a.end() && it_b != b.end()) {
    if (*it_a < *it_b) {
      ++it_a;
    } else if (*it_b < *it_a) {
      ++it_b;
    } else {
      return true;
    }
  }
  return false;
}

void MergeScopeInto(const ChoiceScope& src, ChoiceScope* dst) {
  dst->is_global = dst->is_global || src.is_global;
  dst->block_indices.insert(src.block_indices.begin(), src.block_indices.end());
  dst->hard_regs.insert(src.hard_regs.begin(), src.hard_regs.end());
  dst->pseudo_regs.insert(src.pseudo_regs.begin(), src.pseudo_regs.end());
}

void SetSparseAssignment(StageAssignments* assignments, uint64_t choice_id, size_t alt) {
  if (alt == 0) {
    assignments->erase(choice_id);
  } else {
    (*assignments)[choice_id] = alt;
  }
}

using NogoodKey = std::pair<size_t, uint64_t>;
using NogoodClause = absl::btree_map<NogoodKey, size_t>;
using NogoodSet = absl::btree_set<NogoodClause>;
using ConflictKeyMap = absl::btree_map<NogoodKey, absl::btree_set<NogoodKey>>;

struct ActiveChoice {
  size_t stage_idx = 0;
  PipelineStage stage = PipelineStage::kStage0FinalAndGas;
  uint64_t choice_id = 0;
  ChoiceScope scope;
  size_t num_alternatives = 1;

  NogoodKey Key() const { return {stage_idx, choice_id}; }
};

struct DiscrepancySearchBounds {
  // When > 0, limits simultaneous overlapping non-zero choices across earlier
  // keys (`1` = single-stage-per-block probe, `2` = pair-stage LDS probe).
  size_t max_overlapping_nonzero_choices = 0;
  // When > 0, limits simultaneous overlapping non-zero choices within the same
  // stage (`1` = at most one active choice per stage per overlapping scope, so
  // discrepancy-2 probes pair distinct stages instead of pairs within one stage).
  size_t max_overlapping_nonzero_choices_per_stage = 0;
  // When > 0, caps `num_alternatives` per choice point so earlier stages can
  // pair with top-ranked downstream alternatives before long single-stage tails
  // exhaust `max_backtracks`.
  size_t max_alts_per_choice = 0;
  // When > 0, caps per-block order-guidance refinement rounds.
  size_t max_guidance_rounds_override = 0;
};

// Canonicalizes a stage's emitted `choice_points` by `choice_id`, merging
// duplicate IDs via scope union and `std::min` on `num_alternatives` so the
// solver never selects an out-of-range alternative for any merged sub-choice.
absl::btree_map<uint64_t, ChoicePoint> CanonicalizeStageChoicePoints(
    const std::vector<ChoicePoint>& choice_points, size_t max_alts_per_choice = 0) {
  absl::btree_map<uint64_t, ChoicePoint> by_id;
  for (const ChoicePoint& cp : choice_points) {
    auto [it, inserted] = by_id.emplace(cp.choice_id, cp);
    if (!inserted) {
      it->second.num_alternatives = std::min(it->second.num_alternatives, cp.num_alternatives);
      MergeScopeInto(cp.scope, &it->second.scope);
    }
  }
  if (max_alts_per_choice > 0) {
    for (auto& [_, cp] : by_id) {
      cp.num_alternatives = std::min(cp.num_alternatives, max_alts_per_choice);
    }
  }
  return by_id;
}

std::vector<ActiveChoice> CollectActiveChoices(
    const std::vector<std::optional<StageStepOutput>>& cached_outputs, size_t upto_stage_exclusive,
    const std::vector<PipelineStage>& stage_kinds, size_t max_alts_per_choice = 0) {
  std::vector<ActiveChoice> active;
  for (size_t s = 0; s < upto_stage_exclusive; ++s) {
    if (!cached_outputs[s].has_value()) {
      continue;
    }
    const absl::btree_map<uint64_t, ChoicePoint> by_id =
        CanonicalizeStageChoicePoints(cached_outputs[s]->choice_points, max_alts_per_choice);
    for (const auto& [cid, cp] : by_id) {
      if (cp.num_alternatives <= 1) {
        continue;
      }
      active.push_back(ActiveChoice{
          .stage_idx = s,
          .stage = stage_kinds[s],
          .choice_id = cid,
          .scope = cp.scope,
          .num_alternatives = cp.num_alternatives,
      });
    }
  }
  return active;
}

// Tests whether `clause` is violated under `assignments` (with optional
// single-key override `override_key -> override_alt`), restricting strictly to
// nogoods whose keys all lie in `prefix_keys` (i.e., `<= current_choice`) so an
// unrelated or not-yet-repaired choice `> current_choice` can never cross-talk.
bool MatchesPrefixNogood(const NogoodClause& clause,
                         const std::vector<StageAssignments>& assignments,
                         const absl::btree_set<NogoodKey>& prefix_keys,
                         std::optional<std::pair<NogoodKey, size_t>> override_val = std::nullopt) {
  if (clause.empty()) {
    return false;
  }
  for (const auto& [key, expected_val] : clause) {
    if (!prefix_keys.contains(key)) {
      return false;
    }
    const size_t actual_val = (override_val.has_value() && key == override_val->first)
                                  ? override_val->second
                                  : LookupChoiceAssignment(assignments[key.first], key.second);
    if (actual_val != expected_val) {
      return false;
    }
  }
  return true;
}

const NogoodClause* FindViolatedPrefixNogood(
    const NogoodSet& nogoods, const std::vector<StageAssignments>& assignments,
    const absl::btree_set<NogoodKey>& prefix_keys,
    std::optional<std::pair<NogoodKey, size_t>> override_val = std::nullopt) {
  for (const NogoodClause& clause : nogoods) {
    if (MatchesPrefixNogood(clause, assignments, prefix_keys, override_val)) {
      return &clause;
    }
  }
  return nullptr;
}

void RecordNogoodForKeys(const absl::btree_set<NogoodKey>& keys,
                         const std::vector<StageAssignments>& assignments, NogoodSet* nogoods) {
  if (keys.empty()) {
    return;
  }
  NogoodClause clause;
  for (const NogoodKey& key : keys) {
    clause[key] = LookupChoiceAssignment(assignments[key.first], key.second);
  }
  nogoods->insert(std::move(clause));
}

absl::btree_set<size_t> MapBlocksOneStageBack(const absl::btree_set<size_t>& out_blocks,
                                              const std::optional<StageStepOutput>& stage_output) {
  if (!stage_output.has_value() || stage_output->output_block_to_input_blocks.empty()) {
    return out_blocks;
  }
  const auto& map = stage_output->output_block_to_input_blocks;
  absl::btree_set<size_t> in_blocks;
  for (size_t b : out_blocks) {
    if (b < map.size()) {
      in_blocks.insert(map[b].begin(), map[b].end());
    }
  }
  return in_blocks;
}

std::vector<absl::btree_set<size_t>> ComputeBackwardBlockSets(
    const absl::btree_set<size_t>& blocks, size_t start_stage,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs) {
  std::vector<absl::btree_set<size_t>> per_stage(start_stage + 1);
  per_stage[start_stage] = blocks;
  for (size_t s = start_stage; s > 0; --s) {
    per_stage[s - 1] = MapBlocksOneStageBack(per_stage[s], cached_outputs[s]);
  }
  return per_stage;
}

// Computes the initial conflict explanation set for a `ConflictWitness` using
// stage-by-stage backward block-index remapping (`output_block_to_input_blocks`),
// static `ChoiceScope` overlap, and backward transitive static-scope closure
// (falling back to all active choices `< fail_stage_limit` when global,
// unmapped, or when conflict-directed backjumping is disabled).
absl::btree_set<NogoodKey> BuildInitialExplainKeys(
    const std::vector<ActiveChoice>& active, const ConflictWitness& witness,
    size_t fail_stage_limit, const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    bool enable_cdbj) {
  if (active.empty() || fail_stage_limit == 0) {
    return {};
  }
  const size_t witness_stage = fail_stage_limit - 1;
  const std::vector<absl::btree_set<size_t>> witness_blocks_at =
      ComputeBackwardBlockSets(witness.blamed_blocks, witness_stage, cached_outputs);

  absl::btree_set<size_t> seed_indices;
  for (size_t i = 0; i < active.size(); ++i) {
    const ChoiceScope& sc = active[i].scope;
    const bool hit = sc.is_global || witness.is_global_conflict ||
                     SetsOverlap(sc.block_indices, witness_blocks_at[active[i].stage_idx]) ||
                     SetsOverlap(sc.hard_regs, witness.blamed_hard_regs) ||
                     SetsOverlap(sc.pseudo_regs, witness.blamed_pseudos);
    if (hit) {
      seed_indices.insert(i);
    }
  }
  const bool use_global = !enable_cdbj || witness.is_global_conflict || seed_indices.empty();
  if (use_global) {
    absl::btree_set<NogoodKey> all_keys;
    for (const ActiveChoice& c : active) {
      all_keys.insert(c.Key());
    }
    return all_keys;
  }

  std::vector<std::vector<absl::btree_set<size_t>>> choice_blocks_at(active.size());
  auto ensure_choice_blocks = [&](size_t idx) -> const std::vector<absl::btree_set<size_t>>& {
    if (choice_blocks_at[idx].empty()) {
      choice_blocks_at[idx] = ComputeBackwardBlockSets(active[idx].scope.block_indices,
                                                       active[idx].stage_idx, cached_outputs);
    }
    return choice_blocks_at[idx];
  };

  absl::btree_set<size_t> cone = seed_indices;
  bool changed = true;
  while (changed) {
    changed = false;
    const std::vector<size_t> snapshot(cone.begin(), cone.end());
    for (size_t u = 0; u < active.size(); ++u) {
      if (cone.contains(u)) {
        continue;
      }
      const ChoiceScope& u_scope = active[u].scope;
      const size_t u_stage = active[u].stage_idx;
      for (size_t c : snapshot) {
        if (u_stage > active[c].stage_idx) {
          continue;
        }
        const ChoiceScope& c_scope = active[c].scope;
        const bool overlaps = u_scope.is_global || c_scope.is_global ||
                              SetsOverlap(u_scope.hard_regs, c_scope.hard_regs) ||
                              SetsOverlap(u_scope.pseudo_regs, c_scope.pseudo_regs) ||
                              SetsOverlap(u_scope.block_indices, ensure_choice_blocks(c)[u_stage]);
        if (overlaps) {
          cone.insert(u);
          changed = true;
          break;
        }
      }
    }
  }

  absl::btree_set<NogoodKey> explain_keys;
  for (size_t idx : cone) {
    explain_keys.insert(active[idx].Key());
  }
  return explain_keys;
}

// Selects only active upstream choices whose explicit scope intersects the
// witness's blamed sets (no `is_global` widening or empty-set fallback).
absl::btree_set<NogoodKey> BuildStrictScopedExplainKeys(
    const std::vector<ActiveChoice>& active, const ConflictWitness& witness,
    size_t fail_stage_limit, const std::vector<std::optional<StageStepOutput>>& cached_outputs) {
  if (active.empty() || fail_stage_limit == 0 || witness.is_global_conflict) return {};
  const auto witness_blocks_at =
      ComputeBackwardBlockSets(witness.blamed_blocks, fail_stage_limit - 1, cached_outputs);
  absl::btree_set<NogoodKey> explain_keys;
  for (const ActiveChoice& c : active) {
    const ChoiceScope& sc = c.scope;
    if (!sc.is_global && (SetsOverlap(sc.block_indices, witness_blocks_at[c.stage_idx]) ||
                          SetsOverlap(sc.hard_regs, witness.blamed_hard_regs) ||
                          SetsOverlap(sc.pseudo_regs, witness.blamed_pseudos))) {
      explain_keys.insert(c.Key());
    }
  }
  return explain_keys;
}

// Computes the transitive set of same-stage choices strictly after `target`
// that must be reset when `target` advances: any later choice in stage `k`
// already exhausted in this backtrack, overlapping a reset choice's scope, or
// depending on a reset choice via `conf_keys` (or all later same-stage choices
// when CDBJ is disabled).
absl::btree_set<NogoodKey> ComputeSameStageResetKeys(
    const std::vector<ActiveChoice>& active, const ActiveChoice& target,
    const absl::btree_set<NogoodKey>& exhausted_keys, const ConflictKeyMap& conf_keys,
    bool enable_cdbj) {
  const size_t k = target.stage_idx;
  const uint64_t cid = target.choice_id;
  absl::btree_set<NogoodKey> reset_keys;

  if (!enable_cdbj) {
    for (const ActiveChoice& c : active) {
      if (c.stage_idx == k && c.choice_id > cid) {
        reset_keys.insert(c.Key());
      }
    }
    return reset_keys;
  }

  std::vector<const ActiveChoice*> later_same_stage;
  for (const ActiveChoice& c : active) {
    if (c.stage_idx == k && c.choice_id > cid) {
      later_same_stage.push_back(&c);
    }
  }

  absl::btree_set<NogoodKey> changed_keys = {target.Key()};
  std::vector<const ChoiceScope*> changed_scopes = {&target.scope};
  bool grew = true;
  while (grew) {
    grew = false;
    for (const ActiveChoice* c : later_same_stage) {
      const NogoodKey key = c->Key();
      if (reset_keys.contains(key)) {
        continue;
      }
      bool coupled = exhausted_keys.contains(key);
      if (!coupled) {
        if (const auto it = conf_keys.find(key); it != conf_keys.end()) {
          coupled = SetsOverlap(it->second, changed_keys);
        }
      }
      if (!coupled) {
        for (const ChoiceScope* sc : changed_scopes) {
          if (c->scope.OverlapsScope(*sc)) {
            coupled = true;
            break;
          }
        }
      }
      if (coupled) {
        reset_keys.insert(key);
        changed_keys.insert(key);
        changed_scopes.push_back(&c->scope);
        grew = true;
      }
    }
  }
  return reset_keys;
}

struct EarlierOverlappingChoiceCounts {
  size_t total = 0;
  size_t same_stage = 0;
};

EarlierOverlappingChoiceCounts CountEarlierNonZeroChoicesOverlappingScope(
    size_t stage_idx, uint64_t choice_id, const ChoiceScope& scope,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    const std::vector<StageAssignments>& active_assignments) {
  EarlierOverlappingChoiceCounts counts;
  if (stage_idx < cached_outputs.size() && cached_outputs[stage_idx].has_value()) {
    for (const ChoicePoint& cp : cached_outputs[stage_idx]->choice_points) {
      if (cp.choice_id < choice_id &&
          LookupChoiceAssignment(active_assignments[stage_idx], cp.choice_id) != 0 &&
          cp.scope.OverlapsScope(scope)) {
        ++counts.total;
        ++counts.same_stage;
      }
    }
  }
  ChoiceScope cur_scope = scope;
  for (size_t rev = stage_idx; rev > 0; --rev) {
    const size_t s = rev - 1;
    if (!cached_outputs[s].has_value()) {
      break;
    }
    if (!cur_scope.is_global && !cur_scope.block_indices.empty()) {
      cur_scope.block_indices =
          MapBlocksOneStageBack(cur_scope.block_indices, cached_outputs[s + 1]);
    }
    for (const ChoicePoint& cp : cached_outputs[s]->choice_points) {
      if (LookupChoiceAssignment(active_assignments[s], cp.choice_id) != 0 &&
          cp.scope.OverlapsScope(cur_scope)) {
        ++counts.total;
      }
    }
  }
  return counts;
}

// Textbook Prosser Conflict-Directed Backjumping with sound nogood resolution:
// pops the deepest key in strict reverse `(stage_idx, choice_id)` order from
// `explain_keys`, tests prefix-scoped nogoods for remaining alternatives, and
// resolves sound nogoods whenever a choice exhausts.
std::optional<size_t> TryBacktrackFromExplain(
    const std::vector<ActiveChoice>& active, absl::btree_set<NogoodKey> explain_keys,
    absl::btree_set<NogoodKey> exhausted_keys, bool enable_cdbj,
    const DiscrepancySearchBounds& bounds,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    std::vector<StageAssignments>* active_assignments, NogoodSet* nogoods,
    ConflictKeyMap* conf_keys, PipelineSearchStats* stats, bool allow_record_nogoods = true) {
  absl::btree_map<NogoodKey, const ActiveChoice*> by_key;
  for (const ActiveChoice& c : active) {
    by_key[c.Key()] = &c;
  }

  while (!explain_keys.empty()) {
    const NogoodKey target_key = *explain_keys.rbegin();
    explain_keys.erase(std::prev(explain_keys.end()));

    const auto target_it = by_key.find(target_key);
    if (target_it == by_key.end()) {
      continue;
    }
    const ActiveChoice& target = *target_it->second;
    const size_t k = target.stage_idx;
    const uint64_t cid = target.choice_id;
    const size_t cur_alt = LookupChoiceAssignment((*active_assignments)[k], cid);

    absl::btree_set<NogoodKey> prefix_keys;
    for (const ActiveChoice& c : active) {
      if (c.Key() <= target_key) {
        prefix_keys.insert(c.Key());
      }
    }

    bool blocked_by_discrepancy_bound = false;
    if (bounds.max_overlapping_nonzero_choices > 0 ||
        bounds.max_overlapping_nonzero_choices_per_stage > 0) {
      const EarlierOverlappingChoiceCounts counts = CountEarlierNonZeroChoicesOverlappingScope(
          k, cid, target.scope, cached_outputs, *active_assignments);
      if ((bounds.max_overlapping_nonzero_choices > 0 &&
           counts.total >= bounds.max_overlapping_nonzero_choices) ||
          (bounds.max_overlapping_nonzero_choices_per_stage > 0 &&
           counts.same_stage >= bounds.max_overlapping_nonzero_choices_per_stage)) {
        blocked_by_discrepancy_bound = true;
      }
    }
    std::optional<size_t> chosen_alt;
    if (!blocked_by_discrepancy_bound) {
      for (size_t next_alt = cur_alt + 1; next_alt < target.num_alternatives; ++next_alt) {
        const NogoodClause* hit = FindViolatedPrefixNogood(
            *nogoods, *active_assignments, prefix_keys, std::make_pair(target_key, next_alt));
        if (hit != nullptr) {
          ++stats->nogood_prunes;
          for (const auto& [ng_key, _] : *hit) {
            if (ng_key < target_key) {
              explain_keys.insert(ng_key);
            }
          }
          continue;
        }
        chosen_alt = next_alt;
        break;
      }
    }

    if (chosen_alt.has_value()) {
      const absl::btree_set<NogoodKey> reset_same_stage =
          ComputeSameStageResetKeys(active, target, exhausted_keys, *conf_keys, enable_cdbj);

      SetSparseAssignment(&(*active_assignments)[k], cid, *chosen_alt);
      absl::btree_set<NogoodKey>& target_conf = (*conf_keys)[target_key];
      target_conf.insert(explain_keys.begin(), explain_keys.end());

      for (const NogoodKey& rk : reset_same_stage) {
        (*active_assignments)[k].erase(rk.second);
      }
      for (size_t s = k + 1; s < active_assignments->size(); ++s) {
        (*active_assignments)[s].clear();
      }
      for (auto it = conf_keys->begin(); it != conf_keys->end();) {
        if (it->first.first > k || reset_same_stage.contains(it->first)) {
          it = conf_keys->erase(it);
        } else {
          ++it;
        }
      }
      return k;
    }

    // `target` is exhausted: union its accumulated CBJ conflict set into
    // `explain_keys` (all strictly `< target_key`) and record the resolved nogood.
    if (const auto conf_it = conf_keys->find(target_key); conf_it != conf_keys->end()) {
      explain_keys.insert(conf_it->second.begin(), conf_it->second.end());
      conf_keys->erase(conf_it);
    }
    exhausted_keys.insert(target_key);
    if (!blocked_by_discrepancy_bound && allow_record_nogoods) {
      RecordNogoodForKeys(explain_keys, *active_assignments, nogoods);
    }
  }

  return std::nullopt;
}

enum class FreshStageCheckStatus {
  kClear,
  kNeedsRerunStage,
  kBlockedNeedsBacktrack,
};

struct FreshStageCheckResult {
  FreshStageCheckStatus status = FreshStageCheckStatus::kClear;
  absl::btree_set<NogoodKey> explain_keys;
  absl::btree_set<NogoodKey> exhausted_keys;
  ConflictWitness conflict;
};

// Sanitizes dynamic choice shifts/shrinking in freshly evaluated stage `s` and
// performs sound prefix-scoped unit propagation against recorded nogoods in
// ascending `choice_id` order, retaining CBJ dependencies in `conf_keys`.
FreshStageCheckResult CheckFreshStageChoicesAndNogoods(
    size_t stage_idx, PipelineStage stage_kind,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    const std::vector<PipelineStage>& stage_kinds, bool enable_cdbj, size_t max_alts_per_choice,
    std::vector<StageAssignments>* active_assignments, NogoodSet* nogoods,
    ConflictKeyMap* conf_keys, PipelineSearchStats* stats) {
  FreshStageCheckResult res;
  const absl::btree_map<uint64_t, ChoicePoint> fresh_map =
      CanonicalizeStageChoicePoints(cached_outputs[stage_idx]->choice_points, max_alts_per_choice);

  // 1. Dynamic choice sanitization: drop active assignments or stale conflict
  // sets for disappeared or shrunk choices.
  bool sanitized_changed = false;
  StageAssignments& stage_assign = (*active_assignments)[stage_idx];
  for (auto it = stage_assign.begin(); it != stage_assign.end();) {
    const auto fit = fresh_map.find(it->first);
    if (fit == fresh_map.end() || fit->second.num_alternatives <= 1 ||
        it->second >= fit->second.num_alternatives) {
      conf_keys->erase(NogoodKey{stage_idx, it->first});
      it = stage_assign.erase(it);
      sanitized_changed = true;
    } else {
      ++it;
    }
  }
  for (auto it = conf_keys->begin(); it != conf_keys->end();) {
    if (it->first.first == stage_idx) {
      const auto fit = fresh_map.find(it->first.second);
      if (fit == fresh_map.end() || fit->second.num_alternatives <= 1) {
        it = conf_keys->erase(it);
        continue;
      }
    }
    ++it;
  }

  // 2. Prefix-scoped sequential unit propagation over stage `s` choices.
  const std::vector<ActiveChoice> prior_active =
      CollectActiveChoices(cached_outputs, stage_idx, stage_kinds, max_alts_per_choice);
  absl::btree_set<NogoodKey> prefix_keys;
  for (const ActiveChoice& c : prior_active) {
    prefix_keys.insert(c.Key());
  }

  std::vector<ActiveChoice> stage_choices;
  for (const auto& [cid, cp] : fresh_map) {
    if (cp.num_alternatives <= 1) {
      continue;
    }
    stage_choices.push_back(ActiveChoice{
        .stage_idx = stage_idx,
        .stage = stage_kind,
        .choice_id = cid,
        .scope = cp.scope,
        .num_alternatives = cp.num_alternatives,
    });
  }

  bool any_advanced = sanitized_changed;
  for (size_t i = 0; i < stage_choices.size(); ++i) {
    const ActiveChoice& c = stage_choices[i];
    const NogoodKey c_key = c.Key();
    prefix_keys.insert(c_key);

    const size_t cur_alt = LookupChoiceAssignment(stage_assign, c.choice_id);
    const NogoodClause* hit = FindViolatedPrefixNogood(*nogoods, *active_assignments, prefix_keys);
    if (hit == nullptr) {
      continue;
    }

    ++stats->nogood_prunes;
    absl::btree_set<NogoodKey>& c_conf = (*conf_keys)[c_key];
    for (const auto& [ng_key, _] : *hit) {
      if (ng_key < c_key) {
        c_conf.insert(ng_key);
      }
    }

    std::optional<size_t> next_valid;
    for (size_t alt = cur_alt + 1; alt < c.num_alternatives; ++alt) {
      const NogoodClause* alt_hit = FindViolatedPrefixNogood(
          *nogoods, *active_assignments, prefix_keys, std::make_pair(c_key, alt));
      if (alt_hit != nullptr) {
        ++stats->nogood_prunes;
        for (const auto& [ng_key, _] : *alt_hit) {
          if (ng_key < c_key) {
            c_conf.insert(ng_key);
          }
        }
        continue;
      }
      next_valid = alt;
      break;
    }

    if (next_valid.has_value()) {
      const absl::btree_set<NogoodKey> reset_later = ComputeSameStageResetKeys(
          stage_choices, c, /*exhausted_keys=*/{}, *conf_keys, enable_cdbj);
      SetSparseAssignment(&stage_assign, c.choice_id, *next_valid);
      for (const NogoodKey& rk : reset_later) {
        stage_assign.erase(rk.second);
        conf_keys->erase(rk);
      }
      any_advanced = true;
      continue;
    }

    // All alternatives `0 .. num_alternatives - 1` of `c` are ruled out under `c_conf`.
    res.explain_keys = c_conf;
    conf_keys->erase(c_key);
    res.exhausted_keys.insert(c_key);
    RecordNogoodForKeys(res.explain_keys, *active_assignments, nogoods);
    res.conflict.failing_stage = stage_kind;
    res.conflict.reason =
        absl::StrCat("All alternatives pruned by nogoods at ", PipelineStageName(stage_kind));
    res.status = FreshStageCheckStatus::kBlockedNeedsBacktrack;
    return res;
  }

  if (any_advanced) {
    res.status = FreshStageCheckStatus::kNeedsRerunStage;
  }
  return res;
}

bool ValidateStageAdapters(const Stage0EntryAdapter* stage0,
                           const std::vector<std::unique_ptr<PipelineStageAdapter>>& stages,
                           ConflictWitness* out_conflict) {
  bool has_prev = false;
  PipelineStage prev_stage = PipelineStage::kStage0FinalAndGas;
  if (stage0 != nullptr) {
    has_prev = true;
    prev_stage = stage0->Stage();
  }
  for (size_t i = 0; i < stages.size(); ++i) {
    if (stages[i] == nullptr) {
      out_conflict->failing_stage = prev_stage;
      out_conflict->is_global_conflict = true;
      out_conflict->reason = absl::StrCat("Null PipelineStageAdapter at index ", i);
      return false;
    }
    const PipelineStage cur = stages[i]->Stage();
    if (has_prev && static_cast<int>(cur) <= static_cast<int>(prev_stage)) {
      out_conflict->failing_stage = cur;
      out_conflict->is_global_conflict = true;
      out_conflict->reason =
          absl::StrCat("Duplicate or out-of-order PipelineStage ", PipelineStageName(cur),
                       " after ", PipelineStageName(prev_stage));
      return false;
    }
    prev_stage = cur;
    has_prev = true;
  }
  return true;
}

class SingleCandidateStage0Adapter final : public Stage0EntryAdapter {
 public:
  SingleCandidateStage0Adapter(std::function<RtlControlFlowGraph(const Stage0FunctionInput&)> fn,
                               std::string failure_reason)
      : fn_(std::move(fn)), failure_reason_(std::move(failure_reason)) {}

  StageStepOutput Run(const Stage0FunctionInput& input,
                      const StageAssignments& /*assignments*/) const override {
    StageStepOutput out;
    out.cfg = fn_(input);
    out.ok = !out.cfg.rpo_blocks.empty();
    if (!out.ok) {
      out.conflict.failing_stage = Stage();
      out.conflict.is_global_conflict = true;
      out.conflict.reason = failure_reason_;
    }
    return out;
  }

 private:
  std::function<RtlControlFlowGraph(const Stage0FunctionInput&)> fn_;
  std::string failure_reason_;
};

class SingleCandidateStageAdapter final : public PipelineStageAdapter {
 public:
  SingleCandidateStageAdapter(PipelineStage stage,
                              std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> fn,
                              std::string failure_reason)
      : stage_(stage),
        fn_(std::move(fn)),
        failure_reason_(failure_reason.empty()
                            ? absl::StrCat(PipelineStageName(stage), " produced empty CFG")
                            : std::move(failure_reason)) {}

  PipelineStage Stage() const override { return stage_; }

  StageStepOutput Run(const RtlControlFlowGraph& input,
                      const StageAssignments& /*assignments*/) const override {
    StageStepOutput out;
    out.cfg = fn_(input);
    out.ok = !out.cfg.rpo_blocks.empty();
    if (!out.ok) {
      out.conflict.failing_stage = stage_;
      out.conflict.is_global_conflict = true;
      out.conflict.reason = failure_reason_;
    }
    return out;
  }

 private:
  PipelineStage stage_;
  std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> fn_;
  std::string failure_reason_;
};

class LambdaStage0Adapter final : public Stage0EntryAdapter {
 public:
  explicit LambdaStage0Adapter(
      std::function<StageStepOutput(const Stage0FunctionInput&, const StageAssignments&)> fn)
      : fn_(std::move(fn)) {}

  StageStepOutput Run(const Stage0FunctionInput& input,
                      const StageAssignments& assignments) const override {
    return fn_(input, assignments);
  }

 private:
  std::function<StageStepOutput(const Stage0FunctionInput&, const StageAssignments&)> fn_;
};

class LambdaStageAdapter final : public PipelineStageAdapter {
 public:
  LambdaStageAdapter(
      PipelineStage stage,
      std::function<StageStepOutput(const RtlControlFlowGraph&, const StageAssignments&)> fn)
      : stage_(stage), fn_(std::move(fn)) {}

  PipelineStage Stage() const override { return stage_; }

  StageStepOutput Run(const RtlControlFlowGraph& input,
                      const StageAssignments& assignments) const override {
    return fn_(input, assignments);
  }

 private:
  PipelineStage stage_;
  std::function<StageStepOutput(const RtlControlFlowGraph&, const StageAssignments&)> fn_;
};

class GuidedLambdaStageAdapter final : public PipelineStageAdapter {
 public:
  GuidedLambdaStageAdapter(
      PipelineStage stage,
      std::function<StageStepOutput(const RtlControlFlowGraph&, const StageAssignments&,
                                    const StageGuidance&)>
          fn,
      bool accepts_order_refinement)
      : stage_(stage), fn_(std::move(fn)), accepts_order_refinement_(accepts_order_refinement) {}

  PipelineStage Stage() const override { return stage_; }

  StageStepOutput Run(const RtlControlFlowGraph& input,
                      const StageAssignments& assignments) const override {
    return fn_(input, assignments, StageGuidance{});
  }

  bool SupportsInputOrderGuidance() const override { return accepts_order_refinement_; }

  StageStepOutput RunWithGuidance(const RtlControlFlowGraph& input,
                                  const StageAssignments& assignments,
                                  const StageGuidance& guidance) const override {
    return fn_(input, assignments, guidance);
  }

 private:
  PipelineStage stage_;
  std::function<StageStepOutput(const RtlControlFlowGraph&, const StageAssignments&,
                                const StageGuidance&)>
      fn_;
  bool accepts_order_refinement_ = true;
};

// Forward-propagates per-block partial-order constraints `(u, v)` through a
// stage's `output_block_to_input_blocks` and `output_insn_to_input_insn` maps,
// unioning with any new constraints emitted in `step.output_insn_must_precede`.
absl::btree_map<size_t, std::vector<std::pair<size_t, size_t>>> PropagateMustPrecedeForward(
    const absl::btree_map<size_t, std::vector<std::pair<size_t, size_t>>>& in_edges,
    const StageStepOutput& step) {
  absl::btree_map<size_t, std::vector<std::pair<size_t, size_t>>> out_edges;
  const size_t num_out_blocks = step.cfg.rpo_blocks.size();
  for (size_t out_b = 0; out_b < num_out_blocks; ++out_b) {
    absl::btree_set<std::pair<size_t, size_t>> merged;
    if (out_b < step.output_insn_must_precede.size()) {
      for (const auto& e : step.output_insn_must_precede[out_b]) {
        if (e.first != e.second) {
          merged.insert(e);
        }
      }
    }
    if (!in_edges.empty()) {
      size_t in_b = out_b;
      bool valid_block = true;
      if (!step.output_block_to_input_blocks.empty()) {
        if (out_b >= step.output_block_to_input_blocks.size() ||
            step.output_block_to_input_blocks[out_b].size() != 1) {
          valid_block = false;
        } else {
          in_b = *step.output_block_to_input_blocks[out_b].begin();
        }
      }
      if (valid_block) {
        if (const auto it = in_edges.find(in_b); it != in_edges.end() && !it->second.empty()) {
          const bool has_map = !step.output_insn_to_input_insn.empty() &&
                               out_b < step.output_insn_to_input_insn.size() &&
                               !step.output_insn_to_input_insn[out_b].empty();
          if (!has_map) {
            for (const auto& e : it->second) {
              if (e.first != e.second) {
                merged.insert(e);
              }
            }
          } else {
            const std::vector<std::optional<size_t>>& map = step.output_insn_to_input_insn[out_b];
            absl::btree_map<size_t, size_t> in_to_out;
            for (size_t out_i = 0; out_i < map.size(); ++out_i) {
              if (map[out_i].has_value() && !in_to_out.contains(*map[out_i])) {
                in_to_out[*map[out_i]] = out_i;
              }
            }
            for (const auto& [in_u, in_v] : it->second) {
              const auto iu = in_to_out.find(in_u);
              const auto iv = in_to_out.find(in_v);
              if (iu != in_to_out.end() && iv != in_to_out.end() && iu->second != iv->second) {
                merged.insert({iu->second, iv->second});
              }
            }
          }
        }
      }
    }
    if (!merged.empty()) {
      out_edges[out_b].assign(merged.begin(), merged.end());
    }
  }
  return out_edges;
}

// Back-propagates per-block ranked preferred instruction index sequences
// through a stage's `output_block_to_input_blocks` and
// `output_insn_to_input_insn` maps, deduplicating while preserving rank order.
absl::btree_map<size_t, std::vector<std::vector<size_t>>> PropagatePreferredOrdersBackward(
    const absl::btree_map<size_t, std::vector<std::vector<size_t>>>& out_pref,
    const StageStepOutput& step) {
  absl::btree_map<size_t, std::vector<std::vector<size_t>>> in_pref;
  for (const auto& [out_b, out_seqs] : out_pref) {
    if (out_seqs.empty()) {
      continue;
    }
    size_t in_b = out_b;
    if (!step.output_block_to_input_blocks.empty()) {
      if (out_b >= step.output_block_to_input_blocks.size() ||
          step.output_block_to_input_blocks[out_b].size() != 1) {
        continue;
      }
      in_b = *step.output_block_to_input_blocks[out_b].begin();
    }
    const bool has_map = !step.output_insn_to_input_insn.empty() &&
                         out_b < step.output_insn_to_input_insn.size() &&
                         !step.output_insn_to_input_insn[out_b].empty();
    std::vector<std::vector<size_t>> lifted_seqs;
    absl::btree_set<std::vector<size_t>> seen_seqs;
    for (const std::vector<size_t>& out_seq : out_seqs) {
      if (out_seq.empty()) continue;
      std::vector<size_t> lifted;
      if (!has_map) {
        lifted = out_seq;
      } else {
        const std::vector<std::optional<size_t>>& map = step.output_insn_to_input_insn[out_b];
        absl::btree_set<size_t> seen_in;
        lifted.reserve(out_seq.size());
        for (size_t out_idx : out_seq) {
          if (out_idx < map.size() && map[out_idx].has_value() &&
              seen_in.insert(*map[out_idx]).second) {
            lifted.push_back(*map[out_idx]);
          }
        }
      }
      if (!lifted.empty() && seen_seqs.insert(lifted).second) {
        lifted_seqs.push_back(std::move(lifted));
      }
    }
    if (!lifted_seqs.empty()) {
      in_pref[in_b] = std::move(lifted_seqs);
    }
  }
  return in_pref;
}

bool StageHasGuidanceOverridingChoiceForBlock(const StageStepOutput& step,
                                              const StageAssignments& assignments,
                                              size_t block_idx) {
  for (const ChoicePoint& cp : step.choice_points) {
    if (!cp.overrides_input_order_guidance ||
        LookupChoiceAssignment(assignments, cp.choice_id) == 0) {
      continue;
    }
    if (cp.scope.is_global || cp.scope.block_indices.contains(block_idx)) {
      return true;
    }
  }
  return false;
}

size_t CountStageNonZeroChoicesForBlock(const StageStepOutput& step,
                                        const StageAssignments& assignments, size_t block_idx) {
  size_t count = 0;
  for (const ChoicePoint& cp : step.choice_points) {
    if (LookupChoiceAssignment(assignments, cp.choice_id) == 0) {
      continue;
    }
    if (cp.scope.is_global || cp.scope.block_indices.contains(block_idx)) {
      ++count;
    }
  }
  return count;
}

bool StageHasNonZeroChoiceForBlock(const StageStepOutput& step, const StageAssignments& assignments,
                                   size_t block_idx) {
  return CountStageNonZeroChoicesForBlock(step, assignments, block_idx) > 0;
}

size_t CountUpstreamNonZeroChoicesForBlock(
    size_t target_stage, size_t target_block,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    const std::vector<StageAssignments>& active_assignments) {
  size_t count = 0;
  absl::btree_set<size_t> cur_blocks = {target_block};
  for (size_t rev = target_stage; rev > 0; --rev) {
    const size_t s = rev - 1;
    if (!cached_outputs[s].has_value()) {
      break;
    }
    for (const ChoicePoint& cp : cached_outputs[s]->choice_points) {
      if (LookupChoiceAssignment(active_assignments[s], cp.choice_id) == 0) {
        continue;
      }
      bool overlaps = cp.scope.is_global;
      if (!overlaps) {
        for (size_t b : cur_blocks) {
          if (cp.scope.block_indices.contains(b)) {
            overlaps = true;
            break;
          }
        }
      }
      if (overlaps) {
        ++count;
      }
    }
    cur_blocks = MapBlocksOneStageBack(cur_blocks, cached_outputs[s]);
    if (cur_blocks.empty()) {
      break;
    }
  }
  return count;
}

constexpr size_t kMaxGuidanceRefinementsPerBlock = 16;
constexpr size_t kMaxGuidedRefinementsWithLocalChoice = 6;
constexpr size_t kMaxGuidedRefinementsWithMultiChoices = 2;
constexpr size_t kMaxGuidedRefinementsWithDeepMultiChoices = 2;
constexpr size_t kMaxGuidanceRefinementsSingleStageProbe = 6;
constexpr size_t kMaxGuidedRefinementsSingleStageProbeWithLocalChoice = 1;
constexpr size_t kMaxGuidedRefinementsSingleStageProbeWithUpstreamChoice = 2;
constexpr size_t kMaxConsecutiveEmptyOrderFallbacks = 2;
constexpr size_t kMaxGuidanceNoopSkipsPerBlock = 12;
constexpr size_t kMaxGuidanceNoopSkipsWithLocalChoice = 4;

size_t GuidanceRefinementBudgetForBlock(
    size_t target_stage, size_t target_block, const DiscrepancySearchBounds& bounds,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    const std::vector<StageAssignments>& active_assignments) {
  const size_t upstream_nonzero_choices = CountUpstreamNonZeroChoicesForBlock(
      target_stage, target_block, cached_outputs, active_assignments);
  const size_t local_nonzero_choices = CountStageNonZeroChoicesForBlock(
      *cached_outputs[target_stage], active_assignments[target_stage], target_block);
  size_t budget = kMaxGuidanceRefinementsPerBlock;
  if (bounds.max_overlapping_nonzero_choices == 1) {
    if (upstream_nonzero_choices > 0) {
      budget =
          local_nonzero_choices > 0 ? 0 : kMaxGuidedRefinementsSingleStageProbeWithUpstreamChoice;
    } else if (local_nonzero_choices > 0) {
      budget = kMaxGuidedRefinementsSingleStageProbeWithLocalChoice;
    } else {
      budget = kMaxGuidanceRefinementsSingleStageProbe;
    }
  } else {
    const size_t total_nonzero_choices = upstream_nonzero_choices + local_nonzero_choices;
    if (total_nonzero_choices >= 3) {
      budget = kMaxGuidedRefinementsWithDeepMultiChoices;
    } else if (total_nonzero_choices >= 2) {
      budget = kMaxGuidedRefinementsWithMultiChoices;
    } else if (total_nonzero_choices > 0) {
      budget = kMaxGuidedRefinementsWithLocalChoice;
    }
  }
  if (bounds.max_guidance_rounds_override > 0) {
    budget = std::min(budget, bounds.max_guidance_rounds_override);
  }
  return budget;
}

// Returns true iff stage `s` has an active `ChoicePoint` overlapping `blocks`
// (in stage `s`'s output block space) with at least one untried alternative not
// blocked by `bounds` or `nogoods`.
bool StageHasUntriedChoiceForBlocks(
    size_t s, const absl::btree_set<size_t>& blocks, const DiscrepancySearchBounds& bounds,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    const std::vector<StageAssignments>& active_assignments, const NogoodSet& nogoods) {
  if (s >= cached_outputs.size() || !cached_outputs[s].has_value() ||
      cached_outputs[s]->choice_points.empty()) {
    return false;
  }
  for (const ChoicePoint& cp : cached_outputs[s]->choice_points) {
    const size_t effective_alts = (bounds.max_alts_per_choice > 0)
                                      ? std::min(cp.num_alternatives, bounds.max_alts_per_choice)
                                      : cp.num_alternatives;
    if (effective_alts <= 1) {
      continue;
    }
    if (!cp.scope.is_global && !SetsOverlap(cp.scope.block_indices, blocks)) {
      continue;
    }
    const size_t cur_alt = LookupChoiceAssignment(active_assignments[s], cp.choice_id);
    if (cur_alt + 1 >= effective_alts) {
      continue;
    }
    if (bounds.max_overlapping_nonzero_choices > 0 ||
        bounds.max_overlapping_nonzero_choices_per_stage > 0) {
      const EarlierOverlappingChoiceCounts counts = CountEarlierNonZeroChoicesOverlappingScope(
          s, cp.choice_id, cp.scope, cached_outputs, active_assignments);
      if ((bounds.max_overlapping_nonzero_choices > 0 &&
           counts.total >= bounds.max_overlapping_nonzero_choices) ||
          (bounds.max_overlapping_nonzero_choices_per_stage > 0 &&
           counts.same_stage >= bounds.max_overlapping_nonzero_choices_per_stage)) {
        continue;
      }
    }
    const NogoodKey target_key{s, cp.choice_id};
    absl::btree_set<NogoodKey> prefix_keys;
    for (size_t st = 0; st <= s; ++st) {
      if (!cached_outputs[st].has_value()) continue;
      for (const ChoicePoint& earlier : cached_outputs[st]->choice_points) {
        const NogoodKey ek{st, earlier.choice_id};
        if (ek <= target_key) {
          prefix_keys.insert(ek);
        }
      }
    }
    for (size_t next_alt = cur_alt + 1; next_alt < effective_alts; ++next_alt) {
      if (FindViolatedPrefixNogood(nogoods, active_assignments, prefix_keys,
                                   std::make_pair(target_key, next_alt)) == nullptr) {
        return true;
      }
    }
  }
  return false;
}

// Resets downstream `active_assignments` and `conf_keys` strictly after
// `from_stage` whose scopes overlap the forward-propagated `initial_changed`
// blocks so a guided restart at `from_stage` explores downstream choices from
// `alt = 0` under the new guidance.
void ClearDownstreamAssignmentsForBlocks(
    size_t from_stage, const absl::btree_set<size_t>& initial_changed,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    std::vector<StageAssignments>* active_assignments, ConflictKeyMap* conf_keys) {
  absl::btree_set<size_t> cur_changed = initial_changed;
  bool cur_global = false;
  for (size_t i = from_stage + 1; i < active_assignments->size(); ++i) {
    if (cur_global || !cached_outputs[i].has_value()) {
      (*active_assignments)[i].clear();
      for (auto it = conf_keys->begin(); it != conf_keys->end();) {
        if (it->first.first == i) {
          it = conf_keys->erase(it);
        } else {
          ++it;
        }
      }
      cur_global = true;
      continue;
    }
    if (!cached_outputs[i]->output_block_to_input_blocks.empty()) {
      absl::btree_set<size_t> next_changed;
      for (size_t out_b = 0; out_b < cached_outputs[i]->output_block_to_input_blocks.size();
           ++out_b) {
        for (size_t in_b : cached_outputs[i]->output_block_to_input_blocks[out_b]) {
          if (cur_changed.contains(in_b)) {
            next_changed.insert(out_b);
            break;
          }
        }
      }
      cur_changed = std::move(next_changed);
    } else if (!cached_outputs[i - 1].has_value() ||
               cached_outputs[i]->cfg.rpo_blocks.size() !=
                   cached_outputs[i - 1]->cfg.rpo_blocks.size()) {
      cur_global = true;
    }
    for (const ChoicePoint& cp : cached_outputs[i]->choice_points) {
      if (cur_global || cp.scope.is_global || SetsOverlap(cp.scope.block_indices, cur_changed)) {
        (*active_assignments)[i].erase(cp.choice_id);
        conf_keys->erase(NogoodKey{i, cp.choice_id});
      }
    }
  }
}

bool HasUpstreamActiveOrderGuidanceFromEarlierStage(
    size_t below_stage, size_t fail_stage_limit, const absl::btree_set<size_t>& stage_in_blocks,
    const std::vector<bool>& supports_guidance,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    const std::vector<StageGuidance>& stage_guidance,
    const std::vector<absl::btree_map<size_t, size_t>>& guidance_source_stage) {
  absl::btree_set<size_t> cur_blocks = stage_in_blocks;
  for (size_t rev = below_stage; rev > 0 && !cur_blocks.empty(); --rev) {
    const size_t u = rev - 1;
    if (!cached_outputs[u].has_value()) {
      break;
    }
    cur_blocks = MapBlocksOneStageBack(cur_blocks, cached_outputs[u]);
    if (supports_guidance[u]) {
      for (size_t b : cur_blocks) {
        if (stage_guidance[u].preferred_input_insn_order.contains(b)) {
          const auto sit = guidance_source_stage[u].find(b);
          if (sit != guidance_source_stage[u].end() && sit->second < fail_stage_limit) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

// Attempts a pass-agnostic fixed-point refinement step by back-propagating
// `conflict.preferred_block_insn_orders` to the deepest guidance-capable stage.
// Returns `(stage_idx, block_idx)` if a fresh unvisited refinement was
// installed; otherwise clears exhausted guidance entries and returns `nullopt`
// so normal CBJ backtracking takes over.
std::optional<std::pair<size_t, size_t>> TryApplyInputOrderGuidance(
    const ConflictWitness& conflict, size_t fail_stage_limit,
    const std::vector<bool>& supports_guidance, const DiscrepancySearchBounds& bounds,
    const std::optional<std::pair<size_t, size_t>>& last_guided_stage_block,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    const std::vector<StageAssignments>& active_assignments, const NogoodSet& nogoods,
    std::vector<StageGuidance>* stage_guidance,
    std::vector<absl::btree_map<size_t, size_t>>* guidance_source_stage,
    std::vector<absl::btree_map<size_t, absl::btree_set<std::vector<size_t>>>>* seen_guidance,
    std::vector<absl::btree_map<size_t, std::deque<std::vector<size_t>>>>* pending_guidance,
    std::vector<absl::btree_map<size_t, size_t>>* guidance_rounds,
    std::vector<absl::btree_map<size_t, size_t>>* empty_order_fallbacks,
    std::vector<absl::btree_map<size_t, absl::btree_set<std::vector<std::string>>>>*
        seen_guided_block_insns) {
  if (fail_stage_limit == 0) {
    return std::nullopt;
  }
  if (conflict.preferred_block_insn_orders.empty()) {
    if (conflict.blamed_blocks.empty()) {
      return std::nullopt;
    }
    absl::btree_set<size_t> cur_blocks = conflict.blamed_blocks;
    for (size_t rev = fail_stage_limit; rev > 0; --rev) {
      const size_t s = rev - 1;
      if (!cached_outputs[s].has_value()) {
        break;
      }
      if (supports_guidance[s]) {
        const bool multi_block_conflict = (cur_blocks.size() > 1);
        // When a multi-block conflict (e.g. cross-block register allocation)
        // triggers immediately after guiding a specific block `b_last` in
        // `cur_blocks`, refine/revert only `b_last` rather than invalidating
        // unrelated already-converged co-blamed blocks.
        std::vector<size_t> ordered_blocks;
        if (multi_block_conflict && last_guided_stage_block.has_value() &&
            last_guided_stage_block->first == s &&
            cur_blocks.contains(last_guided_stage_block->second) &&
            (*stage_guidance)[s].preferred_input_insn_order.contains(
                last_guided_stage_block->second)) {
          ordered_blocks.push_back(last_guided_stage_block->second);
        } else {
          ordered_blocks.assign(cur_blocks.begin(), cur_blocks.end());
        }
        bool cleared_any = false;
        for (size_t b : ordered_blocks) {
          const auto git = (*stage_guidance)[s].preferred_input_insn_order.find(b);
          if (git == (*stage_guidance)[s].preferred_input_insn_order.end() ||
              StageHasGuidanceOverridingChoiceForBlock(*cached_outputs[s], active_assignments[s],
                                                       b)) {
            continue;
          }
          if (!multi_block_conflict && b < cached_outputs[s]->cfg.rpo_blocks.size()) {
            (*seen_guided_block_insns)[s][b].insert(
                cached_outputs[s]->cfg.rpo_blocks[b].instructions);
          }
          size_t& rounds = (*guidance_rounds)[s][b];
          size_t& fallbacks = (*empty_order_fallbacks)[s][b];
          const size_t max_rounds =
              GuidanceRefinementBudgetForBlock(s, b, bounds, cached_outputs, active_assignments);
          absl::btree_set<std::vector<size_t>>& seen = (*seen_guidance)[s][b];
          std::deque<std::vector<size_t>>& pending = (*pending_guidance)[s][b];
          while (rounds < max_rounds && fallbacks < kMaxConsecutiveEmptyOrderFallbacks &&
                 !pending.empty()) {
            std::vector<size_t> next = std::move(pending.front());
            pending.pop_front();
            if (seen.insert(next).second) {
              ++rounds;
              ++fallbacks;
              (*stage_guidance)[s].preferred_input_insn_order[b] = std::move(next);
              return std::make_pair(s, b);
            }
          }
          if (multi_block_conflict) {
            seen.erase(git->second);
            if (b < cached_outputs[s]->cfg.rpo_blocks.size()) {
              (*seen_guided_block_insns)[s][b].erase(
                  cached_outputs[s]->cfg.rpo_blocks[b].instructions);
            }
            if (rounds > 0) --rounds;
          }
          (*stage_guidance)[s].preferred_input_insn_order.erase(git);
          (*guidance_source_stage)[s].erase(b);
          cleared_any = true;
        }
        if (cleared_any) {
          return std::nullopt;
        }
      }
      if (StageHasUntriedChoiceForBlocks(s, cur_blocks, bounds, cached_outputs, active_assignments,
                                         nogoods)) {
        return std::nullopt;
      }
      cur_blocks = MapBlocksOneStageBack(cur_blocks, cached_outputs[s]);
      if (cur_blocks.empty()) {
        break;
      }
    }
    return std::nullopt;
  }
  absl::btree_map<size_t, std::vector<std::vector<size_t>>> cur_pref =
      conflict.preferred_block_insn_orders;
  bool saw_deeper_untried_choice = false;
  for (size_t rev = fail_stage_limit; rev > 0; --rev) {
    const size_t s = rev - 1;
    if (!cached_outputs[s].has_value()) {
      break;
    }
    absl::btree_set<size_t> stage_out_blocks;
    for (const auto& [out_b, _] : cur_pref) {
      stage_out_blocks.insert(out_b);
    }
    cur_pref = PropagatePreferredOrdersBackward(cur_pref, *cached_outputs[s]);
    if (cur_pref.empty()) {
      break;
    }
    if (!supports_guidance[s]) {
      if (StageHasUntriedChoiceForBlocks(s, stage_out_blocks, bounds, cached_outputs,
                                         active_assignments, nogoods)) {
        saw_deeper_untried_choice = true;
        absl::btree_set<size_t> stage_in_blocks;
        for (const auto& [in_b, _] : cur_pref) {
          stage_in_blocks.insert(in_b);
        }
        if (HasUpstreamActiveOrderGuidanceFromEarlierStage(
                s, fail_stage_limit, stage_in_blocks, supports_guidance, cached_outputs,
                *stage_guidance, *guidance_source_stage)) {
          return std::nullopt;
        }
      }
      continue;
    }
    for (const auto& [b, candidates] : cur_pref) {
      if (StageHasGuidanceOverridingChoiceForBlock(*cached_outputs[s], active_assignments[s], b)) {
        continue;
      }
      if (b < cached_outputs[s]->cfg.rpo_blocks.size()) {
        (*seen_guided_block_insns)[s][b].insert(cached_outputs[s]->cfg.rpo_blocks[b].instructions);
      }
      (*empty_order_fallbacks)[s].erase(b);
      size_t& rounds = (*guidance_rounds)[s][b];
      const size_t max_rounds =
          GuidanceRefinementBudgetForBlock(s, b, bounds, cached_outputs, active_assignments);
      absl::btree_set<std::vector<size_t>>& seen = (*seen_guidance)[s][b];
      std::deque<std::vector<size_t>>& pending = (*pending_guidance)[s][b];
      // Prioritize the top-ranked fresh candidate from the latest conflict for
      // rapid fixed-point convergence while appending fallback siblings so
      // earlier rounds' runner-up candidates are never evicted.
      std::vector<std::vector<size_t>> fresh;
      for (const std::vector<size_t>& cand : candidates) {
        if (!seen.contains(cand)) {
          fresh.push_back(cand);
        }
      }
      if (!fresh.empty()) {
        constexpr size_t kFreshFrontPriority = 4;
        const size_t front_count = std::min(fresh.size(), kFreshFrontPriority);
        for (size_t fi = front_count; fi > 0; --fi) {
          pending.push_front(std::move(fresh[fi - 1]));
        }
        for (size_t fi = front_count; fi < fresh.size(); ++fi) {
          pending.push_back(std::move(fresh[fi]));
        }
      }
      while (pending.size() > kMaxGuidanceRefinementsPerBlock * 4) {
        pending.pop_back();
      }
      while (rounds < max_rounds && !pending.empty()) {
        std::vector<size_t> next = std::move(pending.front());
        pending.pop_front();
        if (seen.insert(next).second) {
          ++rounds;
          (*stage_guidance)[s].preferred_input_insn_order[b] = std::move(next);
          (*guidance_source_stage)[s][b] = fail_stage_limit;
          return std::make_pair(s, b);
        }
      }
      if (!saw_deeper_untried_choice) {
        (*stage_guidance)[s].preferred_input_insn_order.erase(b);
        (*guidance_source_stage)[s].erase(b);
      }
    }
    if (StageHasUntriedChoiceForBlocks(s, stage_out_blocks, bounds, cached_outputs,
                                       active_assignments, nogoods)) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

bool TryApplyDeadNoteOrderGuidance(
    const ConflictWitness& conflict, size_t fail_stage_limit,
    std::vector<StageGuidance>* stage_guidance,
    std::vector<
        absl::btree_map<size_t, absl::btree_set<absl::btree_map<size_t, std::vector<int>>>>>*
        seen_dead_note_guidance,
    size_t* target_stage_out) {
  if (conflict.preferred_block_dead_note_orders.empty() || fail_stage_limit == 0) {
    return false;
  }
  const size_t s = fail_stage_limit - 1;
  bool any_installed = false;
  for (const auto& [b, insn_map] : conflict.preferred_block_dead_note_orders) {
    if (insn_map.empty()) {
      continue;
    }
    auto& seen = (*seen_dead_note_guidance)[s][b];
    if (seen.size() >= kMaxGuidanceRefinementsPerBlock || !seen.insert(insn_map).second) {
      continue;
    }
    (*stage_guidance)[s].preferred_output_dead_note_orders[b] = insn_map;
    any_installed = true;
  }
  if (any_installed) {
    *target_stage_out = s;
  }
  return any_installed;
}

// Returns true if any guidance-capable stage before `fail_stage_limit` still
// holds non-default `preferred_input_insn_order` on a block participating in
// `conflict` (or any block on a global conflict). While such non-default
// guidance is active, an assignment-only nogood is over-broad and must not be
// recorded.
bool ConflictHasActiveGuidanceOnBlamedBlocks(
    const ConflictWitness& conflict, size_t fail_stage_limit,
    const std::vector<bool>& supports_guidance,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    const std::vector<StageGuidance>& stage_guidance) {
  if (conflict.is_global_conflict) {
    for (size_t s = 0; s < fail_stage_limit; ++s) {
      if ((supports_guidance[s] && !stage_guidance[s].preferred_input_insn_order.empty()) ||
          !stage_guidance[s].preferred_output_dead_note_orders.empty()) {
        return true;
      }
    }
    return false;
  }
  absl::btree_set<size_t> cur_blocks = conflict.blamed_blocks;
  for (size_t rev = fail_stage_limit; rev > 0; --rev) {
    const size_t s = rev - 1;
    if (!cached_outputs[s].has_value()) {
      break;
    }
    for (size_t b : cur_blocks) {
      if ((supports_guidance[s] && stage_guidance[s].preferred_input_insn_order.contains(b)) ||
          stage_guidance[s].preferred_output_dead_note_orders.contains(b)) {
        return true;
      }
    }
    cur_blocks = MapBlocksOneStageBack(cur_blocks, cached_outputs[s]);
    if (cur_blocks.empty()) {
      break;
    }
  }
  return false;
}

// Clears per-block guidance state on stages strictly downstream of
// `from_stage`, propagating `initial_changed` forward via block provenance so
// already-converged guidance on unrelated blocks survives.
void ClearDownstreamStageGuidance(
    size_t from_stage, const absl::btree_set<size_t>& initial_changed, bool initial_global,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    std::vector<StageGuidance>* stage_guidance,
    std::vector<absl::btree_map<size_t, size_t>>* guidance_source_stage,
    std::vector<absl::btree_map<size_t, absl::btree_set<std::vector<size_t>>>>* seen_guidance,
    std::vector<absl::btree_map<size_t, std::deque<std::vector<size_t>>>>* pending_guidance,
    std::vector<absl::btree_map<size_t, size_t>>* guidance_rounds,
    std::vector<absl::btree_map<size_t, size_t>>* empty_order_fallbacks,
    std::vector<absl::btree_map<size_t, absl::btree_set<std::vector<std::string>>>>*
        seen_guided_block_insns,
    std::vector<absl::btree_map<size_t, size_t>>* guidance_noop_skips,
    std::vector<
        absl::btree_map<size_t, absl::btree_set<absl::btree_map<size_t, std::vector<int>>>>>*
        seen_dead_note_guidance) {
  const size_t num_stages = stage_guidance->size();
  absl::btree_set<size_t> cur_changed = initial_changed;
  bool cur_global = initial_global;
  for (size_t i = from_stage + 1; i < num_stages; ++i) {
    if (cur_global) {
      (*stage_guidance)[i].preferred_input_insn_order.clear();
      (*stage_guidance)[i].preferred_output_dead_note_orders.clear();
      (*guidance_source_stage)[i].clear();
      (*seen_guidance)[i].clear();
      (*pending_guidance)[i].clear();
      (*guidance_rounds)[i].clear();
      (*empty_order_fallbacks)[i].clear();
      (*seen_guided_block_insns)[i].clear();
      (*guidance_noop_skips)[i].clear();
      (*seen_dead_note_guidance)[i].clear();
    } else {
      for (size_t cb : cur_changed) {
        (*stage_guidance)[i].preferred_input_insn_order.erase(cb);
        (*stage_guidance)[i].preferred_output_dead_note_orders.erase(cb);
        (*guidance_source_stage)[i].erase(cb);
        (*seen_guidance)[i].erase(cb);
        (*pending_guidance)[i].erase(cb);
        (*guidance_rounds)[i].erase(cb);
        (*empty_order_fallbacks)[i].erase(cb);
        (*seen_guided_block_insns)[i].erase(cb);
        (*guidance_noop_skips)[i].erase(cb);
        (*seen_dead_note_guidance)[i].erase(cb);
      }
      if (cached_outputs[i].has_value() &&
          !cached_outputs[i]->output_block_to_input_blocks.empty()) {
        absl::btree_set<size_t> next_changed;
        for (size_t out_b = 0; out_b < cached_outputs[i]->output_block_to_input_blocks.size();
             ++out_b) {
          for (size_t in_b : cached_outputs[i]->output_block_to_input_blocks[out_b]) {
            if (cur_changed.contains(in_b)) {
              next_changed.insert(out_b);
              break;
            }
          }
        }
        cur_changed = std::move(next_changed);
      } else if (!cached_outputs[i].has_value() || !cached_outputs[i - 1].has_value() ||
                 cached_outputs[i]->cfg.rpo_blocks.size() !=
                     cached_outputs[i - 1]->cfg.rpo_blocks.size()) {
        cur_global = true;
      }
    }
  }
}

void PopulateSkipOrderGuidanceBlocks(
    size_t stage_idx, size_t num_input_blocks, const std::vector<bool>& supports_guidance,
    const DiscrepancySearchBounds& bounds,
    const std::vector<std::optional<StageStepOutput>>& cached_outputs,
    const std::vector<StageAssignments>& active_assignments,
    const std::vector<absl::btree_map<size_t, size_t>>& guidance_rounds, StageGuidance* out) {
  bool any_upstream_guided = false;
  for (size_t rev = stage_idx; rev > 0; --rev) {
    if (supports_guidance[rev - 1] && cached_outputs[rev - 1].has_value()) {
      any_upstream_guided = true;
      break;
    }
  }
  if (!any_upstream_guided) {
    return;
  }
  for (size_t b = 0; b < num_input_blocks; ++b) {
    absl::btree_set<size_t> mapped = {b};
    bool saw_mapped_guided_stage = false;
    bool any_budget_remaining = false;
    for (size_t rev = stage_idx; rev > 0 && !mapped.empty(); --rev) {
      const size_t gs = rev - 1;
      if (!cached_outputs[gs].has_value()) {
        break;
      }
      if (supports_guidance[gs]) {
        saw_mapped_guided_stage = true;
        const auto& gs_rounds = guidance_rounds[gs];
        for (size_t gb : mapped) {
          if (StageHasGuidanceOverridingChoiceForBlock(*cached_outputs[gs], active_assignments[gs],
                                                       gb)) {
            continue;
          }
          const auto rit = gs_rounds.find(gb);
          const size_t rounds = (rit != gs_rounds.end()) ? rit->second : 0;
          const size_t max_rounds =
              GuidanceRefinementBudgetForBlock(gs, gb, bounds, cached_outputs, active_assignments);
          if (rounds < max_rounds) {
            any_budget_remaining = true;
            break;
          }
        }
        if (any_budget_remaining) {
          break;
        }
      }
      mapped = MapBlocksOneStageBack(mapped, cached_outputs[gs]);
    }
    if (saw_mapped_guided_stage && !any_budget_remaining) {
      out->skip_order_guidance_blocks.insert(b);
    }
  }
}

PipelineSearchResult SolvePipelineImpl(
    const std::vector<PipelineStage>& stage_kinds, const std::vector<bool>& supports_guidance,
    const std::function<StageStepOutput(size_t, const RtlControlFlowGraph*, const StageAssignments&,
                                        const StageGuidance&)>& run_stage,
    const RtlControlFlowGraph* initial_cfg, const PipelineSearchOptions& options,
    const DiscrepancySearchBounds& bounds) {
  PipelineSearchResult result;
  const size_t num_stages = stage_kinds.size();
  if (num_stages == 0) {
    result.ok = true;
    if (initial_cfg != nullptr) {
      result.final_cfg = *initial_cfg;
    }
    return result;
  }

  std::vector<StageAssignments> active_assignments(num_stages);
  std::vector<StageGuidance> stage_guidance(num_stages);
  std::vector<absl::btree_map<size_t, size_t>> guidance_source_stage(num_stages);
  std::vector<absl::btree_map<size_t, absl::btree_set<std::vector<size_t>>>> seen_guidance(
      num_stages);
  std::vector<absl::btree_map<size_t, std::deque<std::vector<size_t>>>> pending_guidance(
      num_stages);
  std::vector<absl::btree_map<size_t, size_t>> guidance_rounds(num_stages);
  std::vector<absl::btree_map<size_t, size_t>> empty_order_fallbacks(num_stages);
  std::vector<absl::btree_map<size_t, absl::btree_set<std::vector<std::string>>>>
      seen_guided_block_insns(num_stages);
  std::vector<absl::btree_map<size_t, size_t>> guidance_noop_skips(num_stages);
  std::vector<absl::btree_map<size_t, absl::btree_set<absl::btree_map<size_t, std::vector<int>>>>>
      seen_dead_note_guidance(num_stages);
  std::optional<std::pair<size_t, size_t>> last_guided_stage_block;
  std::optional<StageStepOutput> precomputed_step;
  size_t precomputed_stage = 0;
  std::vector<std::optional<StageStepOutput>> cached_outputs(num_stages);
  std::vector<absl::btree_map<size_t, std::vector<std::pair<size_t, size_t>>>> cached_must_precede(
      num_stages);
  NogoodSet nogoods;
  ConflictKeyMap conf_keys;
  size_t start_stage = 0;
  std::optional<PipelineSearchResult> best_fallback_result;
  size_t refinement_backtracks_used = 0;
  size_t refinement_stage_evals_used = 0;
  constexpr size_t kMaxRefinementBacktracks = 48;
  constexpr size_t kMaxRefinementStageEvals = 256;
  auto return_fallback_or_result = [&]() -> PipelineSearchResult {
    if (best_fallback_result.has_value()) {
      best_fallback_result->stats = result.stats;
      best_fallback_result->stats.budget_exhausted = false;
      best_fallback_result->last_conflict = result.last_conflict;
      return std::move(*best_fallback_result);
    }
    return result;
  };

  while (true) {
    bool failed = false;
    bool is_refinement_step = false;
    size_t fail_stage_limit = 0;
    bool has_seeded_explain = false;
    absl::btree_set<NogoodKey> seeded_explain_keys;
    absl::btree_set<NogoodKey> seeded_exhausted_keys;
    ConflictWitness current_conflict;

    size_t s = start_stage;
    while (s < num_stages) {
      const RtlControlFlowGraph* prev_cfg = (s == 0) ? initial_cfg : &cached_outputs[s - 1]->cfg;
      StageStepOutput step;
      if (precomputed_step.has_value() && precomputed_stage == s) {
        step = std::move(*precomputed_step);
        precomputed_step.reset();
      } else {
        if (result.stats.stage_evals >= options.max_stage_evaluations ||
            (best_fallback_result.has_value() &&
             refinement_stage_evals_used >= kMaxRefinementStageEvals)) {
          if (!best_fallback_result.has_value()) {
            result.stats.budget_exhausted = true;
            result.last_conflict.failing_stage = stage_kinds[s];
            result.last_conflict.is_global_conflict = true;
            result.last_conflict.reason = "Exceeded max_stage_evaluations budget";
          }
          return return_fallback_or_result();
        }
        ++result.stats.stage_evals;
        ++result.stats.per_stage_evals[stage_kinds[s]];
        if (best_fallback_result.has_value()) {
          ++refinement_stage_evals_used;
        }
        StageGuidance effective_guidance = stage_guidance[s];
        if (s > 0 && !cached_must_precede[s - 1].empty()) {
          effective_guidance.input_insn_must_precede = cached_must_precede[s - 1];
        }
        const DiscrepancySearchBounds step_bounds =
            best_fallback_result.has_value() ? DiscrepancySearchBounds{} : bounds;
        if (step_bounds.max_overlapping_nonzero_choices > 0 && s > 0 && supports_guidance[s] &&
            prev_cfg != nullptr && active_assignments[s].empty()) {
          for (size_t b = 0; b < prev_cfg->rpo_blocks.size(); ++b) {
            if (CountUpstreamNonZeroChoicesForBlock(s, b, cached_outputs, active_assignments) >=
                step_bounds.max_overlapping_nonzero_choices) {
              effective_guidance.suppress_choice_blocks.insert(b);
            }
          }
        }
        if (s > 0 && prev_cfg != nullptr) {
          PopulateSkipOrderGuidanceBlocks(s, prev_cfg->rpo_blocks.size(), supports_guidance,
                                          step_bounds, cached_outputs, active_assignments,
                                          guidance_rounds, &effective_guidance);
        }
        step = run_stage(s, prev_cfg, active_assignments[s], effective_guidance);
      }
      if (!step.ok) {
        current_conflict = std::move(step.conflict);
        current_conflict.failing_stage = stage_kinds[s];
        if (current_conflict.reason.empty()) {
          current_conflict.reason = absl::StrCat(PipelineStageName(stage_kinds[s]), " failed");
        }
        result.last_conflict = current_conflict;
        failed = true;
        fail_stage_limit = s;
        break;
      }

      if (s > 0 && !cached_must_precede[s - 1].empty()) {
        cached_must_precede[s] = PropagateMustPrecedeForward(cached_must_precede[s - 1], step);
      } else if (!step.output_insn_must_precede.empty()) {
        static const absl::btree_map<size_t, std::vector<std::pair<size_t, size_t>>> empty_edges;
        cached_must_precede[s] = PropagateMustPrecedeForward(empty_edges, step);
      } else {
        cached_must_precede[s].clear();
      }
      cached_outputs[s] = std::move(step);

      FreshStageCheckResult check = CheckFreshStageChoicesAndNogoods(
          s, stage_kinds[s], cached_outputs, stage_kinds,
          options.enable_conflict_directed_backjumping,
          best_fallback_result.has_value() ? size_t{0} : bounds.max_alts_per_choice,
          &active_assignments, &nogoods, &conf_keys, &result.stats);
      if (check.status == FreshStageCheckStatus::kNeedsRerunStage) {
        cached_outputs[s].reset();
        continue;
      }
      if (check.status == FreshStageCheckStatus::kBlockedNeedsBacktrack) {
        current_conflict = std::move(check.conflict);
        result.last_conflict = current_conflict;
        has_seeded_explain = true;
        seeded_explain_keys = std::move(check.explain_keys);
        seeded_exhausted_keys = std::move(check.exhausted_keys);
        failed = true;
        fail_stage_limit = s + 1;
        break;
      }
      ++s;
    }

    if (!failed) {
      std::optional<size_t> ref_stage;
      for (size_t rev = num_stages; rev > 0; --rev) {
        if (cached_outputs[rev - 1]->refinement_conflict.has_value()) {
          ref_stage = rev - 1;
          break;
        }
      }
      PipelineSearchResult valid_solution;
      valid_solution.ok = true;
      valid_solution.final_cfg = cached_outputs.back()->cfg;
      valid_solution.stats = result.stats;
      valid_solution.last_conflict = result.last_conflict;
      for (size_t i = 0; i < num_stages; ++i) {
        valid_solution.stage_cfgs[stage_kinds[i]] = cached_outputs[i]->cfg;
        valid_solution.chosen_assignments[stage_kinds[i]] = active_assignments[i];
      }
      if (!ref_stage.has_value()) {
        return valid_solution;
      }
      best_fallback_result = std::move(valid_solution);
      const ConflictWitness& ref_witness = *cached_outputs[*ref_stage]->refinement_conflict;
      result.last_conflict = ref_witness;
      if (result.stats.backtracks >= options.max_backtracks ||
          refinement_backtracks_used >= kMaxRefinementBacktracks ||
          refinement_stage_evals_used >= kMaxRefinementStageEvals) {
        return return_fallback_or_result();
      }
      const std::vector<ActiveChoice> ref_active =
          CollectActiveChoices(cached_outputs, *ref_stage, stage_kinds, /*max_alts_per_choice=*/0);
      absl::btree_set<NogoodKey> strict_explain =
          BuildStrictScopedExplainKeys(ref_active, ref_witness, *ref_stage, cached_outputs);
      if (strict_explain.empty()) {
        return return_fallback_or_result();
      }
      RecordNogoodForKeys(strict_explain, active_assignments, &nogoods);
      current_conflict = ref_witness;
      has_seeded_explain = true;
      seeded_explain_keys = std::move(strict_explain);
      fail_stage_limit = *ref_stage;
      is_refinement_step = true;
    }

    if (result.stats.backtracks >= options.max_backtracks ||
        (best_fallback_result.has_value() &&
         refinement_backtracks_used >= kMaxRefinementBacktracks)) {
      if (!best_fallback_result.has_value()) {
        result.stats.budget_exhausted = true;
      }
      return return_fallback_or_result();
    }

    if (!has_seeded_explain) {
      size_t dead_note_stage = 0;
      if (TryApplyDeadNoteOrderGuidance(current_conflict, fail_stage_limit, &stage_guidance,
                                        &seen_dead_note_guidance, &dead_note_stage)) {
        ++result.stats.backtracks;
        if (best_fallback_result.has_value()) {
          ++refinement_backtracks_used;
        }
        precomputed_step.reset();
        for (size_t i = dead_note_stage; i < num_stages; ++i) {
          cached_outputs[i].reset();
          cached_must_precede[i].clear();
        }
        start_stage = dead_note_stage;
        continue;
      }
      const bool from_multi_block_empty_order =
          current_conflict.preferred_block_insn_orders.empty() &&
          current_conflict.blamed_blocks.size() > 1;
      bool applied_guided_step = false;
      const DiscrepancySearchBounds active_bounds =
          best_fallback_result.has_value() ? DiscrepancySearchBounds{} : bounds;
      while (true) {
        const std::optional<std::pair<size_t, size_t>> guided_target = TryApplyInputOrderGuidance(
            current_conflict, fail_stage_limit, supports_guidance, active_bounds,
            last_guided_stage_block, cached_outputs, active_assignments, nogoods, &stage_guidance,
            &guidance_source_stage, &seen_guidance, &pending_guidance, &guidance_rounds,
            &empty_order_fallbacks, &seen_guided_block_insns);
        if (!guided_target.has_value()) {
          break;
        }
        const size_t guided_stage = guided_target->first;
        const size_t gb = guided_target->second;
        const RtlControlFlowGraph* prev_cfg =
            (guided_stage == 0) ? initial_cfg : &cached_outputs[guided_stage - 1]->cfg;
        std::optional<StageStepOutput> fresh_step;
        while (true) {
          StageGuidance effective_guidance = stage_guidance[guided_stage];
          if (guided_stage > 0 && !cached_must_precede[guided_stage - 1].empty()) {
            effective_guidance.input_insn_must_precede = cached_must_precede[guided_stage - 1];
          }
          if (active_bounds.max_overlapping_nonzero_choices > 0 && guided_stage > 0 &&
              prev_cfg != nullptr && active_assignments[guided_stage].empty()) {
            for (size_t b = 0; b < prev_cfg->rpo_blocks.size(); ++b) {
              if (CountUpstreamNonZeroChoicesForBlock(guided_stage, b, cached_outputs,
                                                      active_assignments) >=
                  active_bounds.max_overlapping_nonzero_choices) {
                effective_guidance.suppress_choice_blocks.insert(b);
              }
            }
          }
          if (guided_stage > 0 && prev_cfg != nullptr) {
            PopulateSkipOrderGuidanceBlocks(
                guided_stage, prev_cfg->rpo_blocks.size(), supports_guidance, active_bounds,
                cached_outputs, active_assignments, guidance_rounds, &effective_guidance);
          }
          if (result.stats.stage_evals >= options.max_stage_evaluations ||
              (best_fallback_result.has_value() &&
               refinement_stage_evals_used >= kMaxRefinementStageEvals)) {
            if (!best_fallback_result.has_value()) {
              result.stats.budget_exhausted = true;
              result.last_conflict.failing_stage = stage_kinds[guided_stage];
              result.last_conflict.is_global_conflict = true;
              result.last_conflict.reason = "Exceeded max_stage_evaluations budget";
            }
            return return_fallback_or_result();
          }
          ++result.stats.stage_evals;
          ++result.stats.per_stage_evals[stage_kinds[guided_stage]];
          if (best_fallback_result.has_value()) {
            ++refinement_stage_evals_used;
          }
          StageStepOutput probe = run_stage(guided_stage, prev_cfg,
                                            active_assignments[guided_stage], effective_guidance);
          const bool is_dup = probe.ok && gb < probe.cfg.rpo_blocks.size() &&
                              !seen_guided_block_insns[guided_stage][gb]
                                   .insert(probe.cfg.rpo_blocks[gb].instructions)
                                   .second;
          if (!is_dup) {
            fresh_step = std::move(probe);
            break;
          }
          auto& pending = pending_guidance[guided_stage][gb];
          auto& seen = seen_guidance[guided_stage][gb];
          size_t& skips = guidance_noop_skips[guided_stage][gb];
          const bool has_local_choice =
              cached_outputs[guided_stage].has_value() &&
              StageHasNonZeroChoiceForBlock(*cached_outputs[guided_stage],
                                            active_assignments[guided_stage], gb);
          const size_t max_noop_skips = has_local_choice ? kMaxGuidanceNoopSkipsWithLocalChoice
                                                         : kMaxGuidanceNoopSkipsPerBlock;
          bool installed_next = false;
          while (skips < max_noop_skips && !pending.empty()) {
            std::vector<size_t> next = std::move(pending.front());
            pending.pop_front();
            if (seen.insert(next).second) {
              ++skips;
              stage_guidance[guided_stage].preferred_input_insn_order[gb] = std::move(next);
              installed_next = true;
              break;
            }
          }
          if (!installed_next) {
            stage_guidance[guided_stage].preferred_input_insn_order.erase(gb);
            guidance_source_stage[guided_stage].erase(gb);
            if (!from_multi_block_empty_order) {
              guidance_rounds[guided_stage][gb] = kMaxGuidanceRefinementsPerBlock;
            }
            break;
          }
        }
        if (fresh_step.has_value()) {
          ++result.stats.backtracks;
          if (best_fallback_result.has_value()) {
            ++refinement_backtracks_used;
          }
          last_guided_stage_block = std::make_pair(guided_stage, gb);
          precomputed_stage = guided_stage;
          precomputed_step = std::move(*fresh_step);
          ClearDownstreamStageGuidance(guided_stage, {gb}, /*initial_global=*/false, cached_outputs,
                                       &stage_guidance, &guidance_source_stage, &seen_guidance,
                                       &pending_guidance, &guidance_rounds, &empty_order_fallbacks,
                                       &seen_guided_block_insns, &guidance_noop_skips,
                                       &seen_dead_note_guidance);
          ClearDownstreamAssignmentsForBlocks(guided_stage, {gb}, cached_outputs,
                                              &active_assignments, &conf_keys);
          for (size_t i = guided_stage; i < num_stages; ++i) {
            cached_outputs[i].reset();
            cached_must_precede[i].clear();
          }
          start_stage = guided_stage;
          applied_guided_step = true;
          break;
        }
      }
      if (applied_guided_step) {
        continue;
      }
      last_guided_stage_block.reset();
    }

    const DiscrepancySearchBounds effective_bounds =
        (is_refinement_step || best_fallback_result.has_value()) ? DiscrepancySearchBounds{}
                                                                 : bounds;
    const std::vector<ActiveChoice> active = CollectActiveChoices(
        cached_outputs, fail_stage_limit, stage_kinds, effective_bounds.max_alts_per_choice);
    const bool allow_record_nogoods =
        is_refinement_step ||
        !ConflictHasActiveGuidanceOnBlamedBlocks(current_conflict, fail_stage_limit,
                                                 supports_guidance, cached_outputs, stage_guidance);
    absl::btree_set<NogoodKey> explain_keys;
    if (has_seeded_explain) {
      explain_keys = std::move(seeded_explain_keys);
    } else {
      explain_keys =
          BuildInitialExplainKeys(active, current_conflict, fail_stage_limit, cached_outputs,
                                  options.enable_conflict_directed_backjumping);
      if (allow_record_nogoods) {
        RecordNogoodForKeys(explain_keys, active_assignments, &nogoods);
      }
    }

    const std::vector<StageAssignments> prev_assignments = active_assignments;
    const std::optional<size_t> resume_stage = TryBacktrackFromExplain(
        active, std::move(explain_keys), std::move(seeded_exhausted_keys),
        options.enable_conflict_directed_backjumping, effective_bounds, cached_outputs,
        &active_assignments, &nogoods, &conf_keys, &result.stats, allow_record_nogoods);
    if (!resume_stage.has_value()) {
      return return_fallback_or_result();
    }

    ++result.stats.backtracks;
    if (best_fallback_result.has_value()) {
      ++refinement_backtracks_used;
    }
    precomputed_step.reset();
    absl::btree_set<size_t> changed_blocks;
    bool global_changed = !cached_outputs[*resume_stage].has_value();
    if (cached_outputs[*resume_stage].has_value()) {
      // If any choice on `*resume_stage` changed, clear stale guidance state on
      // affected blocks so non-overriding structural choices get a fresh
      // guidance pass, while overriding choices supersede guidance cleanly.
      for (const ChoicePoint& cp : cached_outputs[*resume_stage]->choice_points) {
        if (LookupChoiceAssignment(prev_assignments[*resume_stage], cp.choice_id) !=
            LookupChoiceAssignment(active_assignments[*resume_stage], cp.choice_id)) {
          if (cp.scope.is_global) {
            global_changed = true;
          } else {
            changed_blocks.insert(cp.scope.block_indices.begin(), cp.scope.block_indices.end());
          }
        }
      }
      if (global_changed) {
        stage_guidance[*resume_stage].preferred_input_insn_order.clear();
        stage_guidance[*resume_stage].preferred_output_dead_note_orders.clear();
        guidance_source_stage[*resume_stage].clear();
        seen_guidance[*resume_stage].clear();
        pending_guidance[*resume_stage].clear();
        guidance_rounds[*resume_stage].clear();
        empty_order_fallbacks[*resume_stage].clear();
        seen_guided_block_insns[*resume_stage].clear();
        guidance_noop_skips[*resume_stage].clear();
        seen_dead_note_guidance[*resume_stage].clear();
      } else {
        for (size_t cb : changed_blocks) {
          stage_guidance[*resume_stage].preferred_input_insn_order.erase(cb);
          stage_guidance[*resume_stage].preferred_output_dead_note_orders.erase(cb);
          guidance_source_stage[*resume_stage].erase(cb);
          seen_guidance[*resume_stage].erase(cb);
          pending_guidance[*resume_stage].erase(cb);
          guidance_rounds[*resume_stage].erase(cb);
          empty_order_fallbacks[*resume_stage].erase(cb);
          // Do NOT erase `seen_guided_block_insns[*resume_stage][cb]`: the
          // upstream input to `*resume_stage` did not change, so any guided
          // output of block `cb` already evaluated and rejected downstream is
          // guaranteed by Markovian determinism to fail identically again.
          guidance_noop_skips[*resume_stage].erase(cb);
          seen_dead_note_guidance[*resume_stage].erase(cb);
        }
      }
    }
    ClearDownstreamStageGuidance(*resume_stage, changed_blocks, global_changed, cached_outputs,
                                 &stage_guidance, &guidance_source_stage, &seen_guidance,
                                 &pending_guidance, &guidance_rounds, &empty_order_fallbacks,
                                 &seen_guided_block_insns, &guidance_noop_skips,
                                 &seen_dead_note_guidance);
    for (size_t i = *resume_stage; i < num_stages; ++i) {
      cached_outputs[i].reset();
      cached_must_precede[i].clear();
    }
    start_stage = *resume_stage;
  }
}

PipelineSearchResult SolvePipelineWithDiscrepancyProbe(
    const std::vector<PipelineStage>& stage_kinds, const std::vector<bool>& supports_guidance,
    const std::function<StageStepOutput(size_t, const RtlControlFlowGraph*, const StageAssignments&,
                                        const StageGuidance&)>& run_stage,
    const RtlControlFlowGraph* initial_cfg, const PipelineSearchOptions& options) {
  auto merge_stats = [](const PipelineSearchStats& src, PipelineSearchStats* dst) {
    dst->backtracks += src.backtracks;
    dst->stage_evals += src.stage_evals;
    dst->nogood_prunes += src.nogood_prunes;
    for (const auto& [st, cnt] : src.per_stage_evals) {
      dst->per_stage_evals[st] += cnt;
    }
  };
  const bool any_guided =
      std::any_of(supports_guidance.begin(), supports_guidance.end(), [](bool v) { return v; });
  if (options.enable_discrepancy_first_probe && options.enable_conflict_directed_backjumping &&
      any_guided && stage_kinds.size() >= 3 && options.max_backtracks >= 16) {
    absl::btree_map<size_t, size_t> max_alts_by_stage;
    auto probe_run = [&](size_t s, const RtlControlFlowGraph* prev, const StageAssignments& a,
                         const StageGuidance& g) -> StageStepOutput {
      StageStepOutput out = run_stage(s, prev, a, g);
      for (const ChoicePoint& cp : out.choice_points) {
        if (cp.num_alternatives > 1) {
          size_t& m = max_alts_by_stage[s];
          m = std::max(m, cp.num_alternatives);
        }
      }
      return out;
    };
    PipelineSearchOptions probe_opts = options;
    probe_opts.max_backtracks = std::min(options.max_backtracks, size_t{192});
    probe_opts.max_stage_evaluations = std::min(options.max_stage_evaluations, size_t{768});
    PipelineSearchResult probe_res =
        SolvePipelineImpl(stage_kinds, supports_guidance, probe_run, initial_cfg, probe_opts,
                          DiscrepancySearchBounds{.max_overlapping_nonzero_choices = 1});
    if (probe_res.ok || probe_res.stats.backtracks == 0) {
      return probe_res;
    }

    // Pass 2 (bounded discrepancy-2 LDS probe): when 2+ stages emit choices
    // and any stage has a wide tail (`> kLdsAltCap` alternatives), explore
    // top-ranked cross-stage pairs (at most 1 non-zero choice per stage,
    // capped guidance rounds) before unrestricted DFS so wide single-stage
    // tails or deep guidance/multi-choice nests cannot starve cross-stage pairs.
    constexpr size_t kLdsAltCap = 8;
    bool has_wide_stage = false;
    if (max_alts_by_stage.size() >= 2) {
      for (const auto& [s, max_alts] : max_alts_by_stage) {
        if (max_alts > kLdsAltCap) {
          has_wide_stage = true;
          break;
        }
      }
    }
    std::optional<PipelineSearchStats> lds_stats;
    if (has_wide_stage) {
      PipelineSearchOptions lds_opts = options;
      lds_opts.max_backtracks = std::min(options.max_backtracks, size_t{192});
      lds_opts.max_stage_evaluations = std::min(options.max_stage_evaluations, size_t{768});
      PipelineSearchResult lds_res =
          SolvePipelineImpl(stage_kinds, supports_guidance, run_stage, initial_cfg, lds_opts,
                            DiscrepancySearchBounds{
                                .max_overlapping_nonzero_choices = 2,
                                .max_overlapping_nonzero_choices_per_stage = 1,
                                .max_alts_per_choice = kLdsAltCap,
                                .max_guidance_rounds_override = 2,
                            });
      if (lds_res.ok) {
        merge_stats(probe_res.stats, &lds_res.stats);
        return lds_res;
      }
      lds_stats = std::move(lds_res.stats);

      // Pass 2b (bounded discrepancy-3 LDS probe): when 3+ distinct stages emit
      // choices and any stage has a wide tail (`> kLdsAltCap`), probe
      // top-ranked cross-stage triples before unrestricted DFS so wide
      // intermediate tails cannot starve combinations.
      if (max_alts_by_stage.size() >= 3) {
        PipelineSearchOptions lds3_opts = options;
        lds3_opts.max_backtracks = std::min(options.max_backtracks, size_t{128});
        lds3_opts.max_stage_evaluations = std::min(options.max_stage_evaluations, size_t{768});
        PipelineSearchResult lds3_res =
            SolvePipelineImpl(stage_kinds, supports_guidance, run_stage, initial_cfg, lds3_opts,
                              DiscrepancySearchBounds{
                                  .max_overlapping_nonzero_choices = 3,
                                  .max_overlapping_nonzero_choices_per_stage = 1,
                                  .max_alts_per_choice = kLdsAltCap,
                                  .max_guidance_rounds_override = 2,
                              });
        if (lds3_res.ok) {
          merge_stats(probe_res.stats, &lds3_res.stats);
          merge_stats(*lds_stats, &lds3_res.stats);
          return lds3_res;
        }
        merge_stats(lds3_res.stats, &*lds_stats);
      }
    }

    PipelineSearchResult full_res = SolvePipelineImpl(
        stage_kinds, supports_guidance, run_stage, initial_cfg, options, DiscrepancySearchBounds{});
    merge_stats(probe_res.stats, &full_res.stats);
    if (lds_stats.has_value()) {
      merge_stats(*lds_stats, &full_res.stats);
    }
    return full_res;
  }
  return SolvePipelineImpl(stage_kinds, supports_guidance, run_stage, initial_cfg, options,
                           DiscrepancySearchBounds{});
}

}  // namespace

std::string_view PipelineStageName(PipelineStage stage) {
  switch (stage) {
    case PipelineStage::kStage0FinalAndGas:
      return "Stage0FinalAndGas";
    case PipelineStage::kStage1DbrSchedule:
      return "Stage1DbrSchedule";
    case PipelineStage::kStage2Jump2CrossJump:
      return "Stage2Jump2CrossJump";
    case PipelineStage::kStage3Sched2PostReload:
      return "Stage3Sched2PostReload";
    case PipelineStage::kStage4GregReload:
      return "Stage4GregReload";
    case PipelineStage::kStage5LregLocalAlloc:
      return "Stage5LregLocalAlloc";
    case PipelineStage::kStage6Sched1PreAlloc:
      return "Stage6Sched1PreAlloc";
    case PipelineStage::kStage7Combine:
      return "Stage7Combine";
    case PipelineStage::kStage8Flow:
      return "Stage8Flow";
    case PipelineStage::kStage9Cse2:
      return "Stage9Cse2";
    case PipelineStage::kStage10Loop:
      return "Stage10Loop";
    case PipelineStage::kStage11Cse1:
      return "Stage11Cse1";
    case PipelineStage::kStage12Jump1:
      return "Stage12Jump1";
    case PipelineStage::kStage13Expand:
      return "Stage13Expand";
  }
  return "UnknownStage";
}

bool ChoiceScope::Overlaps(const ConflictWitness& witness) const {
  if (is_global || witness.is_global_conflict) {
    return true;
  }
  return SetsOverlap(block_indices, witness.blamed_blocks) ||
         SetsOverlap(hard_regs, witness.blamed_hard_regs) ||
         SetsOverlap(pseudo_regs, witness.blamed_pseudos);
}

bool ChoiceScope::OverlapsScope(const ChoiceScope& other) const {
  if (is_global || other.is_global) {
    return true;
  }
  return SetsOverlap(block_indices, other.block_indices) ||
         SetsOverlap(hard_regs, other.hard_regs) || SetsOverlap(pseudo_regs, other.pseudo_regs);
}

std::unique_ptr<Stage0EntryAdapter> MakeSingleCandidateStage0Adapter(
    std::function<RtlControlFlowGraph(const Stage0FunctionInput&)> fn, std::string failure_reason) {
  return std::make_unique<SingleCandidateStage0Adapter>(std::move(fn), std::move(failure_reason));
}

std::unique_ptr<PipelineStageAdapter> MakeSingleCandidateStageAdapter(
    PipelineStage stage, std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> fn,
    std::string failure_reason) {
  return std::make_unique<SingleCandidateStageAdapter>(stage, std::move(fn),
                                                       std::move(failure_reason));
}

std::unique_ptr<Stage0EntryAdapter> MakeStage0Adapter(
    std::function<StageStepOutput(const Stage0FunctionInput&, const StageAssignments&)> fn) {
  return std::make_unique<LambdaStage0Adapter>(std::move(fn));
}

std::unique_ptr<PipelineStageAdapter> MakePipelineStageAdapter(
    PipelineStage stage,
    std::function<StageStepOutput(const RtlControlFlowGraph&, const StageAssignments&)> fn) {
  return std::make_unique<LambdaStageAdapter>(stage, std::move(fn));
}

std::unique_ptr<PipelineStageAdapter> MakeGuidedPipelineStageAdapter(
    PipelineStage stage,
    std::function<StageStepOutput(const RtlControlFlowGraph&, const StageAssignments&,
                                  const StageGuidance&)>
        fn,
    bool accepts_order_refinement) {
  return std::make_unique<GuidedLambdaStageAdapter>(stage, std::move(fn), accepts_order_refinement);
}

PipelineSolver::PipelineSolver(std::unique_ptr<Stage0EntryAdapter> stage0,
                               std::vector<std::unique_ptr<PipelineStageAdapter>> stages)
    : stage0_(std::move(stage0)), stages_(std::move(stages)) {}

PipelineSolver::PipelineSolver(std::vector<std::unique_ptr<PipelineStageAdapter>> stages)
    : stages_(std::move(stages)) {}

PipelineSearchResult PipelineSolver::SolveFromStage0(const Stage0FunctionInput& input,
                                                     const PipelineSearchOptions& options) const {
  PipelineSearchResult result;
  if (stage0_ == nullptr) {
    result.last_conflict.failing_stage = PipelineStage::kStage0FinalAndGas;
    result.last_conflict.is_global_conflict = true;
    result.last_conflict.reason = "PipelineSolver has no Stage0EntryAdapter configured";
    return result;
  }
  if (!ValidateStageAdapters(stage0_.get(), stages_, &result.last_conflict)) {
    return result;
  }

  std::vector<PipelineStage> stage_kinds;
  std::vector<bool> supports_guidance;
  stage_kinds.reserve(1 + stages_.size());
  supports_guidance.reserve(1 + stages_.size());
  stage_kinds.push_back(stage0_->Stage());
  supports_guidance.push_back(false);
  for (const auto& adapter : stages_) {
    stage_kinds.push_back(adapter->Stage());
    supports_guidance.push_back(adapter->SupportsInputOrderGuidance());
  }

  auto run_stage = [&](size_t s, const RtlControlFlowGraph* prev_cfg,
                       const StageAssignments& assignments,
                       const StageGuidance& guidance) -> StageStepOutput {
    if (s == 0) {
      return stage0_->Run(input, assignments);
    }
    return stages_[s - 1]->RunWithGuidance(*prev_cfg, assignments, guidance);
  };

  return SolvePipelineWithDiscrepancyProbe(stage_kinds, supports_guidance, run_stage,
                                           /*initial_cfg=*/nullptr, options);
}

PipelineSearchResult PipelineSolver::SolveFromCfg(const RtlControlFlowGraph& input,
                                                  const PipelineSearchOptions& options) const {
  PipelineSearchResult result;
  if (!ValidateStageAdapters(/*stage0=*/nullptr, stages_, &result.last_conflict)) {
    return result;
  }

  std::vector<PipelineStage> stage_kinds;
  std::vector<bool> supports_guidance;
  stage_kinds.reserve(stages_.size());
  supports_guidance.reserve(stages_.size());
  for (const auto& adapter : stages_) {
    stage_kinds.push_back(adapter->Stage());
    supports_guidance.push_back(adapter->SupportsInputOrderGuidance());
  }

  auto run_stage = [&](size_t s, const RtlControlFlowGraph* prev_cfg,
                       const StageAssignments& assignments,
                       const StageGuidance& guidance) -> StageStepOutput {
    return stages_[s]->RunWithGuidance(*prev_cfg, assignments, guidance);
  };

  return SolvePipelineWithDiscrepancyProbe(stage_kinds, supports_guidance, run_stage, &input,
                                           options);
}

}  // namespace rom_nom_nom::lifter
