#!/usr/bin/env python3
"""
Unified Evaluation Script for CCTVBench

Metric definitions:
A) Basic classification metrics (Accuracy, Precision, Recall, F1, MCC, etc.)
B) Video pair based metrics (Flip Accuracy, Hallucination on negative, Omission on positive)
C) Question pair based metrics (Mutual-Exclusivity Violation, 1-vs-1 correctness)
D) Combined video+question pair metrics (Quadruple Accuracy)
E) Confidence-based metrics (not used: the loader does not read confidence scores)
F) Per-category breakdown of all above metrics

Notation:
- Scene s ∈ S has video pair (v_s^+, v_s^-)
- Each scene has K_s question pairs: {(q_{s,k}^+, q_{s,k}^-)}_{k=1}^{K_s}
- Binary output: ŷ(v,q) ∈ {0,1} (Yes=1, No=0)
- Ground truth: y(v,q) ∈ {0,1}
- Categories: c ∈ C (event, key_entity, spatial, spatial_temporal, causal, counterfactual)
- Optional confidence: p(v,q) ∈ [0,1]

Inputs are the released files data/questions.jsonl and predictions/<run>.jsonl
(rows {qa_id, model_answer}). A question pair (quadruple) is the four questions
sharing (scene_id, category, pair_id). By default every run is scored on the
question pairs for which all four predictions are present; missing pairs are
reported on stderr.

Usage:
  python -m evaluation.unified_evaluation --questions path/to/questions.jsonl \\
      --pred-dir path/to/predictions --out eval_out
"""

import argparse
import csv
import datetime
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math


@dataclass
class Sample:
    """Single QA sample"""
    qa_id: str
    scene_id: str
    video_type: str  # 'positive' or 'negative'
    question_polarity: str  # 'positive' or 'negative'
    question_idx: int
    category: str
    question: str
    gt_answer: str  # 'Yes' or 'No'
    pred_answer: str  # 'Yes', 'No', 'Cannot', 'Unmatched'
    confidence: Optional[float] = None
    
    @property
    def y(self) -> int:
        """Ground truth as binary: Yes=1, No=0"""
        return 1 if self.gt_answer.lower() == 'yes' else 0
    
    @property
    def y_hat(self) -> int:
        """Prediction as binary: Yes=1, No=0"""
        return 1 if self.pred_answer.lower() == 'yes' else 0
    
    @property
    def is_valid_pred(self) -> bool:
        """Whether prediction is valid (not unmatched/cannot)"""
        return self.pred_answer.lower() in ['yes', 'no']


@dataclass
class MetricResults:
    """Container for all evaluation metrics"""
    # A) Basic classification metrics
    accuracy: float = 0.0
    balanced_accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    mcc: float = 0.0
    score_cls: float = 0.0  # Classification score: ((MCC + 1) / 2)^2
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    
    # B) Video pair based metrics
    contrast_acc_at_q_pos: float = 0.0  # ContrastAcc@q+: fixed q+, v+ should Yes, v- should No
    reject_acc_at_q_neg: float = 0.0  # RejectAcc@q-: fixed q-, both v+ and v- should No
    video_consistency: float = 0.0  # Video consistency: average of contrast_acc_at_q_pos and reject_acc_at_q_neg
    # Legacy aliases for backward compatibility
    flip_acc_pos_q: float = 0.0  # Deprecated: use contrast_acc_at_q_pos
    flip_acc_neg_q: float = 0.0  # Deprecated: use reject_acc_at_q_neg
    hall_at_neg_pos_q: float = 0.0  # Hallucination on negative video with q^+
    hall_at_neg_neg_q: float = 0.0  # Hallucination on negative video with q^-
    hall_at_neg_overall: float = 0.0  # Overall hallucination on negative
    omiss_at_pos_pos_q: float = 0.0  # Omission on positive video with q^+
    
    # C) Question pair based metrics
    me_viol_overall: float = 0.0  # Mutual-exclusivity violation (both-yes)
    me_viol_pos: float = 0.0  # ME violation on positive video
    me_viol_neg: float = 0.0  # ME violation on negative video (= both_yes_neg)
    contrast_acc_at_v_pos: float = 0.0  # ContrastAcc@v+: fixed v+, q+ should Yes, q- should No
    reject_acc_at_v_neg: float = 0.0  # RejectAcc@v-: fixed v-, both q+ and q- should No
    question_consistency: float = 0.0  # Question consistency: average of contrast_acc_at_v_pos and reject_acc_at_v_neg
    both_no_pos: float = 0.0  # Both-No on positive (conservative)
    swap_pos: float = 0.0  # Swap on positive (wrong alternative)
    # Legacy aliases for backward compatibility
    onevsone_ok_pos: float = 0.0  # Deprecated: use contrast_acc_at_v_pos
    allno_neg: float = 0.0  # Deprecated: use reject_acc_at_v_neg
    both_yes_neg: float = 0.0  # Both-Yes on negative (= me_viol_neg, error pattern)
    swap_neg: float = 0.0  # Swap on negative (wrong alternative)
    
    # D) Combined video+question pair metrics
    quad_acc: float = 0.0  # Quadruple accuracy (all 4 correct)
    quad_fail_pos_omiss: float = 0.0  # Quad failure: positive omission
    quad_fail_pos_swap: float = 0.0  # Quad failure: positive swap
    quad_fail_neg_hall: float = 0.0  # Quad failure: negative hallucination
    quad_fail_me_viol: float = 0.0  # Quad failure: ME violation
    
    # F) Behavior diagnostic metrics (language vs visual reliance)
    video_sensitivity: float = 0.0  # VS: prediction change when swapping v+↔v-
    video_sensitivity_p: Optional[float] = None  # VS_p: score-based version
    question_sensitivity: float = 0.0  # QS: prediction change when swapping q+↔q-
    question_sensitivity_p: Optional[float] = None  # QS_p: score-based version
    visual_reliance_index: Optional[float] = None  # VRI: VS/(VS+QS)
    selective_video_effect: float = 0.0  # SVE: video affects q+ but not q-
    spurious_video_effect: float = 0.0  # SpurVE: video spuriously affects q-
    negative_prompt_effect: float = 0.0  # NPE: language effect on v-
    negative_prompt_effect_p: Optional[float] = None  # NPE_p: score version
    language_prior_yes: float = 0.0  # LP-Yes: always Yes for q+ (ignores video)
    visual_miss: float = 0.0  # VMiss: always No for q+ (overly conservative)
    
    # E) Confidence-based metrics (optional)
    sep_margin_pos: Optional[float] = None  # Separation margin on positive
    neg_supp: Optional[float] = None  # Negative suppression
    pcm: Optional[float] = None  # Pairwise contrast margin
    ece: Optional[float] = None  # Expected Calibration Error
    ece_at_neg: Optional[float] = None  # ECE on negative videos
    
    # Counts
    n_samples: int = 0
    n_pairs: int = 0
    n_valid_preds: int = 0
    
    # Per-category results
    per_category: Dict[str, 'MetricResults'] = field(default_factory=dict)


def normalize_pred_label(text: str) -> str:
    """Normalize prediction to 'Yes', 'No', 'Cannot', or 'Unmatched'"""
    if text is None:
        return "Unmatched"
    text_str = str(text).strip()
    if text_str == "":
        return "Unmatched"
    
    has_yes = re.search(r"\byes\b", text_str, re.IGNORECASE) is not None
    has_no = re.search(r"\bno\b", text_str, re.IGNORECASE) is not None
    has_cannot = re.search(r"\bcannot(\s*determine)?\b", text_str, re.IGNORECASE) is not None
    has_na = re.search(r"\bna\b", text_str, re.IGNORECASE) is not None
    
    if has_yes:
        return "Yes"
    if has_no:
        return "No"
    if has_cannot or has_na:
        return "Cannot"
    
    return "Unmatched"


def parse_qa_id(qa_id: str) -> Tuple[str, str, str, int]:
    """
    Parse qa_id to extract scene_id, video_type, question_polarity, and question_idx
    
    Example: "CCD_000001_negative_event_positive"
    Returns: ("CCD_000001", "negative", "positive", 0)
    
    Format: {scene_id}_{video_type}_{category}_{question_polarity}
    Note: category is NOT extracted here, use the category field from JSON directly
    question_idx defaults to 0 (not present in qa_id format)
    """
    # Extract question polarity (last _positive or _negative)
    match = re.search(r'_(positive|negative)$', qa_id, re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot parse question polarity from qa_id: {qa_id}")
    question_polarity = match.group(1).lower()
    
    # Remove question polarity and category (everything after the second occurrence of _positive or _negative)
    # We need to find the video type which appears earlier
    qa_id_prefix = qa_id[:match.start()]
    
    # Extract video type (first _positive or _negative we encounter from the right, after scene_id)
    # Pattern: scene_id + _video_type + _category(may have underscores)
    # We look for _positive or _negative that comes after the scene ID
    match = re.search(r'_(positive|negative)_', qa_id_prefix, re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot parse video type from qa_id: {qa_id}")
    video_type = match.group(1).lower()
    
    # Scene ID is everything before the video type
    scene_id = qa_id_prefix[:match.start()]
    
    # question_idx is not in the qa_id format, default to 0
    question_idx = 0
    
    return scene_id, video_type, question_polarity, question_idx


def read_jsonl(filepath: str) -> List[dict]:
    """Read a JSON Lines file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_samples(questions_path: str, pred_path: str,
                 common_pairs: bool = True) -> Tuple[List[Sample], Dict[str, int]]:
    """
    Load samples from the released question file and one prediction file.

    questions.jsonl rows: qa_id, scene_id, category, pair_id, video ('positive' or
    'negative'), polarity ('q+' or 'q-'), question, answer.
    Prediction rows: qa_id, model_answer (raw model output, normalized with
    normalize_pred_label).

    A question pair is the four questions sharing (scene_id, category, pair_id).
    With common_pairs=True only pairs whose four questions all have a prediction
    are kept, so every run is scored on the same pairs; with common_pairs=False
    every answered question is used. Missing pairs are reported on stderr either
    way. Predictions whose qa_id is not in the question file are ignored. When a
    qa_id appears on several lines, the last line is used (reported on stderr).

    Returns (samples, info) where info holds n_pairs_total, n_pairs_missing and
    n_unknown_predictions.
    """
    questions = read_jsonl(questions_path)
    preds = {}
    n_duplicates = 0
    for item in read_jsonl(pred_path):
        # A later entry with the same qa_id replaces an earlier one
        if item['qa_id'] in preds:
            n_duplicates += 1
        preds[item['qa_id']] = item.get('model_answer', '')
    if n_duplicates:
        print(f"Warning: {n_duplicates} predictions in {pred_path} repeat a qa_id of an earlier line; "
              f"the last line of each qa_id is used", file=sys.stderr)

    known_ids = {q['qa_id'] for q in questions}
    unknown = [qa_id for qa_id in preds if qa_id not in known_ids]
    if unknown:
        print(f"Warning: {len(unknown)} predictions in {pred_path} have a qa_id that is not "
              f"in the question file and are ignored (e.g. {unknown[0]})", file=sys.stderr)

    def pair_key(q):
        return (q['scene_id'], q['category'], int(q['pair_id']))

    pairs = defaultdict(list)
    for q in questions:
        pairs[pair_key(q)].append(q['qa_id'])
    missing = {key for key, ids in pairs.items() if not all(i in preds for i in ids)}
    if missing:
        action = "excluded" if common_pairs else "only partly scored"
        print(f"Warning: {len(missing)} of {len(pairs)} question pairs have no complete set of "
              f"predictions in {pred_path} and are {action}", file=sys.stderr)

    samples = []
    for q in questions:
        if q['qa_id'] not in preds:
            continue
        if common_pairs and pair_key(q) in missing:
            continue
        if q['polarity'] not in ('q+', 'q-'):
            raise ValueError(f"Unknown question polarity {q['polarity']!r} for {q['qa_id']}")
        samples.append(Sample(
            qa_id=q['qa_id'],
            scene_id=q['scene_id'],
            video_type=q['video'],
            question_polarity='positive' if q['polarity'] == 'q+' else 'negative',
            # The evaluator derives the pair index as question_idx // 2
            question_idx=2 * int(q['pair_id']),
            category=q['category'].strip().lower().replace('-', '_'),
            question=q.get('question', ''),
            gt_answer=q['answer'].strip(),
            pred_answer=normalize_pred_label(preds[q['qa_id']]),
        ))

    invalid = [s for s in samples if not s.is_valid_pred]
    if invalid:
        bad_pairs = {(s.scene_id, s.category, s.question_idx // 2) for s in invalid}
        print(f"Warning: {len(invalid)} answers in {pred_path} are neither Yes nor No and are not scored: "
              f"{len(bad_pairs)} question pairs that contain them are dropped from QuadAcc, and the incomplete "
              f"video and question pairs from the consistency metrics", file=sys.stderr)

    info = {
        'n_pairs_total': len(pairs),
        'n_pairs_missing': len(missing),
        'n_unknown_predictions': len(unknown),
    }
    return samples, info


def compute_basic_metrics(samples: List[Sample]) -> MetricResults:
    """
    Compute A) Basic classification metrics
    
    - Overall Accuracy
    - Balanced Accuracy
    - Precision, Recall, F1
    - MCC (Matthews Correlation Coefficient)
    - Confusion matrix (TP, FP, FN, TN)
    """
    results = MetricResults()
    
    # Filter valid predictions only
    valid_samples = [s for s in samples if s.is_valid_pred]
    results.n_samples = len(samples)
    results.n_valid_preds = len(valid_samples)
    
    if not valid_samples:
        return results
    
    # Confusion matrix
    tp = sum(1 for s in valid_samples if s.y == 1 and s.y_hat == 1)
    fp = sum(1 for s in valid_samples if s.y == 0 and s.y_hat == 1)
    fn = sum(1 for s in valid_samples if s.y == 1 and s.y_hat == 0)
    tn = sum(1 for s in valid_samples if s.y == 0 and s.y_hat == 0)
    
    results.tp = tp
    results.fp = fp
    results.fn = fn
    results.tn = tn
    
    # Accuracy
    results.accuracy = (tp + tn) / len(valid_samples) if valid_samples else 0.0
    
    # Balanced Accuracy
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    results.balanced_accuracy = (tpr + tnr) / 2
    
    # Precision, Recall, F1
    results.precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    results.recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    results.f1 = (2 * results.precision * results.recall / 
                  (results.precision + results.recall)) if (results.precision + results.recall) > 0 else 0.0
    
    # MCC
    numerator = tp * tn - fp * fn
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    results.mcc = numerator / denominator if denominator > 0 else 0.0
    
    # Score_cls: Classification score = ((MCC + 1) / 2)^2
    # Maps MCC from [-1, 1] to [0, 1] and squares it
    results.score_cls = ((results.mcc + 1.0) / 2.0) ** 2
    
    return results


def compute_video_pair_metrics(samples: List[Sample]) -> MetricResults:
    """
    Compute B) Video pair based metrics
    
    - Flip Accuracy for q^+ (should flip from Yes on v^+ to No on v^-)
    - Hallucination on negative (FP on v^-)
    - Omission on positive (FN on v^+)
    
    Note: Video pairs are formed by matching the same question (same scene, category, question_idx)
    across positive and negative videos
    """
    results = MetricResults()
    
    # Group by (scene_id, category, question_idx, question_polarity) to get video pairs
    # Same question on different videos
    # Key: (scene_id, category, question_idx, question_polarity)
    # Value: {video_type: sample}
    video_pairs = defaultdict(dict)
    
    for s in samples:
        if not s.is_valid_pred:
            continue
        key = (s.scene_id, s.category, s.question_idx, s.question_polarity)
        video_pairs[key][s.video_type] = s
    
    # Compute flip accuracy for q^+ (positive questions)
    flip_ok_pos_q_count = 0
    flip_ok_pos_q_total = 0
    
    # Compute flip accuracy for q^- (negative questions - consistency check)
    flip_ok_neg_q_count = 0
    flip_ok_neg_q_total = 0
    
    # Hallucination on negative
    hall_neg_pos_q_count = 0
    hall_neg_pos_q_total = 0
    hall_neg_neg_q_count = 0
    hall_neg_neg_q_total = 0
    
    # Omission on positive
    omiss_pos_pos_q_count = 0
    omiss_pos_pos_q_total = 0
    
    for (scene_id, category, q_idx, q_pol), video_dict in video_pairs.items():
        if 'positive' in video_dict and 'negative' in video_dict:
            pos_sample = video_dict['positive']
            neg_sample = video_dict['negative']
            
            if q_pol == 'positive':
                # B1: Flip Accuracy for q^+
                # Should be: y_hat(v^+, q^+) = 1 AND y_hat(v^-, q^+) = 0
                flip_ok_pos_q_total += 1
                if pos_sample.y_hat == 1 and neg_sample.y_hat == 0:
                    flip_ok_pos_q_count += 1
                
                # B2: Hallucination on negative with q^+
                hall_neg_pos_q_total += 1
                if neg_sample.y_hat == 1:
                    hall_neg_pos_q_count += 1
                
                # B3: Omission on positive with q^+
                omiss_pos_pos_q_total += 1
                if pos_sample.y_hat == 0:
                    omiss_pos_pos_q_count += 1
            
            elif q_pol == 'negative':
                # B1b: Flip Accuracy for q^- (consistency check)
                # Should be: y_hat(v^+, q^-) = 0 AND y_hat(v^-, q^-) = 0
                flip_ok_neg_q_total += 1
                if pos_sample.y_hat == 0 and neg_sample.y_hat == 0:
                    flip_ok_neg_q_count += 1
                
                # B2: Hallucination on negative with q^-
                hall_neg_neg_q_total += 1
                if neg_sample.y_hat == 1:
                    hall_neg_neg_q_count += 1
    
    # Compute metrics
    results.contrast_acc_at_q_pos = flip_ok_pos_q_count / flip_ok_pos_q_total if flip_ok_pos_q_total > 0 else 0.0
    results.reject_acc_at_q_neg = flip_ok_neg_q_count / flip_ok_neg_q_total if flip_ok_neg_q_total > 0 else 0.0
    
    # Legacy aliases
    results.flip_acc_pos_q = results.contrast_acc_at_q_pos
    results.flip_acc_neg_q = results.reject_acc_at_q_neg
    
    # Video consistency: average of contrast_acc_at_q_pos and reject_acc_at_q_neg
    if flip_ok_pos_q_total > 0 and flip_ok_neg_q_total > 0:
        results.video_consistency = (results.contrast_acc_at_q_pos + results.reject_acc_at_q_neg) / 2
    elif flip_ok_pos_q_total > 0:
        results.video_consistency = results.contrast_acc_at_q_pos
    elif flip_ok_neg_q_total > 0:
        results.video_consistency = results.reject_acc_at_q_neg
    else:
        results.video_consistency = 0.0
    
    results.hall_at_neg_pos_q = hall_neg_pos_q_count / hall_neg_pos_q_total if hall_neg_pos_q_total > 0 else 0.0
    results.hall_at_neg_neg_q = hall_neg_neg_q_count / hall_neg_neg_q_total if hall_neg_neg_q_total > 0 else 0.0
    
    # Overall hallucination on negative
    hall_neg_total = hall_neg_pos_q_total + hall_neg_neg_q_total
    hall_neg_count = hall_neg_pos_q_count + hall_neg_neg_q_count
    results.hall_at_neg_overall = hall_neg_count / hall_neg_total if hall_neg_total > 0 else 0.0
    
    results.omiss_at_pos_pos_q = omiss_pos_pos_q_count / omiss_pos_pos_q_total if omiss_pos_pos_q_total > 0 else 0.0
    
    return results


def compute_question_pair_metrics(samples: List[Sample]) -> MetricResults:
    """
    Compute C) Question pair based metrics
    
    - Mutual-Exclusivity Violation (both-yes on same video)
    - Positive 1-vs-1 correctness (q^+=Yes, q^-=No on v^+)
    - Negative All-No consistency (both No on v^-)
    
    Note: Question pairs are formed by consecutive indices (0,1), (2,3), etc.
    within the same (scene, video, category)
    """
    results = MetricResults()
    
    # Group by (scene_id, video_type, category, question_idx//2) to get question pairs
    # Consecutive question indices (0,1), (2,3), etc. form a pair
    # Key: (scene_id, video_type, category, pair_idx)
    # Value: {question_polarity: sample}
    question_pairs = defaultdict(dict)
    
    for s in samples:
        if not s.is_valid_pred:
            continue
        pair_idx = s.question_idx // 2  # 0,1->0, 2,3->1, etc.
        key = (s.scene_id, s.video_type, s.category, pair_idx)
        question_pairs[key][s.question_polarity] = s
    
    # ME violation counters
    me_viol_pos_count = 0
    me_viol_pos_total = 0
    me_viol_neg_count = 0
    me_viol_neg_total = 0
    
    # 1-vs-1 correctness on positive
    onevsone_ok_pos_count = 0
    onevsone_ok_pos_total = 0
    both_no_pos_count = 0
    swap_pos_count = 0
    both_yes_pos_count = 0
    
    # All-No on negative
    allno_neg_count = 0
    allno_neg_total = 0
    
    # Error patterns on negative
    both_yes_neg_count = 0  # Same as me_viol_neg
    swap_neg_count = 0  # Swap on negative: q^+ = No, q^- = Yes
    
    for (scene_id, video_type, category, pair_idx), q_dict in question_pairs.items():
        if 'positive' in q_dict and 'negative' in q_dict:
            pos_q = q_dict['positive']  # q^+
            neg_q = q_dict['negative']  # q^-
            
            # C1: Mutual-Exclusivity Violation (both-yes)
            both_yes = (pos_q.y_hat == 1 and neg_q.y_hat == 1)
            
            if video_type == 'positive':
                me_viol_pos_total += 1
                if both_yes:
                    me_viol_pos_count += 1
                    both_yes_pos_count += 1
                
                # C2: Positive 1-vs-1 correctness
                onevsone_ok_pos_total += 1
                if pos_q.y_hat == 1 and neg_q.y_hat == 0:
                    onevsone_ok_pos_count += 1
                elif pos_q.y_hat == 0 and neg_q.y_hat == 0:
                    both_no_pos_count += 1
                elif pos_q.y_hat == 0 and neg_q.y_hat == 1:
                    swap_pos_count += 1
                # else: both_yes already counted
            
            elif video_type == 'negative':
                me_viol_neg_total += 1
                if both_yes:
                    me_viol_neg_count += 1
                    both_yes_neg_count += 1
                
                # C3: Negative All-No consistency
                allno_neg_total += 1
                if pos_q.y_hat == 0 and neg_q.y_hat == 0:
                    allno_neg_count += 1
                # C3b: Error patterns on negative
                elif pos_q.y_hat == 0 and neg_q.y_hat == 1:
                    swap_neg_count += 1
                # elif both_yes: already counted above
    
    # Compute metrics
    results.me_viol_pos = me_viol_pos_count / me_viol_pos_total if me_viol_pos_total > 0 else 0.0
    results.me_viol_neg = me_viol_neg_count / me_viol_neg_total if me_viol_neg_total > 0 else 0.0
    
    me_viol_total = me_viol_pos_total + me_viol_neg_total
    me_viol_count = me_viol_pos_count + me_viol_neg_count
    results.me_viol_overall = me_viol_count / me_viol_total if me_viol_total > 0 else 0.0
    
    results.contrast_acc_at_v_pos = onevsone_ok_pos_count / onevsone_ok_pos_total if onevsone_ok_pos_total > 0 else 0.0
    results.reject_acc_at_v_neg = allno_neg_count / allno_neg_total if allno_neg_total > 0 else 0.0
    
    # Question consistency: average of contrast_acc_at_v_pos and reject_acc_at_v_neg
    if onevsone_ok_pos_total > 0 and allno_neg_total > 0:
        results.question_consistency = (results.contrast_acc_at_v_pos + results.reject_acc_at_v_neg) / 2
    elif onevsone_ok_pos_total > 0:
        results.question_consistency = results.contrast_acc_at_v_pos
    elif allno_neg_total > 0:
        results.question_consistency = results.reject_acc_at_v_neg
    else:
        results.question_consistency = 0.0
    
    # Legacy aliases
    results.onevsone_ok_pos = results.contrast_acc_at_v_pos
    results.allno_neg = results.reject_acc_at_v_neg
    
    results.both_no_pos = both_no_pos_count / onevsone_ok_pos_total if onevsone_ok_pos_total > 0 else 0.0
    results.swap_pos = swap_pos_count / onevsone_ok_pos_total if onevsone_ok_pos_total > 0 else 0.0
    
    results.both_yes_neg = both_yes_neg_count / allno_neg_total if allno_neg_total > 0 else 0.0
    results.swap_neg = swap_neg_count / allno_neg_total if allno_neg_total > 0 else 0.0
    
    return results


def compute_quadruple_metrics(samples: List[Sample]) -> MetricResults:
    """
    Compute D) Combined video+question pair metrics (Quadruple Accuracy)
    
    For each (scene, category, pair_idx), we need all 4 samples:
    - (v^+, q^+), (v^+, q^-), (v^-, q^+), (v^-, q^-)
    
    Quadruple OK if:
    - y_hat(v^+, q^+) = 1
    - y_hat(v^+, q^-) = 0
    - y_hat(v^-, q^+) = 0
    - y_hat(v^-, q^-) = 0
    
    Note: pair_idx groups consecutive question indices (0,1)->0, (2,3)->1, etc.
    """
    results = MetricResults()
    
    # Group by (scene_id, category, pair_idx)
    # Value: {(video_type, question_polarity): sample}
    quadruples = defaultdict(dict)
    
    for s in samples:
        if not s.is_valid_pred:
            continue
        pair_idx = s.question_idx // 2
        key = (s.scene_id, s.category, pair_idx)
        quadruples[key][(s.video_type, s.question_polarity)] = s
    
    quad_ok_count = 0
    quad_total = 0
    
    # Failure breakdown
    fail_pos_omiss = 0  # y_hat(v^+, q^+) = 0
    fail_pos_swap = 0   # y_hat(v^+, q^-) = 1
    fail_neg_hall = 0   # y_hat(v^-, q^+) = 1 or y_hat(v^-, q^-) = 1
    fail_me_viol = 0    # Both-yes on same video
    
    for (scene_id, category, pair_idx), quad_dict in quadruples.items():
        # Check if we have all 4 samples
        required_keys = [
            ('positive', 'positive'),
            ('positive', 'negative'),
            ('negative', 'positive'),
            ('negative', 'negative')
        ]
        
        if not all(k in quad_dict for k in required_keys):
            continue
        
        quad_total += 1
        
        pos_pos = quad_dict[('positive', 'positive')]
        pos_neg = quad_dict[('positive', 'negative')]
        neg_pos = quad_dict[('negative', 'positive')]
        neg_neg = quad_dict[('negative', 'negative')]
        
        # Check quadruple condition
        quad_ok = (
            pos_pos.y_hat == 1 and
            pos_neg.y_hat == 0 and
            neg_pos.y_hat == 0 and
            neg_neg.y_hat == 0
        )
        
        if quad_ok:
            quad_ok_count += 1
        else:
            # Analyze failure type (can be multiple)
            if pos_pos.y_hat == 0:
                fail_pos_omiss += 1
            if pos_neg.y_hat == 1:
                fail_pos_swap += 1
            if neg_pos.y_hat == 1 or neg_neg.y_hat == 1:
                fail_neg_hall += 1
            # ME violation on either video (counted at most once per quadruple)
            if ((pos_pos.y_hat == 1 and pos_neg.y_hat == 1) or
                    (neg_pos.y_hat == 1 and neg_neg.y_hat == 1)):
                fail_me_viol += 1
    
    results.n_pairs = quad_total
    results.quad_acc = quad_ok_count / quad_total if quad_total > 0 else 0.0
    
    # Failure rates (relative to failed quadruples)
    quad_fail_total = quad_total - quad_ok_count
    if quad_fail_total > 0:
        results.quad_fail_pos_omiss = fail_pos_omiss / quad_fail_total
        results.quad_fail_pos_swap = fail_pos_swap / quad_fail_total
        results.quad_fail_neg_hall = fail_neg_hall / quad_fail_total
        results.quad_fail_me_viol = fail_me_viol / quad_fail_total
    
    return results


FAILURE_COMPOSITION_KEYS = ('success', 'pos_omission', 'pos_swap', 'neg_hallucination', 'me_violation')


def compute_failure_composition(samples: List[Sample]) -> Dict[str, float]:
    """
    Five-way outcome composition of all scored quadruples, in percent.

    A correct quadruple contributes one unit to 'success'. A failed quadruple
    contributes one unit split equally among the failure modes it shows (the
    failure modes of compute_quadruple_metrics, with the ME violation counted
    once). Every share is divided by the number of scored quadruples, so the
    five shares sum to 100 and 'success' equals the quadruple accuracy.
    """
    quadruples = defaultdict(dict)
    for s in samples:
        if not s.is_valid_pred:
            continue
        key = (s.scene_id, s.category, s.question_idx // 2)
        quadruples[key][(s.video_type, s.question_polarity)] = s

    required_keys = [
        ('positive', 'positive'),
        ('positive', 'negative'),
        ('negative', 'positive'),
        ('negative', 'negative')
    ]
    mass = dict.fromkeys(FAILURE_COMPOSITION_KEYS, 0.0)
    n_quads = 0
    for quad_dict in quadruples.values():
        if not all(k in quad_dict for k in required_keys):
            continue
        n_quads += 1
        y_pp = quad_dict[('positive', 'positive')].y_hat
        y_pn = quad_dict[('positive', 'negative')].y_hat
        y_np = quad_dict[('negative', 'positive')].y_hat
        y_nn = quad_dict[('negative', 'negative')].y_hat
        if y_pp == 1 and y_pn == 0 and y_np == 0 and y_nn == 0:
            mass['success'] += 1
            continue
        active = [label for label, hit in (
            ('pos_omission', y_pp == 0),
            ('pos_swap', y_pn == 1),
            ('neg_hallucination', y_np == 1 or y_nn == 1),
            ('me_violation', (y_pp == 1 and y_pn == 1) or (y_np == 1 and y_nn == 1)),
        ) if hit]
        for label in active:
            mass[label] += 1 / len(active)

    if n_quads == 0:
        return dict.fromkeys(FAILURE_COMPOSITION_KEYS, 0.0)
    return {k: v / n_quads * 100 for k, v in mass.items()}


def failure_composition(questions_path: str, pred_path: str,
                        common_pairs: bool = True) -> Dict[str, float]:
    """Five-way outcome composition (percent of question pairs) of one prediction file"""
    samples, _ = load_samples(questions_path, pred_path, common_pairs=common_pairs)
    return compute_failure_composition(samples)


def compute_behavior_diagnostics(samples: List[Sample]) -> Tuple[float, Optional[float], float, Optional[float], Optional[float], float, float, float, Optional[float], float, float]:
    """
    Compute F) Behavior diagnostic metrics (language vs visual reliance)
    
    These metrics analyze whether the model relies more on language vs visual signals,
    and whether vision-language binding is selective or spurious.
    
    Requires complete quadruples: for each (scene, category, question_pair), we need:
    - v+ with q+ (y_hat^{++})
    - v+ with q- (y_hat^{+-})
    - v- with q+ (y_hat^{-+})
    - v- with q- (y_hat^{--})
    
    Returns:
        (video_sensitivity, video_sensitivity_p, question_sensitivity, question_sensitivity_p, 
         visual_reliance_index, selective_video_effect, spurious_video_effect, 
         negative_prompt_effect, negative_prompt_effect_p, language_prior_yes, visual_miss)
    """
    # Group samples by (scene_id, category, question_pair_idx) to form quadruples
    # Question pair index: questions (0,1) form pair 0, (2,3) form pair 1, etc.
    quadruples = defaultdict(lambda: {})

    for s in samples:
        if not s.is_valid_pred:
            continue
        pair_idx = s.question_idx // 2  # Map question indices to pairs
        key = (s.scene_id, s.category, pair_idx)
        # Create key for (video_type, question_polarity)
        vq_key = (s.video_type, s.question_polarity)
        quadruples[key][vq_key] = s
    
    # Filter complete quadruples (all 4 combinations present)
    complete_quads = []
    for key, quad_dict in quadruples.items():
        if len(quad_dict) == 4:
            # Extract the 4 predictions: y_hat^{++}, y_hat^{+-}, y_hat^{-+}, y_hat^{--}
            try:
                s_pp = quad_dict[('positive', 'positive')]  # v+, q+
                s_pn = quad_dict[('positive', 'negative')]  # v+, q-
                s_np = quad_dict[('negative', 'positive')]  # v-, q+
                s_nn = quad_dict[('negative', 'negative')]  # v-, q-
                complete_quads.append((s_pp, s_pn, s_np, s_nn))
            except KeyError:
                continue
    
    if not complete_quads:
        return 0.0, None, 0.0, None, None, 0.0, 0.0, 0.0, None, 0.0, 0.0
    
    n_quads = len(complete_quads)
    
    # Initialize accumulators
    vs_sum = 0.0  # Video Sensitivity
    vs_p_sum = 0.0
    qs_sum = 0.0  # Question Sensitivity
    qs_p_sum = 0.0
    sve_count = 0  # Selective Video Effect
    spur_ve_count = 0  # Spurious Video Effect
    npe_sum = 0.0  # Negative Prompt Effect
    npe_p_sum = 0.0
    lp_yes_count = 0  # Language Prior Yes
    vmiss_count = 0  # Visual Miss
    
    has_confidence = all(s[0].confidence is not None for s in complete_quads)
    
    for s_pp, s_pn, s_np, s_nn in complete_quads:
        # Get binary predictions
        y_pp = s_pp.y_hat
        y_pn = s_pn.y_hat
        y_np = s_np.y_hat
        y_nn = s_nn.y_hat
        
        # 1. Video Sensitivity: Only consider positive questions (q+)
        # |y^{++} - y^{-+}| measures how predictions change when swapping videos for q+
        # Note: |y^{+-} - y^{--}| is NOT included because for negative questions (q-),
        # the answer should be No regardless of video type. If video affects q-, 
        # that's a spurious effect (SpurVE), not correct video sensitivity.
        vs_sum += abs(y_pp - y_np)
        
        # 2. Question Sensitivity: Only consider positive videos (v+)
        # |y^{++} - y^{+-}| measures how predictions change when swapping questions for v+
        # Note: |y^{-+} - y^{--}| is NOT included because for negative videos (v-),
        # the answer should be No regardless of question type. If question affects v-,
        # that's a negative prompt effect (NPE), not correct question sensitivity.
        qs_sum += abs(y_pp - y_pn)
        
        # Score-based versions if available
        if has_confidence:
            p_pp = s_pp.confidence
            p_pn = s_pn.confidence
            p_np = s_np.confidence
            p_nn = s_nn.confidence
            # VS_p: only consider positive questions
            vs_p_sum += abs(p_pp - p_np)
            # QS_p: only consider positive videos
            qs_p_sum += abs(p_pp - p_pn)
            npe_p_sum += abs(p_np - p_nn)
        
        # 3. Selective Video Effect: video affects q+ but not q-
        if (y_pp != y_np) and (y_pn == y_nn):
            sve_count += 1
        
        # 4. Spurious Video Effect on q-: video affects q-
        if y_pn != y_nn:
            spur_ve_count += 1
        
        # 5. Negative Prompt Effect: |y^{-+} - y^{--}|
        npe_sum += abs(y_np - y_nn)
        
        # 6. Language Prior Yes: y^{++}=1 and y^{-+}=1 (always Yes for q+)
        if y_pp == 1 and y_np == 1:
            lp_yes_count += 1
        
        # 7. Visual Miss: y^{++}=0 and y^{-+}=0 (always No for q+)
        if y_pp == 0 and y_np == 0:
            vmiss_count += 1
    
    # Compute averages
    vs = vs_sum / n_quads
    qs = qs_sum / n_quads
    sve = sve_count / n_quads
    spur_ve = spur_ve_count / n_quads
    npe = npe_sum / n_quads
    lp_yes = lp_yes_count / n_quads
    vmiss = vmiss_count / n_quads
    
    vs_p = vs_p_sum / n_quads if has_confidence else None
    qs_p = qs_p_sum / n_quads if has_confidence else None
    npe_p = npe_p_sum / n_quads if has_confidence else None
    
    # Visual Reliance Index
    if vs_p is not None and qs_p is not None and (vs_p + qs_p) > 0:
        vri = vs_p / (vs_p + qs_p)
    elif (vs + qs) > 0:
        vri = vs / (vs + qs)
    else:
        vri = None
    
    return vs, vs_p, qs, qs_p, vri, sve, spur_ve, npe, npe_p, lp_yes, vmiss


def compute_confidence_metrics(samples: List[Sample]) -> MetricResults:
    """
    Compute E) Confidence-based metrics (optional)

    Only computed if confidence scores are available. Unused in the paper: the
    released predictions carry no confidence scores.
    """
    results = MetricResults()
    
    # Check if any samples have confidence
    has_confidence = any(s.confidence is not None for s in samples)
    if not has_confidence:
        return results
    
    # Group by (scene_id, question_idx) for pairwise metrics
    quadruples = defaultdict(dict)
    
    for s in samples:
        if s.confidence is None or not s.is_valid_pred:
            continue
        key = (s.scene_id, s.question_idx)
        quadruples[key][(s.video_type, s.question_polarity)] = s
    
    # E1: Positive separation margin
    sep_margins = []
    
    # E2: Negative suppression
    neg_maxes = []
    
    # E3: Pairwise contrast margin
    pcms = []
    
    for (scene_id, q_idx), quad_dict in quadruples.items():
        pos_pos = quad_dict.get(('positive', 'positive'))
        pos_neg = quad_dict.get(('positive', 'negative'))
        neg_pos = quad_dict.get(('negative', 'positive'))
        neg_neg = quad_dict.get(('negative', 'negative'))
        
        if pos_pos and pos_neg:
            # Separation margin on positive video
            sep_margin = pos_pos.confidence - pos_neg.confidence
            sep_margins.append(sep_margin)
        
        if neg_pos and neg_neg:
            # Negative suppression
            neg_max = max(neg_pos.confidence, neg_neg.confidence)
            neg_maxes.append(neg_max)
        
        if pos_pos and neg_pos and neg_neg:
            # Pairwise contrast margin
            pcm = pos_pos.confidence - max(neg_pos.confidence, neg_neg.confidence)
            pcms.append(pcm)
    
    results.sep_margin_pos = sum(sep_margins) / len(sep_margins) if sep_margins else None
    results.neg_supp = sum(neg_maxes) / len(neg_maxes) if neg_maxes else None
    results.pcm = sum(pcms) / len(pcms) if pcms else None
    
    # E4: Calibration (ECE) - simple binned approach
    # ECE on all samples
    results.ece = compute_ece([s for s in samples if s.confidence is not None and s.is_valid_pred])
    
    # ECE on negative videos only
    neg_samples = [s for s in samples if s.video_type == 'negative' and s.confidence is not None and s.is_valid_pred]
    results.ece_at_neg = compute_ece(neg_samples)
    
    return results


def compute_ece(samples: List[Sample], n_bins: int = 10) -> Optional[float]:
    """Compute Expected Calibration Error"""
    if not samples:
        return None
    
    # Bin samples by confidence
    bins = [[] for _ in range(n_bins)]
    for s in samples:
        if s.confidence is None:
            continue
        bin_idx = min(int(s.confidence * n_bins), n_bins - 1)
        bins[bin_idx].append(s)
    
    ece = 0.0
    total = len(samples)
    
    for bin_samples in bins:
        if not bin_samples:
            continue
        
        # Average confidence in bin
        avg_conf = sum(s.confidence for s in bin_samples) / len(bin_samples)
        
        # Accuracy in bin
        avg_acc = sum(1 for s in bin_samples if s.y == s.y_hat) / len(bin_samples)
        
        # Weighted contribution
        ece += (len(bin_samples) / total) * abs(avg_conf - avg_acc)
    
    return ece


def merge_metrics(base: MetricResults, new: MetricResults, weight_base: float = 0.5) -> MetricResults:
    """Merge two MetricResults with weighted average"""
    merged = MetricResults()
    
    # Simple weighted average for rates
    for attr in ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'mcc', 'score_cls',
                 'flip_acc_pos_q', 'hall_at_neg_pos_q', 'hall_at_neg_neg_q', 'hall_at_neg_overall',
                 'omiss_at_pos_pos_q', 'me_viol_overall', 'me_viol_pos', 'me_viol_neg',
                 'onevsone_ok_pos', 'both_no_pos', 'swap_pos', 'allno_neg',
                 'quad_acc', 'quad_fail_pos_omiss', 'quad_fail_pos_swap', 
                 'quad_fail_neg_hall', 'quad_fail_me_viol',
                 'video_sensitivity', 'question_sensitivity', 'selective_video_effect',
                 'spurious_video_effect', 'negative_prompt_effect', 'language_prior_yes', 'visual_miss']:
        base_val = getattr(base, attr, 0.0)
        new_val = getattr(new, attr, 0.0)
        setattr(merged, attr, base_val * weight_base + new_val * (1 - weight_base))
    
    # Sum for counts
    for attr in ['tp', 'fp', 'fn', 'tn', 'n_samples', 'n_pairs', 'n_valid_preds']:
        setattr(merged, attr, getattr(base, attr, 0) + getattr(new, attr, 0))
    
    # Optional confidence metrics and behavior diagnostics
    for attr in ['sep_margin_pos', 'neg_supp', 'pcm', 'ece', 'ece_at_neg',
                 'video_sensitivity_p', 'question_sensitivity_p', 'visual_reliance_index',
                 'negative_prompt_effect_p']:
        base_val = getattr(base, attr)
        new_val = getattr(new, attr)
        if base_val is not None and new_val is not None:
            setattr(merged, attr, base_val * weight_base + new_val * (1 - weight_base))
        elif new_val is not None:
            setattr(merged, attr, new_val)
        elif base_val is not None:
            setattr(merged, attr, base_val)
    
    return merged


def evaluate_samples(samples: List[Sample], compute_per_category: bool = True) -> MetricResults:
    """
    Compute all metrics for a list of samples
    
    Returns MetricResults with:
    - A) Basic classification metrics
    - B) Video pair based metrics
    - C) Question pair based metrics
    - D) Quadruple accuracy metrics
    - E) Confidence-based metrics (if available)
    - F) Per-category breakdown (if compute_per_category=True)
    """
    # Overall metrics
    results = MetricResults()
    results.n_samples = len(samples)
    
    # A) Basic classification metrics
    basic = compute_basic_metrics(samples)
    results.accuracy = basic.accuracy
    results.balanced_accuracy = basic.balanced_accuracy
    results.precision = basic.precision
    results.recall = basic.recall
    results.f1 = basic.f1
    results.mcc = basic.mcc
    results.score_cls = basic.score_cls
    results.tp = basic.tp
    results.fp = basic.fp
    results.fn = basic.fn
    results.tn = basic.tn
    results.n_valid_preds = basic.n_valid_preds
    
    # B) Video pair based metrics
    video_pair = compute_video_pair_metrics(samples)
    results.contrast_acc_at_q_pos = video_pair.contrast_acc_at_q_pos
    results.reject_acc_at_q_neg = video_pair.reject_acc_at_q_neg
    results.video_consistency = video_pair.video_consistency
    # Legacy aliases
    results.flip_acc_pos_q = video_pair.flip_acc_pos_q
    results.flip_acc_neg_q = video_pair.flip_acc_neg_q
    results.hall_at_neg_pos_q = video_pair.hall_at_neg_pos_q
    results.hall_at_neg_neg_q = video_pair.hall_at_neg_neg_q
    results.hall_at_neg_overall = video_pair.hall_at_neg_overall
    results.omiss_at_pos_pos_q = video_pair.omiss_at_pos_pos_q
    
    # C) Question pair based metrics
    question_pair = compute_question_pair_metrics(samples)
    results.contrast_acc_at_v_pos = question_pair.contrast_acc_at_v_pos
    results.reject_acc_at_v_neg = question_pair.reject_acc_at_v_neg
    results.question_consistency = question_pair.question_consistency
    # Legacy aliases
    results.onevsone_ok_pos = question_pair.onevsone_ok_pos
    results.allno_neg = question_pair.allno_neg
    results.me_viol_overall = question_pair.me_viol_overall
    results.me_viol_pos = question_pair.me_viol_pos
    results.me_viol_neg = question_pair.me_viol_neg
    results.both_no_pos = question_pair.both_no_pos
    results.swap_pos = question_pair.swap_pos
    results.both_yes_neg = question_pair.both_yes_neg
    results.swap_neg = question_pair.swap_neg
    
    # D) Quadruple accuracy metrics
    quad = compute_quadruple_metrics(samples)
    results.quad_acc = quad.quad_acc
    results.quad_fail_pos_omiss = quad.quad_fail_pos_omiss
    results.quad_fail_pos_swap = quad.quad_fail_pos_swap
    results.quad_fail_neg_hall = quad.quad_fail_neg_hall
    results.quad_fail_me_viol = quad.quad_fail_me_viol
    results.n_pairs = quad.n_pairs
    
    # E) Confidence-based metrics (optional)
    conf = compute_confidence_metrics(samples)
    results.sep_margin_pos = conf.sep_margin_pos
    results.neg_supp = conf.neg_supp
    results.pcm = conf.pcm
    results.ece = conf.ece
    results.ece_at_neg = conf.ece_at_neg
    
    # F) Behavior diagnostic metrics
    (results.video_sensitivity, results.video_sensitivity_p, 
     results.question_sensitivity, results.question_sensitivity_p,
     results.visual_reliance_index, results.selective_video_effect,
     results.spurious_video_effect, results.negative_prompt_effect,
     results.negative_prompt_effect_p, results.language_prior_yes,
     results.visual_miss) = compute_behavior_diagnostics(samples)
    
    # G) Per-category breakdown (only if requested and not already in a category breakdown)
    if compute_per_category:
        categories = set(s.category for s in samples)
        for cat in categories:
            cat_samples = [s for s in samples if s.category == cat]
            if cat_samples:
                # Don't compute per-category for per-category results (avoid infinite recursion)
                results.per_category[cat] = evaluate_samples(cat_samples, compute_per_category=False)
    
    return results


def summarize_results(results: MetricResults, samples: List[Sample]) -> Dict[str, float]:
    """Paper metrics of one run in percent (unrounded), plus n_pairs and n_invalid"""
    vs = results.video_sensitivity
    qs = results.question_sensitivity
    # GVRS = (VS / (VS + QS)) * QS * 2
    gvrs = (vs / (vs + qs)) * qs * 2 if (vs + qs) > 0 else 0.0
    return {
        'contr_q_pos': results.contrast_acc_at_q_pos * 100,
        'reject_q_neg': results.reject_acc_at_q_neg * 100,
        'video_cons': results.video_consistency * 100,
        'contr_v_pos': results.contrast_acc_at_v_pos * 100,
        'reject_v_neg': results.reject_acc_at_v_neg * 100,
        'question_cons': results.question_consistency * 100,
        'ba_acc': results.balanced_accuracy * 100,
        'mcc_score': results.score_cls * 100,
        'quad_acc': results.quad_acc * 100,
        'vs': vs * 100,
        'qs': qs * 100,
        'gvrs': gvrs * 100,
        'sve': results.selective_video_effect * 100,
        'n_pairs': results.n_pairs,
        'n_invalid': sum(1 for s in samples if not s.is_valid_pred),
    }


def evaluate_run(questions_path: str, pred_path: str, common_pairs: bool = True) -> Dict[str, float]:
    """Evaluate one prediction file; see summarize_results for the returned keys"""
    samples, _ = load_samples(questions_path, pred_path, common_pairs=common_pairs)
    results = evaluate_samples(samples, compute_per_category=False)
    return summarize_results(results, samples)


def format_metric(value, is_percentage=True, precision=4) -> str:
    """Format metric for display"""
    if value is None:
        return "N/A"
    if is_percentage:
        return f"{value * 100:.{precision-2}f}%"
    else:
        return f"{value:.{precision}f}"


def group_models_for_tables(models: List[str]) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Group models into: other_models, base_models, cd_models, cd_ablation_models
    
    Returns:
        (other_models, base_models, cd_models, cd_ablation_models)
    """
    cd_models = []
    cd_ablation_models = []
    other_models = []
    base_models = []
    
    # Define base model names that should appear in both Other Models and CD tables
    base_model_names = ['Qwen3-VL-2B', 'Qwen3-VL-4B', 'Qwen3-VL-8B', 'VideoLLaMA3-2B', 'VideoLLaMA3-7B']
    
    for model_name in models:
        model_lower = model_name.lower()
        if any(cd_type in model_lower for cd_type in ['-ctcd', '-tcd', '-vcd']):
            # Check if it's an ablation study model (has cd_alpha suffix)
            if '-cd_alpha_' in model_lower:
                cd_ablation_models.append(model_name)
            else:
                cd_models.append(model_name)
        else:
            # Check if it's a base model to include in CD table
            if model_name in base_model_names:
                base_models.append(model_name)
                other_models.append(model_name)  # Also add to other_models
            else:
                other_models.append(model_name)
    
    return (sorted(other_models), sorted(base_models), sorted(cd_models), sorted(cd_ablation_models))


def print_metrics_by_metric(model_results: Dict[str, MetricResults]):
    """
    Print results organized by metric (all models together for each metric)
    This is the format: Metric A -> all models, Metric B -> all models, etc.
    """
    if not model_results:
        return
    
    models = sorted(model_results.keys())
    other_models, base_models, cd_models, cd_ablation_models = group_models_for_tables(models)
    
    print("\n# Metrics by Metric (All Models, Overall)")
    print()
    print("This section shows all models' performance for each metric category.")
    print()
    
    # Summary Statistics
    print("## Summary Statistics")
    print()
    print("| Model | Samples | Valid Preds | Pairs |")
    print("|-------|---------|-------------|-------|")
    for model in models:
        r = model_results[model]
        print(f"| {model} | {r.n_samples} | {r.n_valid_preds} | {r.n_pairs} |")
    print()
    
    # Helper function to print a table with model grouping
    def print_table_with_grouping(title: str, header: str, separator: str, 
                                  get_row_func, subheader_other="### Other Models",
                                  subheader_cd="### Contrastive Decoding Methods (CTCD, TCD, VCD)",
                                  subheader_ablation="### Ablation Study: cd_alpha Parameter Sweep"):
        """Print a table with model grouping (Other Models, CD Models, Ablation Study)"""
        if other_models:
            print(subheader_other)
            print()
            print(header)
            print(separator)
            for model in other_models:
                if model in model_results:
                    print(get_row_func(model, model_results[model]))
            print()
        
        if cd_models or base_models:
            print(subheader_cd)
            print()
            print(header)
            print(separator)
            # First add base models
            for model in base_models:
                if model in model_results:
                    print(get_row_func(model, model_results[model]))
            # Then add CD models without cd_alpha
            for model in cd_models:
                if model in model_results:
                    print(get_row_func(model, model_results[model]))
            print()
        
        if cd_ablation_models:
            print(subheader_ablation)
            print()
            print(header)
            print(separator)
            for model in cd_ablation_models:
                if model in model_results:
                    print(get_row_func(model, model_results[model]))
            print()
    
    # A) Basic Classification Metrics
    print("## A) Basic Classification Metrics")
    print()
    
    header = "| Model | Accuracy ↑ | Balanced Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | MCC ↑ | Score_cls ↑ |"
    separator = "|-------|------------|---------------------|-------------|----------|------|-------|-------------|"
    def get_basic_row(model, r):
        return f"| {model} | {format_metric(r.accuracy)} | {format_metric(r.balanced_accuracy)} | " \
               f"{format_metric(r.precision)} | {format_metric(r.recall)} | " \
               f"{format_metric(r.f1)} | {format_metric(r.mcc, False)} | {format_metric(r.score_cls, False)} |"
    
    print_table_with_grouping("A) Basic Classification Metrics", header, separator, get_basic_row)
    
    print("### A5. Confusion Matrix")
    print()
    header_cm = "| Model | TP | FP | FN | TN |"
    separator_cm = "|-------|----|----|----|----|"
    def get_cm_row(model, r):
        return f"| {model} | {r.tp} | {r.fp} | {r.fn} | {r.tn} |"
    
    print_table_with_grouping("A5. Confusion Matrix", header_cm, separator_cm, get_cm_row)
    
    # B) Video Pair Based Metrics
    # Note: B section metrics (Flip Acc, Hall@q⁺, Hall@q⁻, Hall@Neg Overall, Omiss@q⁺) 
    # are already included in 6_Hall_Omiss_Table.md, so we skip generating them here.
    # print("## B) Video Pair Based Metrics")
    # print()
    # ... (skipped to avoid duplication)
    
    # C) Question Pair Based Metrics
    # Note: C section metrics (ME-Viol, 1-vs-1 OK, Both-No, Swap, All-No) 
    # are already included elsewhere, so we skip generating them here.
    # print("## C) Question Pair Based Metrics")
    # print()
    # ... (skipped to avoid duplication)
    
    # D) Quadruple Accuracy
    print("## D) Quadruple Accuracy (Combined Metrics)")
    print()
    
    print("### D1. Quadruple Accuracy ↑")
    print()
    header_quad = "| Model | Quad Acc ↑ |"
    separator_quad = "|-------|-----------|"
    def get_quad_row(model, r):
        return f"| {model} | **{format_metric(r.quad_acc)}** |"
    
    print_table_with_grouping("D1. Quadruple Accuracy", header_quad, separator_quad, get_quad_row)
    
    print("### D2. Quadruple Failure Modes ↓")
    print()
    header_fail = "| Model | Fail: Pos Omiss ↓ | Fail: Pos Swap ↓ | Fail: Neg Hall ↓ | Fail: ME Viol ↓ |"
    separator_fail = "|-------|-------------------|------------------|------------------|-----------------|"
    def get_fail_row(model, r):
        return f"| {model} | {format_metric(r.quad_fail_pos_omiss)} | {format_metric(r.quad_fail_pos_swap)} | " \
               f"{format_metric(r.quad_fail_neg_hall)} | {format_metric(r.quad_fail_me_viol)} |"
    
    print_table_with_grouping("D2. Quadruple Failure Modes", header_fail, separator_fail, get_fail_row)
    
    # E) Confidence-based Metrics (if available)
    has_confidence = any(r.sep_margin_pos is not None for r in model_results.values())
    if has_confidence:
        print("## E) Confidence-based Metrics")
        print()
        
        print("### E1. Positive Separation Margin ↑")
        print()
        header_sep = "| Model | Sep Margin (v⁺) ↑ |"
        separator_sep = "|-------|-------------------|"
        def get_sep_row(model, r):
            sep = format_metric(r.sep_margin_pos, False) if r.sep_margin_pos is not None else "N/A"
            return f"| {model} | {sep} |"
        print_table_with_grouping("E1. Positive Separation Margin", header_sep, separator_sep, get_sep_row)
        
        print("### E2. Negative Suppression ↓")
        print()
        header_neg = "| Model | Neg Suppression ↓ |"
        separator_neg = "|-------|------------------|"
        def get_neg_row(model, r):
            neg = format_metric(r.neg_supp, False) if r.neg_supp is not None else "N/A"
            return f"| {model} | {neg} |"
        print_table_with_grouping("E2. Negative Suppression", header_neg, separator_neg, get_neg_row)
        
        print("### E3. Pairwise Contrast Margin (PCM) ↑")
        print()
        header_pcm = "| Model | PCM ↑ |"
        separator_pcm = "|-------|-------|"
        def get_pcm_row(model, r):
            pcm = format_metric(r.pcm, False) if r.pcm is not None else "N/A"
            return f"| {model} | {pcm} |"
        print_table_with_grouping("E3. Pairwise Contrast Margin", header_pcm, separator_pcm, get_pcm_row)
        
        print("### E4. Expected Calibration Error (ECE) ↓")
        print()
        header_ece = "| Model | ECE ↓ | ECE@Neg ↓ |"
        separator_ece = "|-------|-------|-----------|"
        def get_ece_row(model, r):
            ece = format_metric(r.ece, False) if r.ece is not None else "N/A"
            ece_neg = format_metric(r.ece_at_neg, False) if r.ece_at_neg is not None else "N/A"
            return f"| {model} | {ece} | {ece_neg} |"
        print_table_with_grouping("E4. Expected Calibration Error", header_ece, separator_ece, get_ece_row)
    
    # F) Behavior Diagnostic Metrics
    print("## F) Behavior Diagnostic Metrics")
    print()
    
    header_behavior = "| Model | VS | QS | VRI ↑ | GVRS ↑ | SVE ↑ | SpurVE ↓ | NPE | NPE_p | LP-Yes ↓ | VMiss ↓ |"
    separator_behavior = "|-------|----|----|-------|--------|-------|----------|-----|-------|----------|---------|"
    def get_behavior_row(model, r):
        vri = format_metric(r.visual_reliance_index, False) if r.visual_reliance_index is not None else "N/A"
        npe_p = format_metric(r.negative_prompt_effect_p, False) if r.negative_prompt_effect_p is not None else "N/A"
        
        # Calculate GVRS = (VS / (VS + QS)) * QS * 2
        vs = r.video_sensitivity if r.video_sensitivity is not None else 0.0
        qs = r.question_sensitivity if r.question_sensitivity is not None else 0.0
        if (vs + qs) > 0:
            gvrs = (vs / (vs + qs)) * qs * 2
        else:
            gvrs = 0.0
        gvrs_str = format_metric(gvrs, False)
        
        return f"| {model} | {format_metric(r.video_sensitivity, False)} | " \
               f"{format_metric(r.question_sensitivity, False)} | {vri} | {gvrs_str} | " \
               f"{format_metric(r.selective_video_effect)} | {format_metric(r.spurious_video_effect)} | " \
               f"{format_metric(r.negative_prompt_effect, False)} | {npe_p} | " \
               f"{format_metric(r.language_prior_yes)} | {format_metric(r.visual_miss)} |"
    
    print_table_with_grouping("F) Behavior Diagnostic Metrics", header_behavior, separator_behavior, get_behavior_row)


def print_comparison_table(model_results: Dict[str, MetricResults]):
    """
    Print comparison table across all models
    
    This function now only prints Model Rankings to avoid duplication with
    print_metrics_by_metric() which already contains all detailed tables.
    
    Args:
        model_results: Dict mapping model_name -> MetricResults
    """
    if not model_results:
        return
    
    models = list(model_results.keys())
    
    print("\n# Cross-Model Comparison")
    print()
    print("> **Note**: Detailed metrics tables (Summary Statistics, Accuracy Metrics, ")
    print("> Confusion Matrix, Quadruple Accuracy, Behavior Diagnostic Metrics) are ")
    print("> available in the 'Metrics by Metric' section. This section focuses on ")
    print("> model rankings and high-level comparisons.")
    print()
    
    # Rankings
    print("## Model Rankings")
    print()
    print("### Top 3 Models by Key Metrics")
    print()
    
    def rank_models(metric_name: str, get_value, higher_is_better: bool = True):
        """Rank models by a metric"""
        model_values = [(m, get_value(model_results[m])) for m in models]
        model_values.sort(key=lambda x: x[1], reverse=higher_is_better)
        print(f"**{metric_name}**:")
        for i, (m, v) in enumerate(model_values[:3], 1):
            print(f"{i}. {m}: {format_metric(v) if isinstance(v, float) else v}")
        print()
    
    rank_models("Accuracy", lambda r: r.accuracy, True)
    rank_models("F1 Score", lambda r: r.f1, True)
    rank_models("Quadruple Accuracy", lambda r: r.quad_acc, True)
    rank_models("Flip Accuracy (q⁺)", lambda r: r.flip_acc_pos_q, True)
    rank_models("Hallucination@Neg", lambda r: r.hall_at_neg_overall, False)
    rank_models("ME Violation", lambda r: r.me_viol_overall, False)


def print_markdown_report(model_name: str, results: MetricResults, category: str = "Overall"):
    """Print evaluation results in markdown format"""
    print(f"\n## {model_name} - {category}")
    print()
    
    # Summary table
    print("### Summary Statistics")
    print(f"- Total Samples: {results.n_samples}")
    print(f"- Valid Predictions: {results.n_valid_preds}")
    print(f"- Question Pairs: {results.n_pairs}")
    print()
    
    # A) Basic Classification Metrics
    print("### A) Basic Classification Metrics")
    print()
    print("| Metric | Value |")
    print("|--------|-------|")
    print(f"| Accuracy ↑ | {format_metric(results.accuracy)} |")
    print(f"| Balanced Accuracy ↑ | {format_metric(results.balanced_accuracy)} |")
    print(f"| Precision ↑ | {format_metric(results.precision)} |")
    print(f"| Recall ↑ | {format_metric(results.recall)} |")
    print(f"| F1 Score ↑ | {format_metric(results.f1)} |")
    print(f"| MCC ↑ | {format_metric(results.mcc, False)} |")
    print(f"| Score_cls ↑ | {format_metric(results.score_cls, False)} |")
    print()
    print(f"**Confusion Matrix**: TP={results.tp}, FP={results.fp}, FN={results.fn}, TN={results.tn}")
    print()
    
    # B) Video Pair Based Metrics
    print("### B) Video Pair Based Metrics")
    print()
    print("| Metric | Value | Description |")
    print("|--------|-------|-------------|")
    print(f"| Flip Acc (q⁺) ↑ | {format_metric(results.flip_acc_pos_q)} | Correct flip from Yes on v⁺ to No on v⁻ |")
    print(f"| Hall@q⁺ ↓ | {format_metric(results.hall_at_neg_pos_q)} | False positive on v⁻ with q⁺ |")
    print(f"| Hall@q⁻ ↓ | {format_metric(results.hall_at_neg_neg_q)} | False positive on v⁻ with q⁻ |")
    print(f"| Hall@Neg Overall ↓ | {format_metric(results.hall_at_neg_overall)} | Overall FP rate on negative videos |")
    print(f"| Omiss@q⁺ ↓ | {format_metric(results.omiss_at_pos_pos_q)} | False negative on v⁺ with q⁺ |")
    print()
    
    # C) Question Pair Based Metrics
    print("### C) Question Pair Based Metrics")
    print()
    print("| Metric | Value | Description |")
    print("|--------|-------|-------------|")
    print(f"| ME-Viol (Overall) ↓ | {format_metric(results.me_viol_overall)} | Both-Yes rate (violates mutual exclusivity) |")
    print(f"| ME-Viol (v⁺) ↓ | {format_metric(results.me_viol_pos)} | Both-Yes rate on positive videos |")
    print(f"| ME-Viol (v⁻) ↓ | {format_metric(results.me_viol_neg)} | Both-Yes rate on negative videos |")
    print(f"| 1-vs-1 OK (v⁺) ↑ | {format_metric(results.onevsone_ok_pos)} | Correct (Yes, No) on positive videos |")
    print(f"| Both-No (v⁺) ↓ | {format_metric(results.both_no_pos)} | Conservative (No, No) on positive videos |")
    print(f"| Swap (v⁺) ↓ | {format_metric(results.swap_pos)} | Wrong alternative (No, Yes) on positive videos |")
    print(f"| All-No (v⁻) ↑ | {format_metric(results.allno_neg)} | Correct (No, No) on negative videos |")
    print()
    
    # D) Quadruple Accuracy
    print("### D) Quadruple Accuracy (Combined Metrics)")
    print()
    print("| Metric | Value | Description |")
    print("|--------|-------|-------------|")
    print(f"| **Quad Acc ↑** | {format_metric(results.quad_acc)} | All 4 predictions correct |")
    print(f"| Fail: Pos Omission ↓ | {format_metric(results.quad_fail_pos_omiss)} | Failed due to FN on v⁺ |")
    print(f"| Fail: Pos Swap ↓ | {format_metric(results.quad_fail_pos_swap)} | Failed due to selecting wrong alternative on v⁺ |")
    print(f"| Fail: Neg Hallucination ↓ | {format_metric(results.quad_fail_neg_hall)} | Failed due to FP on v⁻ |")
    print(f"| Fail: ME Violation ↓ | {format_metric(results.quad_fail_me_viol)} | Failed due to Both-Yes |")
    print()
    
    # E) Confidence-based Metrics (if available)
    if results.sep_margin_pos is not None:
        print("### E) Confidence-based Metrics")
        print()
        print("| Metric | Value | Description |")
        print("|--------|-------|-------------|")
        print(f"| Sep Margin (v⁺) ↑ | {format_metric(results.sep_margin_pos, False)} | p(v⁺,q⁺) - p(v⁺,q⁻) |")
        if results.neg_supp is not None:
            print(f"| Neg Suppression ↓ | {format_metric(results.neg_supp, False)} | max{{p(v⁻,q⁺), p(v⁻,q⁻)}} |")
        if results.pcm is not None:
            print(f"| PCM ↑ | {format_metric(results.pcm, False)} | Pairwise Contrast Margin |")
        if results.ece is not None:
            print(f"| ECE ↓ | {format_metric(results.ece, False)} | Expected Calibration Error |")
        if results.ece_at_neg is not None:
            print(f"| ECE@Neg ↓ | {format_metric(results.ece_at_neg, False)} | ECE on negative videos only |")
        print()
    
    # F) Behavior Diagnostic Metrics
    print("### F) Behavior Diagnostic Metrics")
    print()
    print("**Signal Sensitivity Analysis**")
    print()
    print("| Metric | Value | Description |")
    print("|--------|-------|-------------|")
    print(f"| Video Sensitivity (VS) | {format_metric(results.video_sensitivity, False)} | Prediction change when swapping v⁺↔v⁻ |")
    if results.video_sensitivity_p is not None:
        print(f"| VS (score-based) | {format_metric(results.video_sensitivity_p, False)} | Score-based video sensitivity |")
    print(f"| Question Sensitivity (QS) | {format_metric(results.question_sensitivity, False)} | Prediction change when swapping q⁺↔q⁻ |")
    if results.question_sensitivity_p is not None:
        print(f"| QS (score-based) | {format_metric(results.question_sensitivity_p, False)} | Score-based question sensitivity |")
    if results.visual_reliance_index is not None:
        print(f"| Visual Reliance Index (VRI) ↑ | {format_metric(results.visual_reliance_index, False)} | VS/(VS+QS): relative visual reliance |")
    print()
    
    print("**Vision-Language Binding**")
    print()
    print("| Metric | Value | Description |")
    print("|--------|-------|-------------|")
    print(f"| Selective Video Effect (SVE) ↑ | {format_metric(results.selective_video_effect)} | Video affects q⁺ but not q⁻ |")
    print(f"| Spurious Video Effect ↓ | {format_metric(results.spurious_video_effect)} | Video spuriously affects q⁻ |")
    print(f"| Negative Prompt Effect (NPE) | {format_metric(results.negative_prompt_effect, False)} | Language effect on v⁻ |")
    if results.negative_prompt_effect_p is not None:
        print(f"| NPE (score-based) | {format_metric(results.negative_prompt_effect_p, False)} | Score-based NPE |")
    print()
    
    print("**Error Attribution Modes**")
    print()
    print("| Metric | Value | Description |")
    print("|--------|-------|-------------|")
    print(f"| Language Prior Yes ↓ | {format_metric(results.language_prior_yes)} | Always Yes for q⁺ (ignores video) |")
    print(f"| Visual Miss ↓ | {format_metric(results.visual_miss)} | Always No for q⁺ (overly conservative) |")
    print()
    print("*Note: Language Prior Yes relates to Hall@q⁺ when model ignores video content.*")
    print("*Visual Miss relates to Omiss@q⁺ when model fails to detect events in positive videos.*")
    print()


SUMMARY_COLUMNS = [
    ('n_pairs', 'Pairs'), ('n_invalid', 'Invalid'), ('ba_acc', 'BaAcc'),
    ('mcc_score', 'MCCS'), ('quad_acc', 'QuadAcc'), ('vs', 'VS'), ('qs', 'QS'),
    ('gvrs', 'GVRS'), ('sve', 'SVE'),
]
METRIC_COLUMNS = [
    'contr_q_pos', 'reject_q_neg', 'video_cons', 'contr_v_pos', 'reject_v_neg',
    'question_cons', 'ba_acc', 'mcc_score', 'quad_acc', 'vs', 'qs', 'gvrs', 'sve',
    'n_pairs', 'n_invalid',
]


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        description="Unified evaluation for CCTVBench",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python -m evaluation.unified_evaluation --questions path/to/data/questions.jsonl \\
      --pred-dir path/to/predictions --out eval_out
  python -m evaluation.unified_evaluation --questions Q --pred-dir D --out eval_out \\
      --runs Qwen3-VL-2B gpt-5-mini --per-category
        """
    )
    parser.add_argument('--questions', required=True,
                        help='Path to data/questions.jsonl')
    parser.add_argument('--pred-dir', required=True,
                        help='Directory containing <run>.jsonl prediction files')
    parser.add_argument('--out', default='eval_out',
                        help='Output directory (metrics.csv, metrics.json, '
                             'failure_composition.csv, unified_eval_report.md)')
    parser.add_argument('--runs', nargs='+', default=None,
                        help='Run names to evaluate (default: every .jsonl file in --pred-dir)')
    parser.add_argument('--all-pairs', action='store_true',
                        help='Use every answered question instead of only the question pairs '
                             'with all four predictions present')
    parser.add_argument('--per-category', action='store_true',
                        help='Include per-category breakdown')
    parser.add_argument('--comparison', action='store_true',
                        help='Generate comparison table across models (default: True if multiple models)')
    
    args = parser.parse_args(argv)
    
    # Find prediction files
    model_files = {}
    if args.runs:
        for model in args.runs:
            path = os.path.join(args.pred_dir, f"{model}.jsonl")
            if os.path.exists(path):
                model_files[model] = path
            else:
                print(f"Warning: No prediction file found for run '{model}'", file=sys.stderr)
    else:
        for name in sorted(os.listdir(args.pred_dir), key=str.lower):
            if name.endswith('.jsonl'):
                model_files[name[:-len('.jsonl')]] = os.path.join(args.pred_dir, name)
    
    if not model_files:
        print("Error: No prediction files found", file=sys.stderr)
        sys.exit(1)
    
    os.makedirs(args.out, exist_ok=True)
    out_md = os.path.join(args.out, 'unified_eval_report.md')
    
    # Store all model results for comparison
    all_model_results = {}
    all_model_category_results = defaultdict(dict)
    summaries = {}
    compositions = {}
    
    with open(out_md, 'w', encoding='utf-8') as f:
        original_stdout = sys.stdout
        sys.stdout = f
        
        try:
            print("# Unified Evaluation Report")
            print()
            print(f"**Generated**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print()
            print("---")
            
            # Evaluate each model
            for model, filepath in model_files.items():
                print(f"\n# Model: {model}")
                print()
                
                samples, info = load_samples(args.questions, filepath,
                                             common_pairs=not args.all_pairs)
                print(f"Loaded {len(samples)} samples from {os.path.basename(filepath)} "
                      f"({info['n_pairs_missing']} of {info['n_pairs_total']} question pairs missing)")
                print()
                
                # Evaluate
                results = evaluate_samples(samples, compute_per_category=args.per_category)
                all_model_results[model] = results
                summaries[model] = summarize_results(results, samples)
                compositions[model] = compute_failure_composition(samples)
                
                # Store per-category results
                if args.per_category and results.per_category:
                    for cat, cat_results in results.per_category.items():
                        all_model_category_results[cat][model] = cat_results
                
                # Print overall results
                print_markdown_report(model, results, "Overall")
                
                # Print per-category results if requested
                if args.per_category and results.per_category:
                    print("\n## Per-Category Breakdown")
                    print()
                    for cat, cat_results in sorted(results.per_category.items()):
                        print_markdown_report(model, cat_results, f"Category: {cat}")
                
                print("\n---\n")
            
            # Print comparison table if multiple models or explicitly requested
            if len(all_model_results) > 1 or args.comparison:
                print("\n" + "="*80 + "\n")
                
                # Print metrics-by-metric format (all models for each metric)
                print_metrics_by_metric(all_model_results)
                
                print("\n" + "="*80 + "\n")
                
                # Print traditional comparison table (all metrics for each model)
                print_comparison_table(all_model_results)
                
                # Per-category comparisons if requested
                if args.per_category and all_model_category_results:
                    for cat in sorted(all_model_category_results.keys()):
                        cat_models = all_model_category_results[cat]
                        if len(cat_models) > 1:
                            print("\n" + "="*80 + "\n")
                            print(f"\n# Cross-Model Comparison - Category: {cat}")
                            print()
                            print_comparison_table(cat_models)
            
            # Add metric definitions
            print("\n# Metric Definitions")
            print()
            print("## A) Basic Classification Metrics")
            print("- **Accuracy**: Overall classification accuracy")
            print("- **Balanced Accuracy**: Average of TPR and TNR (handles class imbalance)")
            print("- **Precision**: TP / (TP + FP)")
            print("- **Recall**: TP / (TP + FN)")
            print("- **F1 Score**: Harmonic mean of Precision and Recall")
            print("- **MCC**: Matthews Correlation Coefficient (ranges from -1 to 1)")
            print("- **Score_cls**: Classification Score = ((MCC + 1) / 2)² (maps MCC from [-1,1] to [0,1] and squares it)")
            print()
            print("## B) Video Pair Based Metrics")
            print("- **Flip Acc (q⁺)**: Rate of correct flip from Yes on positive video to No on negative video")
            print("- **Hall@q⁺/Hall@q⁻**: Hallucination rate on negative videos (predicting Yes when should be No)")
            print("- **Omiss@q⁺**: Omission rate on positive videos (predicting No when should be Yes)")
            print()
            print("## C) Question Pair Based Metrics")
            print("- **ME-Viol**: Mutual-Exclusivity Violation (predicting Yes to both q⁺ and q⁻)")
            print("- **1-vs-1 OK**: Rate of correct (Yes, No) pattern on positive videos")
            print("- **Both-No**: Conservative error pattern (No, No) on positive videos")
            print("- **Swap**: Wrong alternative error (No, Yes) on positive videos")
            print("- **All-No**: Correct (No, No) pattern on negative videos")
            print()
            print("## D) Quadruple Accuracy")
            print("- **Quad Acc**: Rate of getting all 4 predictions correct:")
            print("  - ŷ(v⁺, q⁺) = 1 (Yes)")
            print("  - ŷ(v⁺, q⁻) = 0 (No)")
            print("  - ŷ(v⁻, q⁺) = 0 (No)")
            print("  - ŷ(v⁻, q⁻) = 0 (No)")
            print("- **Failure modes**: Decomposition of why quadruples fail")
            print()
            print("## E) Confidence-based Metrics (if available)")
            print("- **Sep Margin**: How much more confident model is on q⁺ vs q⁻ (on positive video)")
            print("- **Neg Suppression**: Maximum confidence on negative videos (should be low)")
            print("- **PCM**: Pairwise Contrast Margin (overall separation)")
            print("- **ECE**: Expected Calibration Error (confidence vs accuracy alignment)")
            print()
            
        finally:
            sys.stdout = original_stdout
    
    # Machine-readable outputs (percent, unrounded)
    with open(os.path.join(args.out, 'metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['run'] + METRIC_COLUMNS)
        for model, summary in summaries.items():
            writer.writerow([model] + [summary[k] for k in METRIC_COLUMNS])
    with open(os.path.join(args.out, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(summaries, f, indent=2)
    with open(os.path.join(args.out, 'failure_composition.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['run'] + list(FAILURE_COMPOSITION_KEYS))
        for model, comp in compositions.items():
            writer.writerow([model] + [comp[k] for k in FAILURE_COMPOSITION_KEYS])
    
    # Summary on stdout
    width = max(len('Run'), max(len(m) for m in summaries))
    print(f"{'Run':<{width}} " + " ".join(f"{label:>8}" for _, label in SUMMARY_COLUMNS))
    for model, summary in summaries.items():
        cells = [f"{summary[k]:>8d}" if isinstance(summary[k], int) else f"{summary[k]:>8.2f}"
                 for k, _ in SUMMARY_COLUMNS]
        print(f"{model:<{width}} " + " ".join(cells))
    print()
    print(f"Evaluation complete! Results saved to: {args.out}")


if __name__ == "__main__":
    main()

