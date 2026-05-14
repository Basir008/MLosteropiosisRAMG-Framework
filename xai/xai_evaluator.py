"""
Quantitative XAI evaluation metrics and radiologist survey generator.

AOPCEvaluator: Computes AOPC, Comprehensiveness, and Sufficiency
               for a set of attribution maps.

LikertSurveyGenerator: Generates a self-contained HTML survey
                        for radiologist validation of XAI cases.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

LABEL_NAMES = {0: "Normal", 1: "Osteopenia", 2: "Osteoporosis"}


# --------------------------------------------------------------------------- #
#  AOPC Evaluator                                                              #
# --------------------------------------------------------------------------- #

class AOPCEvaluator:
    """
    Evaluates attribution quality via three perturbation metrics:

    AOPC (Area Over Perturbation Curve):
        Measures how much the prediction degrades as top-K
        important features are progressively masked. Higher = better.

    Comprehensiveness:
        Score drop when ALL important features are masked at once.
        Higher = the attribution identifies truly important features.

    Sufficiency:
        Score drop when ONLY important features are kept.
        Lower = the explanation is sufficient to retain prediction.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str,
        perturbation_steps: int = 10,
        mask_value: float = 0.0,
    ) -> None:
        """
        Parameters
        ----------
        model : nn.Module
            OsteoporosisFramework.
        device : str
        perturbation_steps : int
            Number of feature removal steps for AOPC curve.
        mask_value : float
            Value to substitute for masked features.
        """
        self.model = model
        self.device = device
        self.steps = perturbation_steps
        self.mask_value = mask_value

    def _predict_proba(
        self, batch: dict, tabular_override: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Run model and return class probabilities."""
        self.model.eval()
        if tabular_override is not None:
            batch = dict(batch)
            batch["tabular"] = tabular_override
        with torch.no_grad():
            logits, _ = self.model.forward_inference(batch, self.device)
        return F.softmax(logits, dim=-1).cpu()

    def _top_k_mask(
        self,
        shap_values: np.ndarray,
        class_idx: int,
        k: int,
    ) -> np.ndarray:
        """Return boolean mask selecting top-k features by abs SHAP."""
        abs_shap = np.abs(shap_values[:, class_idx])   # (12,)
        mask = np.zeros(len(abs_shap), dtype=bool)
        top_k_idx = np.argsort(abs_shap)[::-1][:k]
        mask[top_k_idx] = True
        return mask

    def compute_aopc(
        self,
        batch: dict,
        shap_values: np.ndarray,
        target_class: int,
    ) -> float:
        """
        Compute AOPC score for one sample.

        Parameters
        ----------
        batch : dict
            Single-item batch.
        shap_values : np.ndarray
            (12, 3) SHAP values for this sample.
        target_class : int

        Returns
        -------
        float — AOPC score.
        """
        tabular = batch["tabular"].to(self.device)
        n_features = tabular.shape[-1]
        k_list = np.linspace(1, n_features, num=self.steps, dtype=int)

        orig_proba = self._predict_proba(batch)[0, target_class].item()
        aopc_sum = 0.0

        for k in k_list:
            mask = self._top_k_mask(shap_values, target_class, k)
            perturbed = tabular.clone()
            perturbed[:, mask] = self.mask_value
            proba = self._predict_proba(batch, perturbed)[0, target_class].item()
            aopc_sum += orig_proba - proba

        return aopc_sum / self.steps

    def compute_comprehensiveness(
        self,
        batch: dict,
        shap_values: np.ndarray,
        target_class: int,
        top_fraction: float = 0.5,
    ) -> float:
        """
        Compute comprehensiveness: drop when top-50% features masked.

        Returns
        -------
        float — comprehensiveness score.
        """
        tabular = batch["tabular"].to(self.device)
        n_features = tabular.shape[-1]
        k = max(1, int(n_features * top_fraction))

        orig = self._predict_proba(batch)[0, target_class].item()
        mask = self._top_k_mask(shap_values, target_class, k)
        perturbed = tabular.clone()
        perturbed[:, mask] = self.mask_value
        masked = self._predict_proba(batch, perturbed)[0, target_class].item()
        return orig - masked

    def compute_sufficiency(
        self,
        batch: dict,
        shap_values: np.ndarray,
        target_class: int,
        top_fraction: float = 0.5,
    ) -> float:
        """
        Compute sufficiency: drop when ONLY top-50% features kept.

        Returns
        -------
        float — sufficiency score (lower is better).
        """
        tabular = batch["tabular"].to(self.device)
        n_features = tabular.shape[-1]
        k = max(1, int(n_features * top_fraction))

        orig = self._predict_proba(batch)[0, target_class].item()
        mask = self._top_k_mask(shap_values, target_class, k)
        perturbed = tabular.clone()
        perturbed[:, ~mask] = self.mask_value  # keep only top features
        sufficient = self._predict_proba(batch, perturbed)[0, target_class].item()
        return orig - sufficient

    def evaluate_batch(
        self,
        batches: List[dict],
        shap_values_list: List[np.ndarray],
        target_classes: List[int],
    ) -> Dict[str, float]:
        """
        Aggregate AOPC, Comprehensiveness, Sufficiency over multiple samples.

        Parameters
        ----------
        batches : List[dict]
        shap_values_list : List[np.ndarray]  each (12, 3)
        target_classes : List[int]

        Returns
        -------
        Dict with 'aopc', 'comprehensiveness', 'sufficiency' keys.
        """
        aopcs, comps, suffs = [], [], []
        for batch, shap_vals, tgt in zip(batches, shap_values_list, target_classes):
            try:
                aopcs.append(self.compute_aopc(batch, shap_vals, tgt))
                comps.append(self.compute_comprehensiveness(batch, shap_vals, tgt))
                suffs.append(self.compute_sufficiency(batch, shap_vals, tgt))
            except Exception as exc:
                logger.warning("XAI metric computation failed: %s", exc)

        return {
            "aopc":              float(np.mean(aopcs)) if aopcs else float("nan"),
            "comprehensiveness": float(np.mean(comps)) if comps else float("nan"),
            "sufficiency":       float(np.mean(suffs)) if suffs else float("nan"),
        }


# --------------------------------------------------------------------------- #
#  Radiologist Likert Survey Generator                                         #
# --------------------------------------------------------------------------- #

class LikertSurveyGenerator:
    """
    Generates a self-contained HTML survey for radiologist XAI validation.

    Each case presents:
      - Predicted class + confidence
      - GradCAM overlay image (base64 embedded)
      - SHAP top features list
      - Ontology reasoning trace
      - Likert-scale questions (1–5)
    """

    LIKERT_QUESTIONS = [
        "The highlighted regions are anatomically relevant for osteoporosis assessment.",
        "The clinical feature importance list reflects sound clinical reasoning.",
        "The AI explanation would support my diagnostic decision.",
        "I trust the AI's prediction based on the explanation provided.",
        "Overall, the explanation quality is satisfactory for clinical use.",
    ]

    def generate_survey(
        self,
        cases: List[dict],
        output_path: str,
        max_cases: int = 20,
    ) -> None:
        """
        Generate an HTML survey file.

        Parameters
        ----------
        cases : List[dict]
            List of XAI case dicts from evaluate.py:
            {case_id, predicted_class, confidence, t_score,
             reasoning_trace, shap_top_features, gradcam_path, true_label}.
        output_path : str
            Path for the output HTML file.
        max_cases : int
        """
        cases = cases[:max_cases]
        html = self._build_html(cases)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info("Radiologist survey saved to %s (%d cases)", out, len(cases))

    def _build_html(self, cases: List[dict]) -> str:
        """Build the complete HTML document."""
        case_html = "\n".join(self._build_case_html(i, c) for i, c in enumerate(cases))
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Osteoporosis AI — Radiologist XAI Survey</title>
<style>
  body {{ font-family: Arial, sans-serif; max-width: 900px; margin: 0 auto; padding: 20px; }}
  .case {{ border: 2px solid #ddd; border-radius: 8px; margin: 30px 0; padding: 20px; }}
  .case-header {{ background: #f0f4ff; padding: 10px; border-radius: 4px; margin-bottom: 15px; }}
  .predicted-label {{ font-size: 1.3em; font-weight: bold; color: #1a3a6b; }}
  .confidence {{ color: #666; }}
  .shap-table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
  .shap-table th, .shap-table td {{ border: 1px solid #ccc; padding: 6px 12px; text-align: left; }}
  .shap-table th {{ background: #e8ecf8; }}
  .likert-question {{ margin: 12px 0; }}
  .likert-scale {{ display: flex; gap: 10px; margin: 6px 0 6px 20px; }}
  .likert-scale label {{ cursor: pointer; }}
  .reasoning {{ font-size: 0.9em; color: #444; background: #f9f9f9; padding: 10px;
               border-left: 3px solid #1a3a6b; margin: 10px 0; }}
  .submit-btn {{ background: #1a3a6b; color: white; padding: 14px 32px;
                border: none; border-radius: 6px; font-size: 1.1em; cursor: pointer; }}
  .submit-btn:hover {{ background: #2a4a8b; }}
  h1 {{ color: #1a3a6b; }}
  .disclaimer {{ background: #fff3cd; padding: 12px; border-radius: 6px;
                border-left: 4px solid #ffc107; margin: 20px 0; font-size: 0.9em; }}
</style>
</head>
<body>
<h1>Osteoporosis AI System — Expert Validation Survey</h1>

<div class="disclaimer">
  <strong>Important:</strong> This system is a SCREENING TOOL only and does not replace
  clinical diagnosis. T-scores are estimated from X-ray (not DXA gold standard).
  Your feedback is used for research validation only — not clinical deployment.
</div>

<p>Please evaluate each AI explanation for clinical relevance and trustworthiness.
Rate each statement from 1 (Strongly Disagree) to 5 (Strongly Agree).</p>

<form id="surveyForm" onsubmit="submitSurvey(event)">
{case_html}
<div style="text-align:center; margin: 40px 0;">
  <button type="submit" class="submit-btn">Submit Responses</button>
</div>
</form>

<script>
function submitSurvey(event) {{
  event.preventDefault();
  const data = {{}};
  const form = document.getElementById('surveyForm');
  const inputs = form.querySelectorAll('input[type="radio"]:checked');
  inputs.forEach(inp => {{ data[inp.name] = inp.value; }});
  const blob = new Blob([JSON.stringify(data, null, 2)], {{type: 'application/json'}});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'survey_responses.json';
  a.click();
  alert('Thank you! Your responses have been downloaded as survey_responses.json.\\nPlease email this file to the research team.');
}}
</script>
</body>
</html>"""

    def _build_case_html(self, idx: int, case: dict) -> str:
        """Build HTML for a single XAI case."""
        pred_cls  = int(case.get("predicted_class", 0))
        true_cls  = int(case.get("true_label", -1))
        pred_name = LABEL_NAMES.get(pred_cls, "Unknown")
        true_name = LABEL_NAMES.get(true_cls, "Unknown")
        conf = float(case.get("confidence", 0.0)) * 100
        t_score = case.get("t_score", "N/A")
        case_id = case.get("case_id", f"case_{idx+1}")
        reasoning = case.get("reasoning_trace", "No reasoning trace available.")
        shap_feats = case.get("shap_top_features", [])

        shap_rows = ""
        for feat_info in shap_feats:
            name  = feat_info.get("feature", "")
            shap_v = feat_info.get("shap", 0.0)
            direction = "↑ Risk" if shap_v > 0 else "↓ Risk"
            shap_rows += f"<tr><td>{name}</td><td>{shap_v:.4f}</td><td>{direction}</td></tr>\n"

        questions_html = ""
        for q_idx, question in enumerate(self.LIKERT_QUESTIONS):
            q_key = f"case{idx+1}_q{q_idx+1}"
            scale_html = " ".join(
                f'<label><input type="radio" name="{q_key}" value="{v}" required> {v}</label>'
                for v in range(1, 6)
            )
            questions_html += f"""<div class="likert-question">
  <strong>Q{q_idx+1}:</strong> {question}<br/>
  <div class="likert-scale">
    <span style="color:#888">Strongly Disagree (1)</span>
    {scale_html}
    <span style="color:#888">(5) Strongly Agree</span>
  </div>
</div>"""

        return f"""<div class="case" id="{case_id}">
<div class="case-header">
  <span class="predicted-label">Case {idx+1} — Predicted: {pred_name}</span>
  <span class="confidence"> ({conf:.1f}% confidence)</span>
  &nbsp;|&nbsp; True label: <strong>{true_name}</strong>
  &nbsp;|&nbsp; T-score estimate: <strong>{t_score}</strong>
</div>

<h3>Clinical Reasoning Trace</h3>
<div class="reasoning">{reasoning}</div>

<h3>Top Clinical Features (SHAP Values, Class: {pred_name})</h3>
<table class="shap-table">
  <tr><th>Feature</th><th>SHAP Value</th><th>Direction</th></tr>
  {shap_rows}
</table>

<h3>Expert Evaluation</h3>
{questions_html}
</div>"""
