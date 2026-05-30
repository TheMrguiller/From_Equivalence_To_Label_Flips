import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
import pandas as pd
import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations

from sklearn.metrics import cohen_kappa_score, confusion_matrix


def _compute_ac1(values_1, values_2):
    """Compute Gwet's AC1 (Agreement Coefficient 1) for nominal data with class imbalance.
    AC1 is robust to class imbalance and is preferred over Cohen's kappa when classes are unbalanced."""
    if len(values_1) != len(values_2) or len(values_1) == 0:
        return None

    n = len(values_1)
    unique_labels = sorted(set(values_1) | set(values_2))

    observed_agreement = sum(v1 == v2 for v1, v2 in zip(values_1, values_2)) / n

    po_c = {}
    for label in unique_labels:
        count_1 = sum(1 for v in values_1 if v == label)
        count_2 = sum(1 for v in values_2 if v == label)
        po_c[label] = (count_1 + count_2) / (2 * n)

    pe_ac1 = sum(po_c[label] * (1 - po_c[label]) for label in unique_labels) / len(unique_labels)

    try:
        ac1 = (observed_agreement - pe_ac1) / (1 - pe_ac1) if pe_ac1 < 1 else observed_agreement
    except ZeroDivisionError:
        ac1 = observed_agreement if pe_ac1 == 1 else None

    return ac1


def _load_records(input_path: str):
    df = pd.read_json(input_path)
    records = []

    for _, row in df[["responses", "fields"]].iterrows():
        record_responses = {}
        for response in row["responses"]:
            user_id = response["user_id"]
            values = {}
            for question_name, question_value in response.get("values", {}).items():
                values[question_name] = question_value.get("value")
            record_responses[user_id] = values

        records.append({"fields": row["fields"], "responses": record_responses})

    return records


def _collect_questions(records):
    questions = set()
    for record in records:
        for response in record["responses"].values():
            for question_name in response.keys():
                if "reason" in question_name:
                    continue
                questions.add(question_name)
    return sorted(questions)


def _compute_question_report(records, question_name):
    labels_by_user = defaultdict(list)
    pairwise_by_users = defaultdict(lambda: ([], []))
    class_counts = Counter()
    agreement_items = 0
    disagreement_items = 0
    total_items = 0

    def _pair_key(user_id_1, user_id_2):
        return tuple(sorted((user_id_1, user_id_2)))

    for record in records:
        values_by_user = {
            user_id: response[question_name]
            for user_id, response in record["responses"].items()
            if question_name in response and response[question_name] is not None
        }

        if len(values_by_user) < 2:
            continue

        total_items += 1
        labels = list(values_by_user.values())
        class_counts.update(labels)

        if len(set(labels)) == 1:
            agreement_items += 1
        else:
            disagreement_items += 1

        for user_id, label in values_by_user.items():
            labels_by_user[user_id].append(label)

        for user_id_1, user_id_2 in combinations(sorted(values_by_user.keys()), 2):
            label_1 = values_by_user[user_id_1]
            label_2 = values_by_user[user_id_2]
            pairwise_values_1, pairwise_values_2 = pairwise_by_users[_pair_key(user_id_1, user_id_2)]
            pairwise_values_1.append(label_1)
            pairwise_values_2.append(label_2)
            pairwise_by_users[_pair_key(user_id_1, user_id_2)] = (pairwise_values_1, pairwise_values_2)

    annotation_counts = {user_id: len(values) for user_id, values in labels_by_user.items()}
    max_annotation_count = max(annotation_counts.values(), default=0)
    selected_user_ids = [user_id for user_id, count in annotation_counts.items() if count == max_annotation_count]
    user_ids = sorted(labels_by_user.keys())
    pairwise_kappas = []
    pairwise_agreements = []
    pairwise_ac1_scores = []

    # Detailed metrics per annotator pair
    pairwise_by_pair = {}

    for user_id_1, user_id_2 in combinations(selected_user_ids, 2):
        values_1, values_2 = pairwise_by_users.get(_pair_key(user_id_1, user_id_2), ([], []))
        if not values_1 or not values_2:
            continue
        pair_count = len(values_1)
        raw = sum(left == right for left, right in zip(values_1, values_2)) / pair_count
        pairwise_agreements.append(raw)
        try:
            kappa = cohen_kappa_score(values_1, values_2)
        except Exception:
            kappa = None
        pairwise_kappas.append(kappa)
        ac1 = _compute_ac1(values_1, values_2)
        if ac1 is not None:
            pairwise_ac1_scores.append(ac1)

    # compute detailed metrics only for pairs among the selected users
    for user_id_1, user_id_2 in combinations(selected_user_ids, 2):
        values_1, values_2 = pairwise_by_users.get(_pair_key(user_id_1, user_id_2), ([], []))
        if not values_1 or not values_2:
            continue
        pair_count = len(values_1)
        raw = sum(l == r for l, r in zip(values_1, values_2)) / pair_count
        try:
            kappa = cohen_kappa_score(values_1, values_2)
        except Exception:
            kappa = None
        ac1 = _compute_ac1(values_1, values_2)
        key = f"{user_id_1}|{user_id_2}"
        pairwise_by_pair[key] = {
            "count": pair_count,
            "raw_agreement": raw,
            "kappa": kappa,
            "ac1": ac1,
        }

    selected_pairwise_true = []
    selected_pairwise_pred = []
    if len(selected_user_ids) >= 2:
        for user_id_1, user_id_2 in combinations(selected_user_ids, 2):
            values_1, values_2 = pairwise_by_users.get(_pair_key(user_id_1, user_id_2), ([], []))
            selected_pairwise_true.extend(values_1)
            selected_pairwise_pred.extend(values_2)

    labels = sorted(set(selected_pairwise_true) | set(selected_pairwise_pred))
    matrix = confusion_matrix(selected_pairwise_true, selected_pairwise_pred, labels=labels).tolist() if selected_pairwise_true else []

    raw_agreement = None
    if selected_pairwise_true:
        raw_agreement = sum(left == right for left, right in zip(selected_pairwise_true, selected_pairwise_pred)) / len(selected_pairwise_true)

    return {
        "question": question_name,
        "num_records_with_two_or_more_annotations": total_items,
        "annotation_counts_by_user": annotation_counts,
        "selected_user_ids": selected_user_ids,
        "selected_annotation_count": max_annotation_count,
        "num_agreement_items": agreement_items,
        "num_disagreement_items": disagreement_items,
        "num_adjudicated_items": disagreement_items,
        "item_level_raw_agreement": agreement_items / total_items if total_items else None,
        "raw_agreement": raw_agreement,
        "pairwise_raw_agreement_mean": sum(pairwise_agreements) / len(pairwise_agreements) if pairwise_agreements else None,
        "pairwise_kappa_mean": sum(pairwise_kappas) / len(pairwise_kappas) if pairwise_kappas else None,
        "pairwise_ac1_mean": sum(pairwise_ac1_scores) / len(pairwise_ac1_scores) if pairwise_ac1_scores else None,
        "pairwise_by_pair": pairwise_by_pair,
        "class_balance": dict(class_counts),
        "class_balance_normalized": (
            {label: count / sum(class_counts.values()) for label, count in class_counts.items()}
            if class_counts
            else {}
        ),
        "confusion_matrix_labels": labels,
        "confusion_matrix": matrix,
    }

def _select_model_predictions_from_records(records, model_predictions_df):

    for record in records:
        fields = record["fields"]
        original_sentence = fields["Original Sentence"]
        transformed_sentence = fields["Transformed Sentence"]
        matching_rows = model_predictions_df[
            (model_predictions_df["original_text"] == original_sentence) &
            (model_predictions_df["transformed_text"] == transformed_sentence)
        ]
        judge_valid = matching_rows["judge_valid"].iloc[0] if not matching_rows.empty else None
        transformable = matching_rows["transformable"].iloc[0] if not matching_rows.empty else None
        record["responses"]["judge_model"]={
            "transformation_correct": "YES" if judge_valid==True else "NO",
            "transformability": "YES" if transformable==True else "NO"
        }
    return records

def _extract_transformation_type(transformation_definition):
    """Extract the transformation type name from the full definition text."""
    if not transformation_definition:
        return "Unknown"
    lines = transformation_definition.strip().split("\n")
    for line in lines:
        if line.startswith("**") and line.endswith("**"):
            return line.strip("*").strip()
    return "Unknown"


def _filter_human_annotators(records):
    """Filter out model annotators, keeping only human annotators."""
    filtered_records = []
    for record in records:
        human_responses = {
            user_id: response
            for user_id, response in record["responses"].items()
            if user_id != "judge_model"
        }
        if human_responses:
            filtered_records.append({
                "fields": record["fields"],
                "responses": human_responses
            })
    return filtered_records


def _compute_per_transformation_report(records, question_name):
    """Compute metrics grouped by transformation type for human annotators only."""
    human_records = _filter_human_annotators(records)
    
    records_by_transformation = defaultdict(list)
    for record in human_records:
        transformation_def = record["fields"].get("Transformation Type Definition", "")
        transformation_type = _extract_transformation_type(transformation_def)
        records_by_transformation[transformation_type].append(record)
    
    per_transformation_report = {}
    for transformation_type, transformation_records in sorted(records_by_transformation.items()):
        report = _compute_question_report(transformation_records, question_name)
        report["transformation_type"] = transformation_type
        report["num_records"] = len(transformation_records)
        per_transformation_report[transformation_type] = report
    
    return per_transformation_report


def _print_per_transformation_report(per_transformation_reports, question_name):
    """Print per-transformation metrics for human annotators."""
    print(f"\n{'='*80}")
    print(f"PER-TRANSFORMATION ANALYSIS (Human Annotators Only) - Question: {question_name}")
    print(f"{'='*80}")
    
    summary_data = []
    for transformation_type, report in sorted(per_transformation_reports.items()):
        summary_data.append({
            "transformation": transformation_type,
            "records": report["num_records"],
            "annotated_2+": report["num_records_with_two_or_more_annotations"],
            "agreement": report["num_agreement_items"],
            "disagreement": report["num_disagreement_items"],
            "raw_agreement": report["raw_agreement"],
            "pairwise_kappa": report["pairwise_kappa_mean"],
            "pairwise_ac1": report["pairwise_ac1_mean"],
            "class_balance": report["class_balance"],
        })
    
    for data in summary_data:
        print(f"\n--- {data['transformation']} ---")
        print(f"  Total records: {data['records']}")
        print(f"  Records with 2+ annotations: {data['annotated_2+']}")
        print(f"  Agreement items: {data['agreement']}")
        print(f"  Disagreement items: {data['disagreement']}")
        print(f"  Raw agreement: {data['raw_agreement']:.3f}" if data['raw_agreement'] else "  Raw agreement: N/A")
        print(f"  Mean pairwise kappa: {data['pairwise_kappa']:.3f}" if data['pairwise_kappa'] else "  Mean pairwise kappa: N/A")
        print(f"  Mean pairwise AC1: {data['pairwise_ac1']:.3f}" if data['pairwise_ac1'] else "  Mean pairwise AC1: N/A")
        print(f"  Class balance: {data['class_balance']}")
    
    print(f"\n{'='*80}")
    print("SUMMARY TABLE (Human Annotators)")
    print(f"{'='*80}")
    print(f"{'Transformation':<45} {'N':>5} {'Agree':>6} {'Disagr':>6} {'Raw%':>7} {'Kappa':>7} {'AC1':>7}")
    print("-" * 90)
    for data in summary_data:
        raw_pct = f"{data['raw_agreement']*100:.1f}" if data['raw_agreement'] else "N/A"
        kappa = f"{data['pairwise_kappa']:.3f}" if data['pairwise_kappa'] else "N/A"
        ac1 = f"{data['pairwise_ac1']:.3f}" if data['pairwise_ac1'] else "N/A"
        print(f"{data['transformation']:<45} {data['annotated_2+']:>5} {data['agreement']:>6} {data['disagreement']:>6} {raw_pct:>7} {kappa:>7} {ac1:>7}")


def _print_report(report):
    print(f"\nQuestion: {report['question']}")
    print(f"Records with 2+ annotations: {report['num_records_with_two_or_more_annotations']}")
    print(f"Annotation counts by user: {report['annotation_counts_by_user']}")
    print(f"Selected users: {report['selected_user_ids']} (count={report['selected_annotation_count']})")
    print(f"Agreement items: {report['num_agreement_items']}")
    print(f"Disagreement items: {report['num_disagreement_items']}")
    print(f"Adjudicated items: {report['num_adjudicated_items']}")
    print(f"Raw agreement: {report['raw_agreement']}")
    print(f"Mean pairwise raw agreement: {report['pairwise_raw_agreement_mean']}")
    print(f"Mean pairwise kappa: {report['pairwise_kappa_mean']}")
    print(f"Mean pairwise AC1 (Gwet's alpha): {report['pairwise_ac1_mean']}")
    print(f"Class balance: {report['class_balance']}")
    print(f"Normalized class balance: {report['class_balance_normalized']}")
    print(f"Confusion matrix labels: {report['confusion_matrix_labels']}")
    print(f"Confusion matrix: {report['confusion_matrix']}")
    if report.get("pairwise_by_pair"):
        print("Pairwise metrics by annotator pair:")
        for pair, metrics in sorted(report["pairwise_by_pair"].items()):
            print(f"  {pair}: count={metrics['count']}, raw={metrics['raw_agreement']}, kappa={metrics['kappa']}, ac1={metrics['ac1']}")


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="Analyze Argilla annotations and report inter-annotator agreement")
    argparser.add_argument(
        "--input_path",
        type=str,
        default="data/annotations/sentiment/Semantic_Consistency_DatasetSentiment/records.json",
        help="Path to the exported Argilla records JSON file",
    )
    argparser.add_argument(
        "--model_predictions",
        type=str,
        default="data\\judge_transformability\\sentiment_analysis_datasets.csv",
        help="Optional path to a JSON file containing model predictions for the same records, to include in the report",
    )
    argparser.add_argument(
        "--output_path",
        type=str,
        default="data/annotations/sentiment/Semantic_Consistency_DatasetSentiment/report.json",
        help="Optional path to save the computed report as JSON",
    )
    args = argparser.parse_args()

    records = _load_records(args.input_path)
    questions = _collect_questions(records)
    if "label_preserved" in questions:
        questions.remove("label_preserved")
    if "meaning_preserved" in questions:
        questions.remove("meaning_preserved")
    model_predictions_df = pd.read_csv(args.model_predictions) if args.model_predictions else None
    records = _select_model_predictions_from_records(records, model_predictions_df) if model_predictions_df is not None else records
    report = {question: _compute_question_report(records, question) for question in questions}

    for question_report in report.values():
        _print_report(question_report)

    per_transformation_reports = {}
    for question in questions:
        per_transformation_reports[question] = _compute_per_transformation_report(records, question)
        _print_per_transformation_report(per_transformation_reports[question], question)

    full_report = {
        "overall": report,
        "per_transformation": per_transformation_reports
    }

    if args.output_path:
        with open(args.output_path, "w", encoding="utf-8") as f:
            json.dump(full_report, f, ensure_ascii=False, indent=2)
    