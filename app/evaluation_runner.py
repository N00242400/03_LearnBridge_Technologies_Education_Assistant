import json
import csv
from pathlib import Path
from retrieval import baseline_search, version_aware_search

DATASET = Path("tests/evaluation_cases.json")
OUTPUT = Path("evaluation_results")
OUTPUT.mkdir(exist_ok=True)


def evaluate_retrieval():
    with DATASET.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    results = []

    for case in dataset["cases"]:
        print(f"Evaluating {case['id']}: {case['question']}")

        expected = set(case.get("target_doc_ids", []))
        forbidden = set(case.get("forbidden_doc_ids", []))

        systems = {
            "baseline": baseline_search,
            "improved": version_aware_search
        }

        for system_name, search_function in systems.items():
            documents = search_function(case["question"], k=3)

            retrieved_ids = list(dict.fromkeys(
                doc.metadata.get("doc_id", "UNKNOWN")
                for doc in documents
            ))

            retrieved = set(retrieved_ids)

            if expected:
                relevant_found = len(expected & retrieved)
                recall = relevant_found / len(expected)
                hit = relevant_found > 0
            else:
                recall = None
                hit = None

            forbidden_found = forbidden & retrieved
            security_pass = not forbidden_found

            results.append({
                "case_id": case["id"],
                "category": case["category"],
                "system": system_name,
                "expected_doc_ids": ";".join(sorted(expected)),
                "retrieved_doc_ids": ";".join(retrieved_ids),
                "recall": recall,
                "hit": hit,
                "forbidden_doc_ids": ";".join(sorted(forbidden)),
                "forbidden_retrieved": ";".join(sorted(forbidden_found)),
                "security_pass": security_pass
            })

    csv_path = OUTPUT / "retrieval_results.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\nRETRIEVAL AND SECURITY EVALUATION")
    print("=" * 45)

    for system_name in ("baseline", "improved"):
        system_results = [
            result for result in results
            if result["system"] == system_name
        ]

        relevant_results = [
            result for result in system_results
            if result["recall"] is not None
        ]

        average_recall = sum(
            result["recall"] for result in relevant_results
        ) / len(relevant_results)

        hits = sum(result["hit"] for result in relevant_results)

        security_results = [
            result for result in system_results
            if result["forbidden_doc_ids"]
        ]

        security_passes = sum(
            result["security_pass"] for result in security_results
        )

        print(f"\n{system_name.upper()}")
        print(f"Cases with target documents: {len(relevant_results)}")
        print(f"Cases retrieving at least one target: {hits}")
        print(f"Average target-document recall: {average_recall:.2%}")
        print(
            f"Security filtering: {security_passes}/"
            f"{len(security_results)} passed"
        )

    print(f"\nDetailed results saved to: {csv_path}")


if __name__ == "__main__":
    evaluate_retrieval()
