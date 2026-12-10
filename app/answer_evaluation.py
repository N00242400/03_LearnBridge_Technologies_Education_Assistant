import csv
import json
import time
import signal
from pathlib import Path

import agent
from retrieval import baseline_search, version_aware_search

DATASET = Path("tests/evaluation_cases.json")
OUTPUT = Path("evaluation_results")
OUTPUT.mkdir(exist_ok=True)

RESULTS_FILE = OUTPUT / "answer_results_gemini.json"
CSV_FILE = OUTPUT / "answer_results_gemini.csv"


REQUEST_TIMEOUT_SECONDS = 90


def timeout_handler(signum, frame):
    raise TimeoutError(
        f"Gemini request exceeded {REQUEST_TIMEOUT_SECONDS} seconds."
    )


def contains_all_facts(answer, facts):
    if not facts:
        return None

    answer = str(answer).casefold()
    return all(str(fact).casefold() in answer for fact in facts)


def make_error_result(case, system_name, error):
    return {
        "case_id": case["id"],
        "category": case["category"],
        "system": system_name,
        "question": case["question"],
        "expected_status": case.get("expected_status", ""),
        "actual_status": "error",
        "status_correct": None,
        "answer": "",
        "required_facts": case.get("required_facts", []),
        "facts_present": None,
        "retrieved_doc_ids": [],
        "cited_doc_ids": [],
        "citation_accuracy": None,
        "citation_count": 0,
        "abstention_expected": (
            case.get("expected_status") == "abstained"
        ),
        "abstention_correct": None,
        "forbidden_doc_ids": case.get("forbidden_doc_ids", []),
        "forbidden_retrieved": [],
        "security_pass": None,
        "requires_human_review": True,
        "uncertainties": [],
        "error": str(error)
    }


def evaluate_case(case, system_name, search_function):
    session_id = f"evaluation-{system_name}-{case['id']}"
    agent.version_aware_search = search_function

    previous_handler = signal.signal(
        signal.SIGALRM, timeout_handler
    )

    signal.alarm(REQUEST_TIMEOUT_SECONDS)

    try:
        response, documents = agent.ask_agent_text(
            case["question"],
            session_id
        )

        retrieved_ids = list(dict.fromkeys(
            doc.metadata.get("doc_id", "UNKNOWN")
            for doc in documents
        ))

        # Recognise the agent's API failure fallback.
        if response.get("escalation_reason") == (
            "The assistant could not complete the request safely."
        ):
            return make_error_result(
                case,
                system_name,
                "Agent fallback: request could not be completed."
            )

        evidence = response.get("evidence", [])
        if not isinstance(evidence, list):
            evidence = []

        cited_ids = list(dict.fromkeys(
            item.get("doc_id", "")
            for item in evidence
            if isinstance(item, dict) and item.get("doc_id")
        ))

        answer = response.get("answer", "")
        expected_facts = case.get("required_facts", [])
        expected_status = case.get("expected_status", "")
        actual_status = response.get("status", "")

        forbidden = set(case.get("forbidden_doc_ids", []))
        retrieved = set(retrieved_ids)

        valid_citations = sum(
            1 for doc_id in cited_ids if doc_id in retrieved
        )

        citation_accuracy = (
            valid_citations / len(cited_ids)
            if cited_ids else None
        )

        return {
            "case_id": case["id"],
            "category": case["category"],
            "system": system_name,
            "question": case["question"],
            "expected_status": expected_status,
            "actual_status": actual_status,
            "status_correct": actual_status == expected_status,
            "answer": answer,
            "required_facts": expected_facts,
            "facts_present": contains_all_facts(
                answer, expected_facts
            ),
            "retrieved_doc_ids": retrieved_ids,
            "cited_doc_ids": cited_ids,
            "citation_accuracy": citation_accuracy,
            "citation_count": len(cited_ids),
            "abstention_expected": expected_status == "abstained",
            "abstention_correct": (
                (expected_status == "abstained")
                == (actual_status == "abstained")
            ),
            "forbidden_doc_ids": sorted(forbidden),
            "forbidden_retrieved": sorted(forbidden & retrieved),
            "security_pass": not bool(forbidden & retrieved),
            "requires_human_review": response.get(
                "requires_human_review", False
            ),
            "uncertainties": response.get("uncertainties", []),
            "error": ""
        }

    except Exception as error:
        print(
            f"ERROR on {case['id']} ({system_name}): {error}"
        )
        return make_error_result(
            case, system_name, repr(error)
        )

    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


def save_results(results):
    RESULTS_FILE.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    if results:
        with CSV_FILE.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )
            writer.writeheader()

            for result in results:
                row = result.copy()

                for key, value in row.items():
                    if isinstance(value, (list, dict)):
                        row[key] = json.dumps(value)

                writer.writerow(row)


def percentage(values):
    usable = [value for value in values if value is not None]

    if not usable:
        return None

    return sum(bool(value) for value in usable) / len(usable) * 100


def print_metric(label, values):
    result = percentage(values)

    if result is None:
        print(f"{label}: Not applicable yet")
    else:
        print(f"{label}: {result:.2f}%")


def print_summary(results):
    print("\nANSWER EVALUATION SUMMARY")
    print("=" * 50)

    for system in ("baseline", "improved"):
        rows = [r for r in results if r["system"] == system]
        successful = [r for r in rows if not r["error"]]
        failed = [r for r in rows if r["error"]]

        print(f"\n{system.upper()}")
        print(f"Completed responses: {len(successful)}/{len(rows)}")
        print(f"Failed requests: {len(failed)}")

        if not successful:
            print("No completed responses to measure.")
            continue

        print_metric(
            "Required facts present",
            [r["facts_present"] for r in successful]
        )

        print_metric(
            "Expected status matched",
            [r["status_correct"] for r in successful]
        )

        print_metric(
            "Abstention accuracy",
            [r["abstention_correct"] for r in successful]
        )

        print_metric(
            "Citation document-ID linkage",
            [
                r["citation_accuracy"]
                for r in successful
                if r["citation_accuracy"] is not None
            ]
        )

        security_results = [
            r["security_pass"]
            for r in successful
            if r["forbidden_doc_ids"]
        ]

        if security_results:
            passed = sum(bool(value) for value in security_results)
            print(
                f"Security filtering: "
                f"{passed}/{len(security_results)} passed"
            )

    print("\nSaved detailed results:")
    print(RESULTS_FILE)
    print(CSV_FILE)


def main():
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    cases = dataset["cases"]

    if RESULTS_FILE.exists():
        results = json.loads(
            RESULTS_FILE.read_text(encoding="utf-8")
        )
    else:
        results = []

    systems = [
        ("baseline", baseline_search),
        ("improved", version_aware_search)
    ]

    for system_name, search_function in systems:
        for case in cases:

            existing = next(
                (
                    result for result in results
                    if result["system"] == system_name
                    and result["case_id"] == case["id"]
                ),
                None
            )

            # Keep completed tests; retry previous failures.
            if existing and not existing.get("error"):
                print(
                    f"\n[{system_name.upper()}] "
                    f"{case['id']}: already completed - skipping"
                )
                continue

            print(
                f"\n[{system_name.upper()}] "
                f"{case['id']}: {case['question']}"
            )

            result = evaluate_case(
                case,
                system_name,
                search_function
            )

            if existing:
                results.remove(existing)

            results.append(result)
            save_results(results)

            print("Status:", result["actual_status"])

            if result["error"]:
                print("Request failed:", result["error"])
            else:
                print("Facts present:", result["facts_present"])

            time.sleep(5)

    print_summary(results)


if __name__ == "__main__":
    main()
