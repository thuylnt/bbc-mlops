"""Stage `validate`: check the raw data with Pandera before anything else runs."""

import sys

import hydra
import pandera.pandas as pa

from common import HYDRA, path, read_csv, write_json


def build_schema(cfg) -> pa.DataFrameSchema:
    not_blank = pa.Check(lambda s: s.str.strip().str.len() > 0, name="text_not_blank")
    return pa.DataFrameSchema(
        {
            cfg.label_column: pa.Column(str, pa.Check.isin(list(cfg.labels)), nullable=False),
            cfg.text_column: pa.Column(str, not_blank, nullable=False),
        },
        strict=True,  # an unexpected column is an error too
    )


def validate(frame, cfg) -> dict:
    """Return a report. `valid` is False when at least one rule is broken."""
    report = {"rows": len(frame), "valid": True, "failures": []}
    try:
        build_schema(cfg).validate(frame, lazy=True)  # lazy: collect every error, not only the first
    except pa.errors.SchemaErrors as error:
        cases = error.failure_cases
        report["valid"] = False
        report["failures"] = [
            {
                "column": str(c.column),
                "rule": str(c.check),
                "row": None if c.index is None or c.index != c.index else int(c.index),
                "value": str(c.failure_case)[:80],
            }
            for c in cases.itertuples()
        ]
        return report
    report["rows_per_label"] = frame[cfg.label_column].value_counts().sort_index().to_dict()
    # Not an error, but worth knowing: identical texts can end up in both train and test.
    report["duplicated_texts"] = int(frame[cfg.text_column].duplicated().sum())
    return report


@hydra.main(**HYDRA)
def main(cfg) -> None:
    report = validate(read_csv(path(cfg.data.raw_path)), cfg.data)
    target = path(cfg.evaluation.reports_dir) / "validation.json"
    write_json(target, report)
    if not report["valid"]:
        print(f"Invalid data, {len(report['failures'])} problem(s), see {target}")
        for failure in report["failures"][:10]:
            print("  ", failure)
        sys.exit(1)
    print(f"Valid data: {report['rows']} rows, {report['duplicated_texts']} duplicated texts")


if __name__ == "__main__":
    main()
