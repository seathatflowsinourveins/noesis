# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo[sql]==0.26.0", "duckdb==2.0.1", "pyarrow==26.0.1"]
# ///
import marimo  # ty: ignore[import-not-found]

__generated_with = "0.26.0"
app = marimo.App(app_title="Pre-wall DuckDB SQL")


@app.cell
def _():
    import os
    from pathlib import Path

    import duckdb
    import marimo as mo  # ty: ignore[import-not-found]

    root = Path(os.environ["TIER0_DATA_ROOT"])
    catalog = root / "manifests/paper_farm_ui/sim_prewall_audit.duckdb"
    return catalog, duckdb, mo


@app.cell
def _(mo):
    query = mo.ui.code_editor(value="SHOW TABLES", language="sql", label="DuckDB SQL").form(
        submit_button_label="Run query"
    )
    mo.output.replace(query)
    return (query,)


@app.cell
def _(catalog, duckdb, mo, query):
    mo.stop(query.value is None)
    with duckdb.connect(
        str(catalog), read_only=True, config={"enable_external_access": False}
    ) as _conn:
        _conn.execute("SET python_enable_replacements = false")
        _conn.execute("SET lock_configuration = true")
        _statements = _conn.extract_statements(query.value)
        mo.stop(
            len(_statements) != 1 or _statements[0].type != duckdb.StatementType.SELECT,
            "Enter one SELECT or SHOW query.",
        )
        _result = _conn.sql(query.value).to_arrow_table()
    mo.ui.table(_result)
    return


if __name__ == "__main__":
    app.run()
