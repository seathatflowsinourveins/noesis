# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo[sql]==0.26.0", "duckdb==2.0.1", "pyarrow==26.0.1"]
# ///
import marimo  # ty: ignore[import-not-found]

__generated_with = "0.26.0"
app = marimo.App(app_title="Pre-wall & Per-Symbol DuckDB SQL")


@app.cell
def _():
    import os
    from collections.abc import Mapping
    from pathlib import Path

    import duckdb
    import marimo as mo  # ty: ignore[import-not-found]

    def build_duckdb_config(env: Mapping[str, str] | None = None) -> dict[str, str | int | bool]:
        """Build bounded, read-only-safe DuckDB config from environment."""
        source = os.environ if env is None else env
        raw_threads = source.get("TIER0_DUCKDB_THREADS", "2").strip()
        try:
            threads = int(raw_threads)
        except ValueError:
            threads = 2
        threads = max(1, min(threads, 4))
        memory_limit = source.get("TIER0_DUCKDB_MEMORY_LIMIT", "").strip() or "512MB"
        raw_temp_dir = source.get("DUCKDB_TEMP_DIRECTORY", "").strip()
        temp_dir = Path(raw_temp_dir) if raw_temp_dir else Path.home() / ".cache" / "duckdb-tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        return {
            "enable_external_access": False,
            "threads": threads,
            "memory_limit": memory_limit,
            "temp_directory": str(temp_dir),
        }

    ui_dir = Path(os.environ["TIER0_DATA_ROOT"]) / "manifests/paper_farm_ui"
    candidates = [
        name
        for name in ("persymbol_manifest.duckdb", "sim_prewall_audit.duckdb")
        if (ui_dir / name).is_file()
    ]
    if not candidates:
        candidates = ["sim_prewall_audit.duckdb"]
    catalog_picker = mo.ui.dropdown(
        options=candidates,
        value=candidates[0],
        label="Read-only DuckDB catalog",
    )
    return build_duckdb_config, catalog_picker, duckdb, mo, ui_dir


@app.cell
def _(catalog_picker, mo):
    query = mo.ui.code_editor(value="SHOW TABLES", language="sql", label="DuckDB SQL").form(
        submit_button_label="Run query"
    )
    mo.output.replace(mo.vstack([catalog_picker, query]))
    return (query,)


@app.cell
def _(build_duckdb_config, catalog_picker, duckdb, mo, query, ui_dir):
    mo.stop(query.value is None)
    catalog = ui_dir / str(catalog_picker.value)
    with duckdb.connect(str(catalog), read_only=True, config=build_duckdb_config()) as _conn:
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
