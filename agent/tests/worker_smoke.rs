//! End-to-end smoke for the tool worker subprocess: spawn the real
//! binary in `--mode worker`, list tools, dispatch each world tool, and
//! verify the response shape.

use std::path::PathBuf;

use anyhow::Result;
use serde_json::json;
use tempfile::tempdir;

use naomi_orchestrator::{JobRegistry, PythonRemoteTool, StepRef, Tool, WorkerHandle};
use naomi_trace::{CycleId, JobId};

fn naomi_binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_naomi"))
}

#[tokio::test]
async fn worker_lists_all_world_tools() -> Result<()> {
    let data = tempdir()?;
    let worker = WorkerHandle::spawn_with_binary(&naomi_binary(), data.path(), None).await?;

    let tools = worker.list_tools().await?;
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    for expected in &["list_files", "read_file", "edit_file", "write_file", "read_doc_chunk", "python"] {
        assert!(
            names.contains(expected),
            "worker missing {expected}, got: {names:?}"
        );
    }

    worker.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn worker_dispatches_list_files() -> Result<()> {
    let data = tempdir()?;
    let worker = WorkerHandle::spawn_with_binary(&naomi_binary(), data.path(), None).await?;

    let work = tempdir()?;
    std::fs::write(work.path().join("hello.txt"), "hi")?;

    let output = worker
        .execute(
            "list_files",
            json!({ "path": work.path().to_string_lossy() }),
        )
        .await
        .map_err(|e| anyhow::anyhow!("execute: {e}"))?;

    let entries = output
        .get("entries")
        .and_then(|v| v.as_array())
        .expect("entries array in output");
    assert!(
        entries.iter().any(|e| e["name"] == "hello.txt"),
        "expected hello.txt in: {entries:?}"
    );

    worker.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn worker_dispatches_read_and_edit_file() -> Result<()> {
    let data = tempdir()?;
    let worker = WorkerHandle::spawn_with_binary(&naomi_binary(), data.path(), None).await?;

    let work = tempdir()?;
    let path = work.path().join("note.md");

    // write_file: create
    let out = worker
        .execute(
            "write_file",
            json!({ "file_path": path.to_string_lossy(), "content": "hello\nworld\n" }),
        )
        .await
        .map_err(|e| anyhow::anyhow!("write: {e}"))?;
    assert_eq!(out["op"], "created");

    // read_file: full
    let out = worker
        .execute("read_file", json!({ "file_path": path.to_string_lossy() }))
        .await
        .map_err(|e| anyhow::anyhow!("read: {e}"))?;
    assert_eq!(out["content"], "hello\nworld\n");
    assert_eq!(out["truncated"], false);

    // edit_file: replace
    let out = worker
        .execute(
            "edit_file",
            json!({
                "file_path": path.to_string_lossy(),
                "old_string": "world",
                "new_string": "naomi",
            }),
        )
        .await
        .map_err(|e| anyhow::anyhow!("replace: {e}"))?;
    assert_eq!(out["op"], "replaced");

    let final_text = std::fs::read_to_string(&path)?;
    assert_eq!(final_text, "hello\nnaomi\n");

    // edit_file: replace failure when old_string is absent
    let err = worker
        .execute(
            "edit_file",
            json!({
                "file_path": path.to_string_lossy(),
                "old_string": "missing",
                "new_string": "x",
            }),
        )
        .await
        .expect_err("expected failure on missing old_string");
    assert!(err.to_string().contains("not found"), "got: {err}");

    worker.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn list_files_relative_path_resolves_against_cwd() -> Result<()> {
    // The worker chdir's to data_dir on startup (see `run_worker`) so
    // relative paths Naomi passes to file tools — `skills/foo.py`,
    // `prompts/goals.txt`, etc. — resolve there. Verify that contract:
    // create a directory under data_dir and list it via a relative path.
    let data = tempdir()?;
    std::fs::create_dir_all(data.path().join("inner"))?;
    std::fs::write(data.path().join("inner").join("a.txt"), "")?;
    std::fs::write(data.path().join("inner").join("b.txt"), "")?;

    let worker = WorkerHandle::spawn_with_binary(&naomi_binary(), data.path(), None).await?;

    let output = worker
        .execute("list_files", json!({ "path": "inner" }))
        .await
        .map_err(|e| anyhow::anyhow!("execute: {e}"))?;

    assert_eq!(
        output["total_returned"], 2,
        "expected 2 files under data_dir/inner via relative-path resolution"
    );

    worker.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn worker_dispatches_python_inline_and_script() -> Result<()> {
    // python is the one async tool — dispatch goes through SpawnPython
    // and `PythonCompletion`, not the sync `execute()` path. Also a
    // sync `execute("python", ...)` call must be bounced as a wrong-
    // dispatch error so the parent-side wiring fails loud.
    let data = tempdir()?;
    let worker = WorkerHandle::spawn_with_binary(&naomi_binary(), data.path(), None).await?;

    // 1. inline -c via spawn_python — output now arrives as
    //    stdout_tail + stdout_path (last-N + spill-to-disk shape).
    let job = JobId::new();
    let out = worker
        .spawn_python(job, json!({ "code": "print(2 + 2)" }))
        .await
        .map_err(|e| anyhow::anyhow!("inline: {e}"))?;
    assert_eq!(out["exit_code"], 0);
    assert_eq!(out["timed_out"], false);
    let stdout_tail = out["stdout_tail"].as_str().expect("stdout_tail string");
    assert!(stdout_tail.contains("4"), "stdout_tail: {stdout_tail}");
    let stdout_path = out["stdout_path"].as_str().expect("stdout_path string");
    let on_disk = std::fs::read_to_string(stdout_path)?;
    assert!(on_disk.contains("4"), "on disk: {on_disk}");
    assert_eq!(out["stdout_bytes"].as_u64().unwrap(), on_disk.len() as u64);

    // 2. script with stdin
    let skills = data.path().join("skills");
    std::fs::create_dir_all(&skills)?;
    std::fs::write(
        skills.join("echo_upper.py"),
        "import sys\nprint(sys.stdin.read().upper(), end='')\n",
    )?;
    let job = JobId::new();
    let out = worker
        .spawn_python(
            job,
            json!({ "script": "skills/echo_upper.py", "stdin": "hello" }),
        )
        .await
        .map_err(|e| anyhow::anyhow!("script: {e}"))?;
    assert_eq!(out["exit_code"], 0);
    assert_eq!(out["stdout_tail"], "HELLO");

    // 3. non-zero exit propagates as exit_code, not as a hard error.
    //    stderr_path exists even on success/failure.
    let job = JobId::new();
    let out = worker
        .spawn_python(
            job,
            json!({ "code": "import sys; print('boom', file=sys.stderr); sys.exit(7)" }),
        )
        .await
        .map_err(|e| anyhow::anyhow!("nonzero: {e}"))?;
    assert_eq!(out["exit_code"], 7);
    let stderr_path = out["stderr_path"].as_str().expect("stderr_path");
    let stderr_disk = std::fs::read_to_string(stderr_path)?;
    assert!(stderr_disk.contains("boom"), "stderr file: {stderr_disk}");

    // 4. sync execute on python is rejected (defense in depth — parent
    //    must use spawn_python).
    let err = worker
        .execute("python", json!({ "code": "print(0)" }))
        .await
        .expect_err("execute('python', ...) should be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("wrong_dispatch") || msg.contains("async"),
        "expected wrong-dispatch error, got: {msg}"
    );

    worker.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn worker_cancels_in_flight_python_job() -> Result<()> {
    // Spawn a python job that blocks for far longer than the test, then
    // cancel it. The completion must arrive with a `cancelled` error and
    // the worker must keep serving subsequent requests.
    let data = tempdir()?;
    let worker = WorkerHandle::spawn_with_binary(&naomi_binary(), data.path(), None).await?;

    let job = JobId::new();
    // Start the spawn in a task so we can cancel mid-flight.
    let worker_for_spawn = worker.clone();
    let spawn_task = tokio::spawn(async move {
        worker_for_spawn
            .spawn_python(
                job,
                json!({ "code": "import time; time.sleep(60); print('never')" }),
            )
            .await
    });

    // Give the worker a moment to start the subprocess. 200ms is far
    // less than 60s but enough for the spawn handshake.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;

    worker.cancel_python(job).await;

    let outcome = tokio::time::timeout(std::time::Duration::from_secs(5), spawn_task)
        .await
        .expect("spawn task completes after cancel")?;
    let err = outcome.expect_err("cancelled job returns an error result");
    assert!(
        err.to_string().contains("cancelled"),
        "expected cancelled error, got: {err}"
    );

    // Worker still healthy — a follow-up sync call must succeed.
    let listing = worker
        .execute(
            "list_files",
            json!({ "path": ".", "max_entries": 1 }),
        )
        .await;
    assert!(listing.is_ok(), "worker is still serving requests: {listing:?}");

    worker.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn python_via_job_registry_end_to_end() -> Result<()> {
    // The whole stack: JobRegistry → PythonRemoteTool → WorkerHandle
    //   → worker SpawnPython → python subprocess → completion back up.
    // Then a kill via JobRegistry and verify the cancelled completion
    // arrives with the same JobId.
    use std::sync::Arc;

    let data = tempdir()?;
    let worker = WorkerHandle::spawn_with_binary(&naomi_binary(), data.path(), None).await?;

    // Find the python descriptor in the worker's tool list and wrap it.
    let descriptors = worker.list_tools().await?;
    let python_desc = descriptors
        .into_iter()
        .find(|d| d.name == "python")
        .expect("worker exposes python");
    let python_tool: Arc<dyn Tool> = Arc::new(PythonRemoteTool::new(python_desc, worker.clone()));

    let (registry, mut completions) = JobRegistry::new();
    let step_ref = StepRef {
        cycle_id: CycleId::new(),
        step_index: 0,
    };

    // 1. Successful completion path.
    let job_a = registry
        .spawn(
            python_tool.clone(),
            json!({ "code": "print('hello-async')" }),
            step_ref,
        )
        .await;
    let completion = tokio::time::timeout(std::time::Duration::from_secs(10), completions.recv())
        .await
        .expect("completion arrives")
        .expect("channel open");
    assert_eq!(completion.job_id, job_a);
    assert!(completion.result.error.is_none(), "result: {:?}", completion.result);
    let stdout_tail = completion
        .result
        .output
        .get("stdout_tail")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    assert_eq!(stdout_tail, "hello-async\n");

    // 2. Cancellation path: spawn a long sleeper, kill via registry,
    //    verify the registry surfaces a cancelled completion.
    let job_b = registry
        .spawn(
            python_tool,
            json!({ "code": "import time; time.sleep(60)" }),
            step_ref,
        )
        .await;
    // Brief pause so the worker has time to actually start the
    // subprocess (otherwise cancel races spawn).
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(registry.kill(job_b).await, "registry.kill returns true");

    let completion = tokio::time::timeout(std::time::Duration::from_secs(5), completions.recv())
        .await
        .expect("cancel completion arrives")
        .expect("channel open");
    assert_eq!(completion.job_id, job_b);
    let err = completion
        .result
        .error
        .as_ref()
        .expect("cancelled job carries an error");
    assert!(
        err.message.contains("cancelled"),
        "expected cancelled error, got: {} - {}",
        err.kind,
        err.message
    );

    worker.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn python_stdout_file_is_readable_mid_run() -> Result<()> {
    // While a python job is running, its stdout.txt at the deterministic
    // path must already contain what's been printed so far. This is the
    // "Naomi can check what's going on before killing it" contract —
    // ProcessStatusSensor surfaces these paths and Naomi reads them via
    // read_file mid-run.
    use std::sync::Arc;

    let data = tempdir()?;
    let worker = WorkerHandle::spawn_with_binary(&naomi_binary(), data.path(), None).await?;

    let descriptors = worker.list_tools().await?;
    let python_desc = descriptors
        .into_iter()
        .find(|d| d.name == "python")
        .expect("python descriptor");
    let python_tool: Arc<dyn Tool> =
        Arc::new(PythonRemoteTool::new(python_desc, worker.clone()));

    let (registry, mut completions) = JobRegistry::new();
    let step_ref = StepRef {
        cycle_id: CycleId::new(),
        step_index: 0,
    };

    // Script that prints a marker every ~50ms for ~3s, flushing on each
    // line. The test reads the file while it's still printing.
    let job = registry
        .spawn(
            python_tool,
            json!({
                "code": r#"
import sys, time
for i in range(60):
    print(f"line-{i}", flush=True)
    time.sleep(0.05)
"#
            }),
            step_ref,
        )
        .await;

    let stdout_path = data.path().join("python_jobs").join(job.to_string()).join("stdout.txt");

    // Poll for the file to receive content. Generous total budget so a
    // slow CI box doesn't flake.
    let mut content = String::new();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while std::time::Instant::now() < deadline {
        if stdout_path.exists() {
            content = std::fs::read_to_string(&stdout_path).unwrap_or_default();
            if content.contains("line-0") {
                break;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(
        content.contains("line-0"),
        "stdout file did not surface mid-run output: {:?}",
        content
    );

    // Cancel via registry; verify completion arrives so the test cleans up.
    assert!(registry.kill(job).await);
    let completion =
        tokio::time::timeout(std::time::Duration::from_secs(5), completions.recv())
            .await
            .expect("completion arrives")
            .expect("channel open");
    assert_eq!(completion.job_id, job);

    worker.shutdown().await;
    Ok(())
}
