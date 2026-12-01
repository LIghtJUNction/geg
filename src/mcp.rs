use std::{
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
};

use anyhow::Result;
use serde_json::{Value, json};

use crate::{cache::Cache, cli::Args, search::Searcher, watch};

const PROTOCOL_VERSION: &str = "2024-11-05";
const MAX_FRAME: u64 = 1024 * 1024;

trait Backend {
    fn search(&mut self, query: &str, top: u32, code: bool) -> Result<Value>;
    fn reindex(&mut self) -> Result<Value>;
}

struct Service<'a> {
    args: &'a Args,
    paths: &'a [PathBuf],
    index: &'a Path,
    model: PathBuf,
    cache_path: PathBuf,
    searcher: Option<Searcher<'a>>,
    indexed: bool,
}

impl<'a> Service<'a> {
    fn new(
        args: &'a Args,
        paths: &'a [PathBuf],
        index: &'a Path,
        model: PathBuf,
        cache_path: PathBuf,
    ) -> Self {
        Self {
            args,
            paths,
            index,
            model,
            cache_path,
            searcher: None,
            indexed: false,
        }
    }

    fn ensure_searcher(&mut self) -> Result<&mut Searcher<'a>> {
        if self.searcher.is_none() {
            let cache = Cache::open(if self.args.no_cache {
                None
            } else {
                Some(&self.cache_path)
            })?;
            self.searcher = Some(Searcher::new(self.args, self.model.clone(), cache)?);
        }
        Ok(self.searcher.as_mut().expect("searcher initialized"))
    }

    fn ensure_index(&mut self) -> Result<()> {
        if !self.indexed {
            self.reindex()?;
        }
        Ok(())
    }
}

impl Backend for Service<'_> {
    fn search(&mut self, query: &str, top: u32, code: bool) -> Result<Value> {
        self.ensure_index()?;
        let searcher = self.searcher.as_mut().expect("index initialized searcher");
        searcher.set_search_options(code, top as usize);
        let response = searcher.search_index(query, self.index)?;
        Ok(json!({
            "query": response.query,
            "hits": response.hits.iter().map(|hit| json!({
                "path": hit.path,
                "line": hit.line,
                "symbol": hit.symbol,
                "score": hit.score,
                "text": hit.text
            })).collect::<Vec<_>>(),
            "counts": response.counts,
            "stats": response.stats
        }))
    }

    fn reindex(&mut self) -> Result<Value> {
        let paths = self.paths;
        let index = self.index;
        let searcher = self.ensure_searcher()?;
        let stats = searcher.build_index(paths, index)?;
        self.indexed = true;
        Ok(json!({"index": self.index, "stats": stats}))
    }
}

pub fn run(
    args: &Args,
    supplied_paths: &[PathBuf],
    index: &Path,
    model: PathBuf,
    cache_path: PathBuf,
) -> Result<u8> {
    let default_paths;
    let paths = if supplied_paths.is_empty() {
        default_paths = vec![PathBuf::from(".")];
        &default_paths
    } else {
        supplied_paths
    };
    let mut backend = Service::new(args, paths, index, model, cache_path);
    let changes = watch::spawn(paths, index)?;
    let (events_tx, events_rx) = mpsc::channel();
    let change_events = events_tx.clone();
    thread::spawn(move || {
        while let Ok(event) = changes.recv() {
            if change_events.send(Event::Changed(event)).is_err() {
                break;
            }
        }
    });
    let input_events = events_tx;
    thread::spawn(move || {
        let stdin = io::stdin();
        let mut reader = stdin.lock();
        let mut line = Vec::new();
        loop {
            line.clear();
            let count = match Read::by_ref(&mut reader)
                .take(MAX_FRAME + 1)
                .read_until(b'\n', &mut line)
            {
                Ok(count) => count,
                Err(error) => {
                    let _ = input_events.send(Event::InputError(error.to_string()));
                    break;
                }
            };
            if count == 0 {
                let _ = input_events.send(Event::Closed);
                break;
            }
            if count as u64 > MAX_FRAME {
                let _ =
                    input_events.send(Event::InputError("JSON-RPC frame exceeds 1 MiB".to_owned()));
                break;
            }
            if input_events.send(Event::Input(line)).is_err() {
                break;
            }
            line = Vec::new();
        }
    });
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    while let Ok(event) = events_rx.recv() {
        match event {
            Event::Input(line) => {
                let line = match std::str::from_utf8(&line) {
                    Ok(line) => line,
                    Err(error) => {
                        write_response(
                            &mut out,
                            jsonrpc_error(Value::Null, -32700, error.to_string()),
                        )?;
                        continue;
                    }
                };
                if let Some(response) = handle_line(&mut backend, line) {
                    write_response(&mut out, response)?;
                }
            }
            Event::Changed(result) => {
                if let Err(error) = result.and_then(|_| backend.reindex()) {
                    eprintln!("geg mcp: incremental reindex failed: {error:#}");
                }
            }
            Event::InputError(error) => {
                eprintln!("geg mcp: {error}");
                break;
            }
            Event::Closed => break,
        }
    }
    out.flush()?;
    Ok(0)
}

enum Event {
    Input(Vec<u8>),
    Changed(Result<()>),
    InputError(String),
    Closed,
}

fn handle_line(backend: &mut impl Backend, line: &str) -> Option<Value> {
    let message: Value = match serde_json::from_str(line) {
        Ok(message) => message,
        Err(error) => {
            return Some(jsonrpc_error(
                Value::Null,
                -32700,
                format!("parse error: {error}"),
            ));
        }
    };
    handle_message(backend, message)
}

fn handle_message(backend: &mut impl Backend, message: Value) -> Option<Value> {
    let id = message.get("id").cloned();
    if message.get("jsonrpc").and_then(Value::as_str) != Some("2.0")
        || !message.get("method").is_some_and(Value::is_string)
    {
        return Some(jsonrpc_error(Value::Null, -32600, "invalid request"));
    }
    let method = message["method"].as_str().expect("method validated");
    if id.is_none() && method == "notifications/initialized" {
        return None;
    }
    let id = id?;
    let result: std::result::Result<Value, (i32, String)> = match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "geg", "version": env!("CARGO_PKG_VERSION")}
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tools()})),
        "tools/call" => {
            call_tool(backend, message.get("params")).map_err(|error| (error.code, error.message))
        }
        _ => return Some(jsonrpc_error(id, -32601, "method not found")),
    };
    Some(match result {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err((code, message)) => jsonrpc_error(id, code, message),
    })
}

fn call_tool(
    backend: &mut impl Backend,
    params: Option<&Value>,
) -> std::result::Result<Value, RpcError> {
    let params = params.ok_or_else(|| RpcError::invalid("tools/call params are required"))?;
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| RpcError::invalid("tool name is required"))?;
    let arguments = params.get("arguments").unwrap_or(&Value::Null);
    match name {
        "search" => {
            let query = arguments
                .get("query")
                .and_then(Value::as_str)
                .ok_or_else(|| RpcError::invalid("search.query must be a string"))?;
            let top = arguments.get("top").and_then(Value::as_u64).unwrap_or(10);
            if !(1..=10000).contains(&top) {
                return Err(RpcError::invalid("search.top must be 1..10000"));
            }
            let code = arguments
                .get("code")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let value = backend
                .search(query, top as u32, code)
                .map_err(RpcError::internal)?;
            Ok(text_content(value))
        }
        "reindex" => backend
            .reindex()
            .map(text_content)
            .map_err(RpcError::internal),
        _ => Err(RpcError::invalid(format!("unknown tool: {name}"))),
    }
}

struct RpcError {
    code: i32,
    message: String,
}

impl RpcError {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: -32602,
            message: message.into(),
        }
    }

    fn internal(error: anyhow::Error) -> Self {
        Self {
            code: -32603,
            message: format!("{error:#}"),
        }
    }
}

fn text_content(value: Value) -> Value {
    json!({
        "content": [{
            "type": "text",
            "text": serde_json::to_string(&value).expect("JSON value serializes")
        }]
    })
}

fn tools() -> Value {
    json!([
        {
            "name": "search",
            "description": "Search the served paths using the persistent semantic index.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 10},
                    "code": {"type": "boolean", "default": false}
                },
                "required": ["query"],
                "additionalProperties": false
            }
        },
        {
            "name": "reindex",
            "description": "Rebuild or incrementally refresh the index for all served paths.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }
    ])
}

fn jsonrpc_error(id: Value, code: i32, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {"code": code, "message": message.into()}
    })
}

fn write_response(out: &mut impl Write, response: Value) -> Result<()> {
    serde_json::to_writer(&mut *out, &response)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Default)]
    struct Fake {
        searches: RefCell<Vec<(String, u32, bool)>>,
        reindexes: RefCell<usize>,
    }

    impl Backend for Fake {
        fn search(&mut self, query: &str, top: u32, code: bool) -> Result<Value> {
            self.searches
                .borrow_mut()
                .push((query.to_owned(), top, code));
            Ok(
                json!({"hits": [{"path": "src/main.rs", "line": 1, "symbol": "main", "score": 0.9, "text": "fn main() {}"}]}),
            )
        }

        fn reindex(&mut self) -> Result<Value> {
            *self.reindexes.borrow_mut() += 1;
            Ok(json!({"stats": {"files": 1}}))
        }
    }

    #[test]
    fn lists_tools_without_backend_work() {
        let mut fake = Fake::default();
        let response = handle_line(
            &mut fake,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
        )
        .unwrap();
        assert_eq!(response["result"]["tools"].as_array().unwrap().len(), 2);
        assert!(fake.searches.borrow().is_empty());
        assert_eq!(*fake.reindexes.borrow(), 0);
    }

    #[test]
    fn search_and_reindex_are_dispatched_as_mcp_content() {
        let mut fake = Fake::default();
        let response = handle_line(
            &mut fake,
            r#"{"jsonrpc":"2.0","id":"a","method":"tools/call","params":{"name":"search","arguments":{"query":"entry point","top":3,"code":true}}}"#,
        )
        .unwrap();
        assert_eq!(
            &*fake.searches.borrow(),
            &[("entry point".to_owned(), 3, true)]
        );
        let content: Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(content["hits"][0]["symbol"], "main");

        handle_line(
            &mut fake,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"reindex","arguments":{}}}"#,
        )
        .unwrap();
        assert_eq!(*fake.reindexes.borrow(), 1);
    }

    #[test]
    fn initialized_is_a_notification_and_errors_are_json_rpc() {
        let mut fake = Fake::default();
        assert!(
            handle_line(
                &mut fake,
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            )
            .is_none()
        );
        let response =
            handle_line(&mut fake, r#"{"jsonrpc":"2.0","id":9,"method":"nope"}"#).unwrap();
        assert_eq!(response["error"]["code"], -32601);
        assert_eq!(
            handle_line(&mut fake, "{").unwrap()["error"]["code"],
            -32700
        );
    }
}
