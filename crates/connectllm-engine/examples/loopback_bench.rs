//! Loopback measurement client. See benchmarks/run.py in the repository.
use connectllm_core::{CallContext, ChatRequest, Message, StreamEvent};
use connectllm_engine::{Client, auth::NoAuthSigner};
use futures_util::{StreamExt, stream};
use serde_json::json;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

const MODEL: &str = "gpt-5.4-mini";
#[tokio::main(worker_threads = 4)]
async fn main() {
    let args: Vec<_> = std::env::args().collect();
    let sdk = args[1] == "sdk";
    let base = format!("http://127.0.0.1:{}/v1", args[2].parse::<u16>().unwrap());
    let n = args[3].parse::<usize>().unwrap();
    let concurrency = args[4].parse::<usize>().unwrap();
    let streaming = args[5] == "stream";
    let prompt = "x".repeat(args[6].parse().unwrap());
    let client = sdk.then(|| {
        Client::builder()
            .with_openai_chat("mock", &base, Arc::new(NoAuthSigner::localhost()))
            .unwrap()
            .try_build()
            .unwrap()
    });
    let http = (!sdk).then(|| reqwest::Client::builder().no_proxy().build().unwrap());
    let run = |count| {
        stream::iter(0..count)
            .map(|_| async {
                let start = Instant::now();
                let mut first = None;
                if let Some(client) = &client {
                    let ctx = CallContext::pinned("mock", MODEL).with_retries(false);
                    let request =
                        ChatRequest::new(MODEL, vec![Message::user(prompt.clone())]).with_max_output_tokens(16);
                    if streaming {
                        let mut events = client.chat_stream(&ctx, request).await.unwrap();
                        let mut ended = false;
                        while let Some(event) = events.next().await {
                            match event.unwrap() {
                                StreamEvent::TextDelta { text, .. } if text == "hello" => {
                                    first = Some(start.elapsed())
                                }
                                StreamEvent::MessageEnd { .. } => ended = true,
                                _ => {}
                            }
                        }
                        assert!(ended && first.is_some());
                    } else {
                        assert_eq!(client.chat(&ctx, request).await.unwrap().text(), "hello");
                    }
                } else {
                    let mut body = json!({"model":MODEL,"messages":[{"role":"user","content":prompt}],"max_tokens":16,"stream":streaming});
                    if streaming {
                        body["stream_options"] = json!({"include_usage":true});
                    }
                    let mut res = http
                        .as_ref()
                        .unwrap()
                        .post(format!("{base}/chat/completions"))
                        .json(&body)
                        .timeout(Duration::from_secs(30))
                        .send()
                        .await
                        .unwrap()
                        .error_for_status()
                        .unwrap();
                    if streaming {
                        let mut bytes = Vec::new();
                        while let Some(chunk) = res.chunk().await.unwrap() {
                            bytes.extend_from_slice(&chunk);
                            if first.is_none() && bytes.windows(5).any(|w| w == b"hello") {
                                first = Some(start.elapsed());
                            }
                        }
                        assert!(first.is_some() && bytes.windows(6).any(|w| w == b"[DONE]"));
                    } else {
                        let v: serde_json::Value = res.json().await.unwrap();
                        assert_eq!(v["choices"][0]["message"]["content"], "hello");
                    }
                }
                let elapsed = start.elapsed();
                [first.unwrap_or(elapsed).as_micros(), elapsed.as_micros()]
            })
            .buffer_unordered(concurrency)
            .collect::<Vec<_>>()
    };
    run(concurrency * 2).await;
    let start = Instant::now();
    let samples = run(n).await;
    println!(
        "{}",
        json!({"rps":n as f64/start.elapsed().as_secs_f64(),"samples_us":samples})
    );
}
