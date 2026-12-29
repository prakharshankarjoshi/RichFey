//! Binary entry point for the AETHER Core runtime service.

use std::sync::Arc;

use aether_runtime::{config::USAGE, RuntimeConfig, RuntimeState};

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt().with_target(false).init();

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        print!("{USAGE}");
        return;
    }

    let config = match RuntimeConfig::from_env_and_args(args) {
        Ok(config) => config,
        Err(error) => {
            eprintln!("configuration error: {error}");
            std::process::exit(2);
        }
    };

    let state = Arc::new(RuntimeState::from_config(&config));
    tracing::info!(
        provider = state.provider_name(),
        ollama_url = %config.ollama_url,
        "starting AETHER runtime"
    );

    if let Err(error) = aether_runtime::serve(config, state, shutdown_signal()).await {
        eprintln!("runtime server error: {error}");
        std::process::exit(1);
    }
    tracing::info!("AETHER runtime stopped cleanly");
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm =
            signal(SignalKind::terminate()).expect("failed to install SIGTERM handler");
        sigterm.recv().await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received");
}
