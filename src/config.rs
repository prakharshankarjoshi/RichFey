//! Runtime configuration and command-line argument parsing.

use std::time::Duration;

use crate::error::ValidationError;

/// Default host interface the runtime binds to.
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Default TCP port for the runtime HTTP API.
pub const DEFAULT_PORT: u16 = 8080;
/// Default base URL for the Ollama HTTP API.
pub const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434";
/// Default maximum number of messages sent to a provider in one request.
pub const DEFAULT_CONTEXT_LIMIT: usize = 20;
/// Default timeout for a single model generation request.
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;

/// Which model provider implementation the runtime uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderKind {
    /// Talk to an Ollama server over HTTP.
    Ollama,
    /// Deterministic local stub for tests and offline development.
    ///
    /// This is not an AI model; it only echoes a fixed reply pattern.
    Mock,
}

impl ProviderKind {
    /// Human-readable provider identifier exposed by `/health`.
    pub fn as_str(self) -> &'static str {
        match self {
            ProviderKind::Ollama => "ollama",
            ProviderKind::Mock => "mock",
        }
    }

    fn parse(value: &str) -> Result<Self, ValidationError> {
        match value {
            "ollama" => Ok(Self::Ollama),
            "mock" => Ok(Self::Mock),
            other => Err(ValidationError::new(
                "provider",
                format!("unknown provider '{other}' (expected 'ollama' or 'mock')"),
            )),
        }
    }
}

/// Validated configuration used to start an AETHER runtime instance.
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Interface to bind the HTTP server to.
    pub host: String,
    /// TCP port to bind the HTTP server to (`0` selects an ephemeral port).
    pub port: u16,
    /// Base URL of the Ollama server (unused when `provider` is `Mock`).
    pub ollama_url: String,
    /// Selected model provider.
    pub provider: ProviderKind,
    /// Maximum number of messages in an assembled model request (system + history + user).
    pub context_limit: usize,
    /// Timeout applied to provider generation requests.
    pub request_timeout: Duration,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            ollama_url: DEFAULT_OLLAMA_URL.to_string(),
            provider: ProviderKind::Ollama,
            context_limit: DEFAULT_CONTEXT_LIMIT,
            request_timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
        }
    }
}

impl RuntimeConfig {
    /// Parses CLI arguments and environment variables into a validated config.
    ///
    /// CLI arguments take precedence over environment variables, which take
    /// precedence over defaults. Supported arguments:
    /// `--host`, `--port`, `--ollama-url`, `--provider`, `--context-limit`,
    /// `--timeout-secs`. `--help` is handled by the binary before parsing.
    pub fn from_env_and_args<I, S>(args: I) -> Result<Self, ValidationError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut config = Self::default();
        if let Ok(value) = std::env::var("AETHER_HOST") {
            config.host = value;
        }
        if let Ok(value) = std::env::var("AETHER_PORT") {
            config.port = parse_u16(&value, "AETHER_PORT")?;
        }
        if let Ok(value) = std::env::var("AETHER_OLLAMA_URL") {
            config.ollama_url = value;
        }
        if let Ok(value) = std::env::var("AETHER_PROVIDER") {
            config.provider = ProviderKind::parse(&value)?;
        }
        if let Ok(value) = std::env::var("AETHER_CONTEXT_LIMIT") {
            config.context_limit = parse_limit(&value)?;
        }
        if let Ok(value) = std::env::var("AETHER_TIMEOUT_SECS") {
            config.request_timeout = Duration::from_secs(parse_u64(&value, "AETHER_TIMEOUT_SECS")?);
        }

        let args: Vec<String> = args
            .into_iter()
            .map(|s| s.as_ref().to_string())
            .skip(1)
            .collect();
        let mut i = 0;
        while i < args.len() {
            let key = args[i].as_str();
            let value = args
                .get(i + 1)
                .ok_or_else(|| ValidationError::new("args", format!("missing value for {key}")))?;
            match key {
                "--host" => config.host = value.clone(),
                "--port" => config.port = parse_u16(value, "--port")?,
                "--ollama-url" => config.ollama_url = value.clone(),
                "--provider" => config.provider = ProviderKind::parse(value)?,
                "--context-limit" => config.context_limit = parse_limit(value)?,
                "--timeout-secs" => {
                    config.request_timeout =
                        Duration::from_secs(parse_u64(value, "--timeout-secs")?);
                }
                other => {
                    return Err(ValidationError::new(
                        "args",
                        format!("unknown argument '{other}'"),
                    ))
                }
            }
            i += 2;
        }
        config.validate()?;
        Ok(config)
    }

    /// Validates that all configuration values are usable.
    pub fn validate(&self) -> Result<(), ValidationError> {
        if self.host.trim().is_empty() {
            return Err(ValidationError::new("host", "host must not be empty"));
        }
        if self.ollama_url.trim().is_empty() {
            return Err(ValidationError::new(
                "ollama_url",
                "ollama_url must not be empty",
            ));
        }
        if self.ollama_url.len() > 2048 {
            return Err(ValidationError::new(
                "ollama_url",
                "ollama_url must be at most 2048 characters",
            ));
        }
        if self.context_limit < 2 {
            return Err(ValidationError::new(
                "context_limit",
                "context_limit must be at least 2 (system message + user message)",
            ));
        }
        if self.context_limit > 512 {
            return Err(ValidationError::new(
                "context_limit",
                "context_limit must be at most 512",
            ));
        }
        if self.request_timeout.is_zero() {
            return Err(ValidationError::new(
                "request_timeout",
                "request_timeout must be greater than zero",
            ));
        }
        Ok(())
    }
}

fn parse_u16(value: &str, field: &'static str) -> Result<u16, ValidationError> {
    value
        .parse::<u16>()
        .map_err(|_| ValidationError::new(field, format!("invalid port '{value}'")))
}

fn parse_u64(value: &str, field: &'static str) -> Result<u64, ValidationError> {
    value
        .parse::<u64>()
        .map_err(|_| ValidationError::new(field, format!("invalid integer '{value}'")))
}

fn parse_limit(value: &str) -> Result<usize, ValidationError> {
    let limit = parse_u64(value, "context_limit")?;
    usize::try_from(limit)
        .map_err(|_| ValidationError::new("context_limit", "context_limit is too large"))
}

/// Usage text printed by the runtime binary for `--help`.
pub const USAGE: &str = "\
AETHER Core runtime 0.1.0

Usage:
  aether-runtime [OPTIONS]

Options:
  --host <HOST>               Bind interface (default: 127.0.0.1)
  --port <PORT>               Bind port (default: 8080)
  --ollama-url <URL>          Ollama base URL (default: http://127.0.0.1:11434)
  --provider <ollama|mock>    Model provider (default: ollama)
  --context-limit <N>         Max messages per model request (default: 20)
  --timeout-secs <N>          Generation timeout in seconds (default: 120)
  --help                      Print this help text

Environment equivalents: AETHER_HOST, AETHER_PORT, AETHER_OLLAMA_URL,
AETHER_PROVIDER, AETHER_CONTEXT_LIMIT, AETHER_TIMEOUT_SECS.
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        assert!(RuntimeConfig::default().validate().is_ok());
    }

    #[test]
    fn args_override_defaults() {
        let cfg = RuntimeConfig::from_env_and_args([
            "aether-runtime",
            "--port",
            "9000",
            "--provider",
            "mock",
            "--context-limit",
            "8",
        ])
        .unwrap();
        assert_eq!(cfg.port, 9000);
        assert_eq!(cfg.provider, ProviderKind::Mock);
        assert_eq!(cfg.context_limit, 8);
    }

    #[test]
    fn rejects_invalid_values() {
        assert!(RuntimeConfig::from_env_and_args(["aether-runtime", "--port", "abc"]).is_err());
        assert!(
            RuntimeConfig::from_env_and_args(["aether-runtime", "--provider", "openai"]).is_err()
        );
        assert!(
            RuntimeConfig::from_env_and_args(["aether-runtime", "--context-limit", "1"]).is_err()
        );
        assert!(RuntimeConfig::from_env_and_args(["aether-runtime", "--unknown", "x"]).is_err());
    }

    #[test]
    fn empty_host_is_rejected() {
        let cfg = RuntimeConfig {
            host: "  ".into(),
            ..RuntimeConfig::default()
        };
        assert!(cfg.validate().is_err());
    }
}
